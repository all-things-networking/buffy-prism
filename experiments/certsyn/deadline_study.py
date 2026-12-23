"""Write the scheduler of the edge switches for a deadline.

    BUFFYC=/path/to/buffyc-mc python experiments/certsyn/deadline_study.py [--seconds 600] [--jobs 3]

Eight switches share a link of 5 packets per step that can keep `room` packets after it has sent. A packet
of flow 0 is in time if it leaves the link at most W steps after it came to its switch. At most 1 in
100,000 packets of flow 0 may be lost or late, and flow 1 may lose at most as many at its switch. For
every room, the search looks for the program with the smallest W for which this is proved.

The register of edge_pace.buffy becomes the state of a small machine. The search writes the machine: how
long the queue has to be for flow 0 to go, in each state, and the next state after a send and after any other
step. A second condition can let flow 1 go first when its queue is long.

The search ranks programs by an estimate that leaves out part of the proof. The best ones for every room
then get the full proof, from the chain that Buffy lists, and a simulation. The results go to
results/deadline.json and some of the programs to results/edge_deadline_*.buffy.
"""

import argparse
import json
import random
import subprocess
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from math import log
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from budget_study import any_scheduler
from large_search import RESULTS, say
from network_study import LOSS, RATES, average, written
from pacing_study import MODEL, SIZE
from scipy.sparse.linalg import splu

from certsyn import delay
from certsyn.compose import Link, Module
from certsyn.model import build

OUT = RESULTS / "deadline.json"
ROOMS = (3, 4, 5, 6, 8, 10, 12, 16, 20, 25, 30, 40, 50)
WRITTEN = (3, 6, 12, 20)                               # rooms whose programs also go to results/ as Buffy files
MOST, SWITCHES, RATE = 100, 8, 5
RUNS = 4                                              # simulations of a program
# A program: (thresholds, next state after a send, next state after any other step, g, h). Flow 0 goes in state s
# if it has at least thresholds[s] packets, unless flow 1 has g or more and flow 0 fewer than h.


def pick(values) -> str:
    """The entry of a table at `reg`, as an expression."""
    out = str(values[-1])
    for s in range(len(values) - 2, -1, -1):
        if str(values[s]) != out:
            out = f"(reg == {s} ? {values[s]} : {out})"
    return out


def condition(program) -> str:
    t, _, _, g, h = program
    if len(set(t)) == 1:
        code = f"q0 >= {t[0]}"
    else:
        code = "( " + " || ".join(f"( reg == {s} && q0 >= {x} )" for s, x in enumerate(t) if x <= SIZE) + " )"
    return code if g > SIZE else f"{code} && ( q1 < {g}" + (f" || q0 >= {h} )" if h <= SIZE else " )")


def text(program) -> str:
    t, sent, held, _, _ = program
    s = MODEL.read_text()
    body = s[s.index("const B"):].replace("(??SEND)", f"({written(condition(program))})")
    if len(t) > 1:
        remember = f"reg = sent == 1 ? {pick(sent)} : {pick(held)};"
    else:
        remember = "reg = 0;"
    return body.replace("??REMEMBER", remember).replace("const R = 1;", f"const R = {max(len(t) - 1, 1)};")


def compiled(program):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "edge.buffy"
        p.write_text(text(program))
        return build(p)


def crossing(total: np.ndarray, limit: float) -> float | None:
    """Where the falling bound reaches the limit, between two steps. The deadline is this, rounded up."""
    ok = total <= limit
    if not ok.any():
        return None
    w = int(ok.argmax())
    if not w:
        return 0.0
    a, b = log(total[w - 1]), log(max(total[w], 1e-300))
    return w - 1 + (a - log(limit)) / (a - b)


def alone(program):
    """The chain of flow 0 alone, by hand, for a program that does not read the queue of flow 1: P, and per state
    what the queue holds and what was sent, and the share of flow 0 that is lost."""
    t, after, other, g, _ = program
    assert g > SIZE
    law = {0: ((0, .9), (1, .1)), 1: ((0, .4), (1, .3), (2, .3))}
    index, todo, moves, lost = {(0, 0, 0, 0): 0}, [(0, 0, 0, 0)], [], []
    while todo:
        x = todo.pop()
        for on in (0, 1):
            for k, p in law[on]:
                p *= .8 if on == x[0] else .2
                q = min(x[1] + k, SIZE)
                go = int(q > 0 and q >= t[x[2]])
                y = on, q - go, after[x[2]] if go else other[x[2]], go
                if y not in index:
                    index[y] = len(index)
                    todo.append(y)
                moves.append((index[x], index[y], p))
                lost.append((index[x], p * max(x[1] + k - SIZE, 0)))
    n, (a, b, p) = len(index), zip(*moves)
    P, states = sp.csr_matrix((p, (a, b)), shape=(n, n)), np.array(list(index))
    A = (sp.identity(n, format="csc") - P.T).tolil()
    A[0, :] = 1.0
    pi = splu(A.tocsc()).solve(np.eye(1, n)[0])
    return P, states[:, 1], states[:, 3], sum(pi[x] * c for x, c in lost) / RATES["drops0"]


class Rough(Link):
    """A link whose bounds leave out the windows beyond the horizon. This is an estimate and proves nothing."""

    def _beyond(self, b, horizon, first=False):
        return np.zeros(len(b))


def deadlines(P, queue, sent, lost0: float, best: dict, quick: bool) -> dict:
    """`at[room]`: the deadline, as in `crossing`, or None, if the switch loses the share lost0 of flow 0.
    `best` has the deadlines to beat. Rooms where the wait at the switch alone is as long are skipped."""
    try:
        m, here = Module(P, sent), delay.switch(P, queue, sent, MOST)
    except ValueError as problem:                                  # a program that runs in a fixed cycle, for example
        return {"at": {}, "refused": str(problem)}
    out = {"switch": crossing(lost0 + here[0], LOSS), "at": {}, "lost": {}}
    rooms = [r for r in ROOMS if out["switch"] is not None and out["switch"] < best.get(r, MOST)]
    if not rooms:
        return out
    offered, held = SWITCHES * RATES["drops0"], max(rooms) + SWITCHES
    link = Rough([(m, SWITCHES)], RATE, held, 250) if quick else Link([(m, SWITCHES)], RATE, held, longer=1e-8)
    on = None
    for r in rooms:
        lost = lost0 + link.lost(r) / offered
        if not quick or LOSS < lost < 10 * LOSS:                   # the sharper bound takes longer
            lost = lost0 + link.lost(r, 1 if quick else 2) / offered
        out["lost"][r] = lost
        least_at = crossing(lost + here[0], LOSS)                  # if no packet waits at the link
        if least_at is not None and least_at < best.get(r, MOST):
            if on is None and quick:
                free = Rough([(m, SWITCHES - 1), (delay.always(1), 1)], RATE, held, 250)
                on = delay._over(link, MOST, SWITCHES, offered), delay._over(free, MOST)
            elif on is None:
                on = delay.links(m, SWITCHES, [([], RATE)], MOST, held, given=link)
            total = lost + delay.total(here, delay.within(on, r, RATE))
            out["at"][r] = crossing(total, LOSS)
            if not quick:
                out.setdefault("late", {})[r] = total.tolist()
    return out


def evaluate(job) -> dict:
    """The deadlines of a program. With `quick` they are estimates, but the two losses at the switch are
    proved for every program that would improve on `best`."""
    program, best, quick = job
    out = {"program": program, "loss": None, "at": {}}
    if quick and program[3] > SIZE:
        P, queue, sent, lost0 = alone(program)
        if lost0 > LOSS:
            return out
        out |= deadlines(P, queue, sent, lost0, best, True)
        out["at"] = {r: x for r, x in out["at"].items() if x is not None and x < best.get(r, MOST)}
        if not out["at"]:
            return out
    k = compiled(program)
    out["loss"] = loss = [average(k.P, k.rewards[r]) / a for r, a in RATES.items()]
    if max(loss) > LOSS:
        return out | {"at": {}}
    if quick and program[3] > SIZE:
        if abs(loss[0] - lost0) > 1e-6 * loss[0] + 1e-12:
            raise ValueError(f"Buffy's chain loses {loss[0]} and the hand-written one {lost0}: {program}")
        return out
    return out | deadlines(k.P, k.var("edge_ib0"), k.var("edge_sent"), loss[0], best, quick)


# ---------------------------------------------------------------------------------------- the search

def first_round():
    never = SIZE + 1
    yield (1,), (0,), (0,), never, never
    for top in (1, 2, 3, 4):                                       # sends in a row
        for k in (2, 3, 4, 5, 6, 8, 10, 12):
            if k * top < SIZE:
                yield (tuple(k * s + 1 for s in range(top + 1)), tuple(min(s + 1, top) for s in range(top + 1)),
                       (0,) * (top + 1), never, never)
    yield (1, 18, 31, 40), (1, 2, 3, 3), (0, 0, 0, 0), never, never
    yield (1, 20, 32, 36), (1, 2, 3, 3), (0, 0, 0, 0), never, never
    for up, down, top in ((1, 1, 2), (1, 1, 4), (2, 1, 3), (2, 1, 5), (1, 2, 4)):      # credit: sends take, other steps give
        for k in (6, 12, 20):
            yield (tuple(k if s < down else 1 for s in range(top + 1)), tuple(max(s - down, 0) for s in range(top + 1)),
                   tuple(min(s + up, top) for s in range(top + 1)), never, never)


def rhythms():
    """Machines that let flow 0 go in a fixed share of the steps while it has packets, in turns such as 1 1 0 1 0,
    and more often when its queue is long. If it has nothing to send, the rhythm starts again."""
    never = SIZE + 1
    for turns in ((1, 1, 0, 1, 0), (1, 0, 1, 1, 0), (1, 1, 0), (1, 1, 1, 0), (1, 1, 0, 1, 1, 0, 1, 0), (1, 0, 1, 1, 0, 1, 1, 0),
                  (1, 1, 0, 1, 1, 0, 1), (1, 1, 1, 0, 1, 1, 0)):
        n = len(turns)
        for k in (8, 14, 22, 30):
            yield (tuple(1 if x else k for x in turns), tuple((i + 1) % n for i in range(n)),
                   tuple(0 if x else (i + 1) % n for i, x in enumerate(turns)), never, never)


def change(program, rng: random.Random, both: bool):
    """One or two random changes to a program. With `both`, it may read the queue of flow 1 too."""
    t, sent, held, g, h = program
    t, sent, held, never = list(t), list(sent), list(held), SIZE + 1
    for _ in range(rng.choice((1, 1, 2))):
        n, kind = len(t), rng.random()
        s = rng.randrange(n)
        if kind < 0.55:
            t[s] = min(max(t[s] + rng.choice((-6, -3, -2, -1, 1, 2, 3, 6)), 1), never)
        elif kind < 0.62:
            t[s] = rng.choice(t)
        elif kind < 0.78:
            rng.choice((sent, held))[s] = rng.randrange(n)
        elif kind < 0.86 and n < 8:                                 # a copy of a state, with one way into it
            t.append(t[s]), sent.append(sent[s]), held.append(held[s])
            rng.choice((sent, held))[rng.randrange(n)] = n
        elif kind < 0.91 and n > 1:
            for x in (t, sent, held):
                x[s] = x[-1]
                x.pop()
            # The last state takes the place of s. If s was the last one, its ways in now lead to the first state.
            sent, held = ([s % (n - 1) if y == n - 1 else y for y in x] for x in (sent, held))
        elif g > SIZE:
            if not both:
                continue
            g, h = rng.choice((30, 34, 38)), rng.choice((12, 20, 30, never))
        elif rng.random() < 0.2:
            g = h = never
        else:
            g, h = min(max(g + rng.choice((-3, -1, 0, 1, 3)), 1), never), min(max(h + rng.choice((-4, -1, 0, 1, 4)), 1), never)
    return tidy((tuple(t), tuple(sent), tuple(held), g, h))


def tidy(program):
    """Without states that are never reached, which are numbered in the order in which they come up."""
    t, sent, held, g, h = program
    order, todo = [0], [0]
    while todo:
        s = todo.pop(0)
        for x in (sent[s], held[s]):
            if x not in order:
                order.append(x), todo.append(x)
    at = {s: i for i, s in enumerate(order)}
    return (tuple(t[s] for s in order), tuple(at[sent[s]] for s in order), tuple(at[held[s]] for s in order), g,
            h if g <= SIZE else SIZE + 1)


def plain(p):
    """A program from a JSON file."""
    return tuple(tuple(x) if isinstance(x, list) else x for x in p)


def search(a) -> dict:
    """The best program for every room: {room: (deadline, program)}. All results also go to a log, from which the
    next call goes on."""
    log_file, rng, seen, front = Path(a.log), random.Random(a.seed), set(), {r: [] for r in ROOMS}

    def note(r: dict):
        for room, at in r["at"].items():
            if at is not None:
                f = front[int(room)]
                f.append((at, r["program"]))
                f.sort(key=lambda x: x[0])
                del f[4:]

    if log_file.exists():
        for line in log_file.read_text().splitlines():
            r = json.loads(line)
            r["program"] = plain(r["program"])
            seen.add(r["program"]), note(r)
    todo, began, shown = [p for p in map(tidy, [*rhythms(), *first_round()]) if p not in seen], time.time(), time.time()
    with ProcessPoolExecutor(a.jobs) as pool, log_file.open("a") as out:
        running = set()
        while True:
            while len(running) < a.jobs and time.time() - began < a.seconds:
                if todo:
                    p = todo.pop(0)
                else:
                    room = rng.choice(ROOMS)
                    f = front[room]
                    if not f:
                        continue
                    p = change(f[min(int(rng.expovariate(1.2)), len(f) - 1)][1], rng, room >= 20)
                if p in seen:
                    continue
                seen.add(p)
                # A new program has to beat the fourth best for some room.
                running.add(pool.submit(evaluate, (p, {r: f[-1][0] for r, f in front.items() if len(f) == 4}, True)))
            if not running:
                break
            done, running = wait(running, return_when=FIRST_COMPLETED)
            for x in done:
                r = x.result()
                note(r)
                out.write(json.dumps(r) + "\n")
            out.flush()
            if time.time() - shown > 20:
                shown = time.time()
                say(f"  {len(seen)} programs, deadline per room: " +
                    "  ".join(f"{r}: {f[0][0]:.1f}" for r, f in front.items() if f) + f"  [{time.time() - began:.0f} s]")
    return {r: f[0] for r, f in front.items() if f}


# ------------------------------------------------------------------------------- proofs and simulations

KNOWN = {                                                          # programs of the other studies
    "flow 0 first": ((1,), (0,), (0,), SIZE + 1, SIZE + 1),
    "for the backlog": ((1, 18, 31, 40), (1, 2, 3, 3), (0, 0, 0, 0), SIZE + 1, SIZE + 1),    # edge_pace.buffy
    "for the loss": ((1, 20, 32, 36), (1, 2, 3, 3), (0, 0, 0, 0), SIZE + 1, SIZE + 1),       # edge_budget_8x5.buffy
}


def prove(job) -> dict:
    """The full proof of the deadline of a program for one room, from the chain that Buffy lists."""
    program, room = job
    r = evaluate((program, {x: 0 for x in ROOMS if x != room}, False))
    at = r["at"].get(room)
    out = {"program": program, "room": room, "loss": r["loss"], "at": at, "deadline": None}
    if at is not None:
        late = r["late"][room]                                     # lost or late, for every deadline
        out |= {"deadline": next(w for w, x in enumerate(late) if x <= LOSS), "lost": r["lost"][room], "late": late}
    return out


def simulate(job) -> dict:
    """deadline_sim.c for a program, a room and some seeds."""
    exe, program, room, seconds, seed = job
    t, after, other, g, h = program
    args = [SWITCHES, RATE, room, seconds, seed, g, h, len(t), *(x for row in zip(t, after, other) for x in row)]
    lines = subprocess.run([exe, *map(str, args)], check=True, capture_output=True, text=True).stdout.split("\n")
    return [np.array(line.split(), dtype=float) for line in lines[:3]]


def finish(a, rows: dict):
    """The full proof for the best candidates of the search, and simulations of the winners."""
    front, jobs, out = {r: [] for r in ROOMS}, [], {"limit": LOSS, "switches": SWITCHES, "rate": RATE,
                                                "tried": len({plain(r["program"]) for r in rows}), "rooms": {}}
    for r in rows:
        for room, at in r["at"].items():
            if at is not None:
                front[int(room)].append((at, plain(r["program"])))
    for room, f in front.items():
        jobs += [(p, room) for _, p in sorted(f, key=lambda x: x[0])[:a.top]]
    known = [(KNOWN[name], room) for name in ("for the backlog", "for the loss") for room in (3, 4, 6)]
    proof_file = Path(a.log).with_suffix(".proofs.jsonl")          # finished proofs, for the next call
    found = [json.loads(x) for x in proof_file.read_text().splitlines()] if proof_file.exists() else []
    proofs = {(plain(r["program"]), r["room"]): r for r in found}
    with ProcessPoolExecutor(a.jobs) as pool, tempfile.TemporaryDirectory() as d, proof_file.open("a") as log_file:
        todo = [j for j in dict.fromkeys(jobs + known) if j not in proofs]
        for x in as_completed([pool.submit(prove, j) for j in todo]):
            r = x.result()
            proofs[r["program"], r["room"]] = r
            log_file.write(json.dumps(r) + "\n")
            log_file.flush()
            say(f"  proved for room {r['room']}: {r['deadline']}")
        proofs = [proofs[j] for j in jobs + known]
        for room in ROOMS:
            rs = [r for r in proofs[:len(jobs)] if r["room"] == room and r["at"] is not None]
            if rs:
                out["rooms"][room] = min(rs, key=lambda r: r["at"])
        out["known"] = [r | {"name": next(n for n, p in KNOWN.items() if p == plain(r["program"]))} for r in proofs[len(jobs):]]
        exe = f"{d}/deadline_sim"
        subprocess.run(["cc", "-O3", "-o", exe, str(Path(__file__).with_name("deadline_sim.c"))], check=True)
        todo = [r for r in [*out["rooms"].values(), *out["known"]] if r["at"] is not None]
        # Every run has its own seed, so that the errors of the programs are independent.
        runs = [(exe, r["program"], r["room"], a.simulate, 1 + RUNS * i + j) for i, r in enumerate(todo) for j in range(RUNS)]
        found = list(pool.map(simulate, runs))
        for i, r in enumerate(todo):
            c, took, waited = (sum(x) for x in zip(*found[RUNS * i:RUNS * (i + 1)]))
            bad = (c[1] + c[2] + took.sum() - took.cumsum()) / c[0]
            r["simulated"] = {"packets": c[0], "bad": bad[:MOST + 1].tolist(), "deadline": int((bad <= LOSS).argmax()),
                              "wait": float(took @ np.arange(len(took)) / took.sum()),
                              "at the switch": float(waited @ np.arange(len(waited)) / waited.sum()),
                              "lost at the link": c[2] / c[0], "loss": [c[1] / c[0], c[4] / c[3]]}
    out["impossible"] = {"in order": least(True), "any order": least(False)}
    for r in todo:
        s = r["simulated"]
        say(f"  room for {r['room']}: deadline {r['deadline']} ({r['at']:.2f}), simulated {s['deadline']}, average "
            f"{s['wait']:.1f}, flow 1 loses {r['loss'][1]:.1e}; {condition(r['program'])}; {r['program'][1:3]}")
    for r in out["rooms"].values():
        if r["room"] in WRITTEN:
            (RESULTS / f"edge_deadline_{r['room']}.buffy").write_text(
                f"// Written by certsyn from edge_pace.buffy for {SWITCHES} switches that share a link of {RATE} packets per step.\n"
                f"// If the link keeps {r['room']} packets, at most 1 in 100,000 packets of flow 0 is lost, or leaves the link more\n"
                f"// than {r['deadline']} steps after it came.\n\n" + text(r["program"]))
    OUT.write_text(json.dumps(out, separators=(",", ":")) + "\n")


def least(in_order: bool) -> list:
    """The longest deadline w that no scheduler can meet, whatever the link is like, and the proof: a weight for
    which the weighted sum of both shares is above the limit.

    With `in_order`, this is about the schedulers that send each flow in the order in which it came and drop
    a packet only if its queue is full. Then a packet with w + 1 others before it is late. Without, it is about
    all schedulers. After the arrivals of a step, at most w + 1 waiting packets can still be in time, since one
    leaves per step. These are the packets of a queue with w + 1 places that loses all others."""
    out = None
    for w in range(40):
        kind = {"behind": w + 1} if in_order else {"places": w + 1}
        value, weight = max((any_scheduler(1.0, x, tol=1e-10, **kind)[0], x) for x in (.5, .8, .95, 1.0))
        if value <= LOSS * (1 + 1e-6):
            return out
        out = [w, weight, value]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=600, help="for the search; 0 only proves and simulates")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--top", type=int, default=3, help="candidates per room with a full proof")
    ap.add_argument("--simulate", type=float, default=20, help="seconds per simulation")
    ap.add_argument("--log", default=str(RESULTS.parent / "runs" / "deadline.jsonl"))
    a = ap.parse_args()
    if a.seconds:
        for r, (at, p) in search(a).items():
            say(f"  room for {r}: about {at:.1f}, {condition(p)}, after a send {p[1]}, otherwise {p[2]}")
    if a.top:
        finish(a, [json.loads(line) for line in Path(a.log).read_text().splitlines()])


if __name__ == "__main__":
    main()
