"""Let the scheduler of the edge switches remember what it sent, to need less buffer at the link.

    python experiments/certsyn/pacing_study.py [--jobs 4]

The setting is that of network_study.py: 8 switches, a link of 5 packets per step, at most 1 in
100,000 packets lost per flow at a switch, and P(link backlog >= buffer) <= 1e-6. The program
decides when flow 0 may leave, and what a small register holds. Writes results/pacing.json and
results/edge_pace.buffy.
"""

import argparse
import itertools
import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from large_search import RESULTS, say
from network_study import CHANCE, RATES, average, rank, written

from certsyn.compose import Link, Module
from certsyn.model import build

MODEL = RESULTS.parent / "models" / "edge_pace.buffy"
OUT = RESULTS / "pacing.json"
SIZE = 40                                      # packets per queue at the switch
MEMORY = {                                     # what the register holds, and its largest value
    "nothing": ("", 1),
    "just sent": ("reg = sent;", 1),
    "sends in a row": ("reg = sent == 1 ? (reg < R ? reg + 1 : R) : 0;", 3),
    "steps since a send": ("reg = sent == 1 ? R : (reg > 0 ? reg - 1 : 0);", 3),
    "recent sends": ("reg = sent == 1 ? (reg < R ? reg + 1 : R) : (reg > 0 ? reg - 1 : 0);", 4),
}


def text(code: str, memory: str, top: int) -> str:
    s = MODEL.read_text()
    head, body = s[:s.index("const B")], s[s.index("const B"):]
    body = body.replace("(??SEND)", f"({written(code)})").replace("??REMEMBER", MEMORY[memory][0])
    return head + body.replace("const R = 1;", f"const R = {top};")


def evaluate(job) -> dict:
    code, memory, top, switches, rate = job
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "edge.buffy"
        p.write_text(text(code, memory, top))
        k = build(p)
    out = {"code": code, "memory": memory, "top": top, "states": k.n, "buffer": None,
           "chance": None, "wait": average(k.P, k.var("edge_ib0").astype(float)) / RATES["drops0"], "loss": [average(k.P, k.rewards[r]) / a for r, a in RATES.items()]}
    if max(out["loss"]) > 3e-5:                # far from the limits: the link does not matter
        return out
    m = Module(k.P, k.var("edge_sent"))
    link = Link([(m, switches)], rate, most=120, longer=3e-8)
    b = link.buffer(CHANCE)
    return out | {"merged": m.n, "buffer": b, "needed": link.needed(CHANCE),
                  "chance": float(link.high[b]) if b else None,
                  "high": link.high[:61].tolist(), "low": link.low[:61].tolist()}


def first_round():
    for k in (16, 24, 28, 32):
        yield f"q0 >= {k} || q1 < 2", "nothing", 1
        for memory, (_, top) in MEMORY.items():
            if memory == "nothing":
                continue
            for r in range(1, top + 1):
                yield f"reg < {r} || q0 >= {k}", memory, top
                if k == 24:                    # these cannot merge many states, so they take longer
                    yield f"reg < {r} || q0 >= q1 + {k}", memory, top
                    yield f"( reg < {r} && q1 < 16 ) || q0 >= {k}", memory, top
    for memory, (_, top) in MEMORY.items():
        if memory != "nothing":
            for k, m in itertools.product((4, 8, 12, 16, 24), (0, 1, 4)):
                if k * top <= 38:
                    yield f"q0 >= {k} * reg + {m}", memory, top


def neighbours(r: dict):
    words = r["code"].split()
    for i, w in enumerate(words):
        if w.isdigit():
            for s in (-2, -1, 1, 2):
                if int(w) + s >= 0:
                    yield (" ".join([*words[:i], str(int(w) + s), *words[i + 1:]]), r["memory"],
                           r["top"])
    if r["memory"] not in ("nothing", "just sent"):
        for s in (-1, 1):
            if 1 <= r["top"] + s <= 8:
                yield r["code"], r["memory"], r["top"] + s


def simulate(job) -> tuple[np.ndarray, np.ndarray]:
    """All switches and the link, by hand: the link's histogram, and (arrived, lost) per flow."""
    code, memory, top, switches, rate, seed, seconds = job
    parts = code.replace("||", ") | (").replace("&&", ") & (")
    send_if = eval(f"lambda q0, q1, reg: ({parts})")
    keep = {"nothing": lambda s, r: r, "just sent": lambda s, r: s,
            "sends in a row": lambda s, r: np.where(s, np.minimum(r + 1, top), 0),
            "steps since a send": lambda s, r: np.where(s, top, np.maximum(r - 1, 0)),
            "recent sends": lambda s, r: np.where(s, np.minimum(r + 1, top),
                                                  np.maximum(r - 1, 0))}[memory]
    rng, runs = np.random.default_rng(seed), 1500
    q0 = np.zeros((runs, switches), np.int16)
    q1, reg, on = q0.copy(), q0.copy(), np.zeros(q0.shape, bool)
    link, seen, count = np.zeros(runs, np.int64), np.zeros(1000, np.int64), np.zeros((2, 2))
    began, step = time.time(), 0
    while time.time() - began < seconds:
        r = rng.random((3, *q0.shape), dtype=np.float32)
        on = r[0] < np.where(on, 0.8, 0.2)
        a0 = np.where(on, (r[1] < 0.6).astype(np.int16) + (r[1] < 0.3), r[1] < 0.1)
        a1 = r[2] < 0.35
        lost0, lost1 = np.maximum(q0 + a0 - 40, 0), np.maximum(q1 + a1 - 40, 0)
        q0, q1 = q0 + a0 - lost0, q1 + a1 - lost1
        send = (q0 > 0) & send_if(q0, q1, reg)
        q0, q1, reg = q0 - send, q1 - (~send & (q1 > 0)), keep(send, reg)
        link = np.maximum(link + send.sum(axis=1) - rate, 0)
        step += 1
        if step > 1500:
            seen += np.bincount(np.minimum(link, 999), minlength=1000)
            count += [[a0.sum(), lost0.sum()], [a1.sum(), lost1.sum()]]
    return seen, count


def steps(t: tuple) -> str:
    """Flow 0 may leave if it has at least t[r] packets, when the register holds r."""
    return " || ".join(f"( reg == {r} && q0 >= {x} )" for r, x in enumerate(t) if x <= SIZE)


def refine(a):
    """One threshold per register value, from the best program of the grammar. The result goes to
    results/edge_pace.buffy."""
    rows, began, seen = json.loads(OUT.read_text()), time.time(), {}
    first = min((r for m, r in rows["best"].items() if m == "sends in a row"), key=rank)
    k, m = (int(first["code"].split()[i]) for i in (2, 6))              # q0 >= k * reg + m
    front = [tuple(min(k * r + x, SIZE + 1) for r in range(first["top"] + 1)) for x in (m, 1)]
    with ProcessPoolExecutor(a.jobs) as pool:
        while todo := [t for t in dict.fromkeys(front) if t not in seen]:
            jobs = [(steps(t), first["memory"], len(t) - 1, a.switches, a.rate) for t in todo]
            seen.update(zip(todo, pool.map(evaluate, jobs)))
            best = sorted(seen, key=lambda t: rank(seen[t]))[:2]
            r = seen[best[0]]
            say(f"  {len(seen)} programs, best: at least {best[0]} packets: buffer {r['buffer']}, "
                f"chance {r['chance']:.2e}, losses {r['loss'][0]:.1e} {r['loss'][1]:.1e}, wait "
                f"{r['wait']:.1f}  [{time.time() - began:.0f} s]")
            if time.time() - began > 900:
                break
            front = [tuple(sorted(max(1, min(SIZE + 1, x + d * (i == j))) for j, x in enumerate(t)))
                     for t in best for i in range(len(t)) for d in (-3, -1, 1, 3)]
        both = list(pool.map(simulate, [(r["code"], r["memory"], r["top"], a.switches, a.rate, s,
                                         a.simulate) for s in range(a.jobs)]))
    h, c = sum(x for x, _ in both), sum(y for _, y in both)
    tail = h[::-1].cumsum()[::-1] / h.sum()
    rows["steps"] = r | {"thresholds": best[0], "tried": len(seen), "seconds": time.time() - began,
                         "simulated": tail[:61].tolist(), "samples": int(h.sum()),
                         "simulated loss": (c[:, 1] / c[:, 0]).tolist()}
    say(f"  simulated losses {c[0, 1] / c[0, 0]:.1e} {c[1, 1] / c[1, 0]:.1e}, " +
        ", ".join(f"b {b}: {tail[b]:.1e} (at most {r['high'][b]:.1e})" for b in (1, 2, 3, 4, 5, 6)))
    body = text(r["code"], r["memory"], r["top"])
    (RESULTS / "edge_pace.buffy").write_text(
        f"// Written by certsyn from {MODEL.name} for {a.switches} switches that share a link of "
        f"{a.rate} packets per step.\n\n" + body[body.index("const B"):])
    OUT.write_text(json.dumps(rows, indent=1) + "\n")


def trade(a):
    """The same rule with a smaller step between its thresholds: a shorter wait at the switch for
    a larger buffer at the link. The rule always lets a lone packet leave at last."""
    jobs = [(f"q0 >= {k} * reg + 1", "sends in a row", top, a.switches, a.rate)
            for k, top in ((0, 1), (2, 5), (3, 5), (4, 5), (5, 5), (6, 5), (8, 4), (10, 3), (12, 3))]
    rows = json.loads(OUT.read_text())
    with ProcessPoolExecutor(a.jobs) as pool:
        rows["trade"] = [{k: v for k, v in r.items() if k not in ("high", "low")}
                         for r in pool.map(evaluate, jobs)]
    for r in rows["trade"]:
        say(f"  {r['code']} (0 to {r['top']}): wait {r['wait']:.1f}, buffer {r['buffer']}, losses "
            f"{r['loss'][0]:.1e} {r['loss'][1]:.1e}")
    OUT.write_text(json.dumps(rows, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--switches", type=int, default=8)
    ap.add_argument("--rate", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--simulate", type=float, default=30, help="seconds per simulation")
    ap.add_argument("--trade", action="store_true", help="only the wait against the buffer")
    ap.add_argument("--steps", action="store_true", help="only one threshold per register value")
    a = ap.parse_args()
    if a.steps:
        return refine(a)
    if a.trade:
        return trade(a)
    began, seen = time.time(), {}
    with ProcessPoolExecutor(a.jobs) as pool:
        def run(jobs):
            todo = [c for c in dict.fromkeys(jobs) if c not in seen]
            seen.update(zip(todo, pool.map(
                evaluate, [(*c, a.switches, a.rate) for c in todo])))

        def best_of(rows):
            return sorted(rows, key=rank)
        run(first_round())
        while True:
            groups = [best_of([r for r in seen.values() if r["memory"] == m]) for m in MEMORY]
            for g in groups:
                say(f"  {g[0]['memory']} (0 to {g[0]['top']}): {g[0]['code']}: buffer "
                    f"{g[0]['buffer']}, losses {g[0]['loss'][0]:.1e} {g[0]['loss'][1]:.1e}")
            say(f"  {len(seen)} programs  [{time.time() - began:.0f} s]")
            before = len(seen)
            run([c for g in groups for r in g[:1] for c in neighbours(r)])
            if len(seen) == before or time.time() - began > 900:
                break
        rows = {"switches": a.switches, "rate": a.rate, "tried": len(seen),
                "seconds": time.time() - began, "best": {}}
        for g in groups:
            r = g[0]
            both = list(pool.map(simulate, [(r["code"], r["memory"], r["top"], a.switches, a.rate, s,
                                             a.simulate) for s in range(a.jobs)]))
            h, c = sum(x for x, _ in both), sum(y for _, y in both)
            tail = h[::-1].cumsum()[::-1] / h.sum()
            rows["best"][r["memory"]] = r | {"simulated": tail[:61].tolist(), "samples": int(h.sum()),
                                             "simulated loss": (c[:, 1] / c[:, 0]).tolist()}
            say(f"  {r['memory']}: simulated losses {c[0, 1] / c[0, 0]:.1e} {c[1, 1] / c[1, 0]:.1e}, "
                + ", ".join(f"b {b}: {tail[b]:.1e} (at most {r['high'][b]:.1e})"
                            for b in (5, 10, 15, 20)))
    OUT.write_text(json.dumps(rows, indent=1) + "\n")
    refine(a)
    trade(a)


if __name__ == "__main__":
    main()
