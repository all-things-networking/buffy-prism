"""Proofs for traffic that changes, and an admission rule written for it.

    python experiments/certsyn/range_study.py [--parts crossbar admission] [--buffers 16 20 24]

Every probability of the traffic model may lie anywhere within a fraction `around` of its value.
It may change in every step and depend on the state of the switch. The study

- proves the crossbar rules of large_search.py for such ranges, and simulates an adversary that
  picks the traffic to make one of the proofs tight;
- writes an admission rule whose limits hold for the whole range: the search of
  admission_study.py runs at the highest rates, with limits that leave room for the range, and
  the room is adjusted until the proof for the range meets the limits.
"""

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor

import admission_study
import large_search
import numpy as np
from admission_study import Problem, bound, known_rules, search
from large_search import RESULTS, say

from certsyn.grid import Grid
from certsyn.shared import PORTS, Shared, Traffic
from certsyn.sketch import _python, fill, set_constants
from certsyn.synth import Spec

OUT = RESULTS / "ranges.json"


def at_ends(g: Grid, f: float) -> Grid:
    """The same grid with every probability of an arrival times f."""
    g.laws = [{0: 1 - sum(p * f for a, p in law.items() if a),
               **{a: p * f for a, p in law.items() if a}} for law in g.laws]
    parts = [g._queue(j, law) for j, law in enumerate(g.laws)]
    g.arrive = [A for A, _ in parts]
    g.cost = sum(g._along(j, lost) for j, (_, lost) in enumerate(parts)).ravel()
    g.rate = sum(a * p for law in g.laws for a, p in law.items())
    return g


def crossbar(size: int, around: float) -> dict:
    """The best rule of large_search.py with this queue size, for a range of traffic."""
    found = json.loads((RESULTS / "large_search.json").read_text())[str(size)]["sums"]["by_size"]
    code = min(found.values(), key=lambda r: r["proved"])["code"]
    spec = Spec.load(large_search.SPEC)

    def grid(cond, choice=None):
        text = fill(spec.program.read_text(), {"SWITCH": cond, "REMEMBER": ""})
        return Grid(set_constants(text, {"B": size}), "xbar", "all", choice)
    g = grid(code)
    proved = g.fraction(g.choose(), around)
    top = at_ends(grid(code), 1 + around)
    floor = at_ends(grid("coin == 1", "ANY"), 1 + around)
    return {"rule": code, "proved": float(proved),
            "highest rates": float(top.solve(top.choose())[1] / top.rate),
            "floor": float(floor.solve()[0] / floor.rate)}


def adversary(size: int, around: float, runs: int = 8, steps: int = 60_000) -> dict:
    """Simulate the crossbar with the traffic that the proof fears most, chosen in every step."""
    found = json.loads((RESULTS / "large_search.json").read_text())[str(size)]["sums"]["by_size"]
    code = min(found.values(), key=lambda r: r["proved"])["code"]
    spec = Spec.load(large_search.SPEC)
    text = fill(spec.program.read_text(), {"SWITCH": code, "REMEMBER": ""})
    g = Grid(set_constants(text, {"B": size}), "xbar", "all")
    moves = g.choose()
    share = g.fraction(moves, around, tol=1e-6)
    _, _, V = g.solve(moves, None, 1e-6, around=around, share=share, scale=share)
    Z, high = g.after(V, moves).reshape(len(g.modes), *g.shape), []
    laws = [next((a, p) for a, p in law.items() if a) for law in g.laws]
    for j, (a, p) in enumerate(laws):                  # as in Grid.worst_arrivals
        T, ends = np.moveaxis(Z, j + 1, -1), []
        for f in (1 - around, 1 + around):
            A, lost = g._queue(j, {0: 1 - p * f, a: p * f})
            ends.append(np.moveaxis(T @ A.T + (lost - share * a * p * f), -1, j + 1))
        Z = np.maximum(*ends)
        high.append(ends[1] > ends[0])
    after = moves[0][1]

    def run(seed):
        draw, m, x = random.Random(seed).random, 0, [0] * len(laws)
        lost = came = 0
        for _ in range(steps):
            y = list(x)
            for j in reversed(range(len(laws))):
                a, p = laws[j]
                f = 1 + around if high[j][(m, *x[:j + 1], *y[j + 1:])] else 1 - around
                if draw() < p * f:
                    came += a
                    lost += max(x[j] + a - size, 0)
                    y[j] = min(x[j] + a, size)
            m, r = divmod(int(after[m, np.ravel_multi_index(y, g.shape)]), g.size)
            x = [int(v) for v in np.unravel_index(r, g.shape)]
        return lost / came
    got = [run(s) for s in range(runs)]
    return {"proved": float(share), "simulated": float(np.mean(got)),
            "error": float(np.std(got, ddof=1) / runs ** 0.5)}


def picks(M: int, ports: list[str]):
    """A rule, given as one condition per port, for every combination of lengths."""
    m = Shared(M)
    names = {"s": m.total, "M": M, "min": np.minimum, "max": np.maximum,
             **{f"q{j}": m.x[j] for j in range(PORTS)}}
    return [np.broadcast_to(eval(_python(c), {"__builtins__": {}}, names | {"own": m.x[i]}), m.n)
            for i, c in enumerate(ports)]              # codes from the grammar


def admission(M: int, around: float, pool, seconds: float) -> dict:
    spec, plain = Spec.load(admission_study.SPEC), Shared(M)
    limit = np.array([np.inf, spec.require["loss1"], spec.require["loss2"]])

    def proved(pick):
        return np.array(list(pool.map(lambda i: plain.fraction(i, pick, around), range(PORTS))))
    p = Problem(spec, M, Traffic().scaled(around))
    # The highest rates are one kind of traffic in the range, so this bounds every guarantee.
    best = bound(p, say)
    row = {"floor": best[0]}
    old = json.loads((RESULTS / "admission.json").read_text())[str(M)]["switch"]["tops"]
    code = old[max(old)]["ports"]
    row["written for fixed traffic"] = {"ports": code, "proved": proved(picks(M, code)).tolist()}
    say(f"  written for fixed traffic: {row['written for fixed traffic']}")

    p.limit, starts, good = limit / 1.04, [], None
    known = known_rules(p, say, pool)["Dynamic Thresholds, alpha per port"]
    if known:
        starts.append(known.pop("pick"))
        row["thresholds"] = {"alpha": known["alpha"], "proved": proved(starts[0]).tolist()}
        say(f"  Dynamic Thresholds for the range: {row['thresholds']}")
    for r in range(4):
        tops = search(p, spec, "switch", best, lambda t: None, pool, starts,
                      seconds=seconds)["tops"]
        if not tops:
            p.limit = p.limit * 1.02
            continue
        top = tops[max(tops)]
        x = proved(picks(M, top["ports"]))
        say(f"  room {(limit / p.limit)[1:].round(4)}: {top['ports']} proved {x.round(5)}")
        starts = [z["tree"] for z in tops.values()]
        if (x <= limit).all() and (good is None or x[0] < good["proved"][0]):
            good = {"ports": top["ports"], "proved": x.tolist()}
        p.limit[1:] *= np.clip(limit[1:] / x[1:], 0.95, 1.05) * (1 - 1e-4)
    row["written for the range"] = good
    say(f"  written for the range: {good}")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["crossbar", "admission"])
    ap.add_argument("--sizes", type=int, nargs="+", default=[6, 8, 12])
    ap.add_argument("--buffers", type=int, nargs="+", default=[16, 20, 24])
    ap.add_argument("--around", type=float, nargs="+", default=[0.1, 0.2])
    ap.add_argument("--seconds", type=float, default=100, help="limit per search")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    t0, pool = time.time(), ThreadPoolExecutor(a.threads)
    if "crossbar" in a.parts:
        jobs = [(size, d) for size in a.sizes for d in a.around]
        rows = pool.map(lambda z: crossbar(*z), jobs)
        for (size, d), row in zip(jobs, rows):
            done.setdefault("crossbar", {}).setdefault(str(size), {})[str(d)] = row
            say(f"crossbar, {size} packets, +-{d:.0%}: {row}  [{time.time() - t0:.0f} s]")
        done["adversary"] = {"size": 6, "around": 0.1} | adversary(6, 0.1)
        say(f"adversary: {done['adversary']}  [{time.time() - t0:.0f} s]")
        OUT.write_text(json.dumps(done, indent=1) + "\n")
    if "admission" in a.parts:
        for M in a.buffers:
            say(f"admission, {M} packets, +-{a.around[0]:.0%}")
            done.setdefault("admission", {})[str(M)] = {"around": a.around[0]} | admission(
                M, a.around[0], pool, a.seconds)
            say(f"  [{time.time() - t0:.0f} s]")
            OUT.write_text(json.dumps(done, indent=1) + "\n")


if __name__ == "__main__":
    main()
