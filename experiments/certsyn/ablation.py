"""The search for the crossbar's condition without its scores.

    python experiments/certsyn/ablation.py [--size 8] [--seconds 300] [--seeds 3]

A random local search over the same conditions, with the same evaluator and the same limit of
four comparisons. It replaces, moves, adds or removes one comparison at a time and accepts worse
programs with a small probability. Records the best proved loss against the number of programs
evaluated, next to the guided search. Writes results/ablation.json.
"""

import argparse
import json
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from large_search import RESULTS, SPEC, say

from certsyn.guide import _cond, _holds, _leaves, _swap, search, skeleton
from certsyn.sketch import comparisons, set_constants
from certsyn.synth import Spec


def wander(job) -> dict:
    size, hw, seed, seconds = job
    spec, rnd = Spec.load(SPEC), random.Random(seed)
    text = set_constants(spec.program.read_text(), {"B": size})
    atoms = comparisons(spec, "SWITCH", hw)
    symbols = sorted(set().union(*(a.reads for a in atoms)))
    began = time.time()
    sk = skeleton(spec, text, {"REMEMBER": ""}, "SWITCH", symbols, 1e-4)
    consts, per = dict(sk.grid.reader.consts), spec.costs[0].per
    known, trace, V = {}, [], sk.V

    def value(t, above: float) -> float:
        nonlocal V
        holds = _holds(sk, spec, _cond(t, atoms), consts)
        key = holds.tobytes()
        if key not in known:
            pick = np.zeros(sk.V.size, dtype=bool)
            pick[sk.free] = holds[sk.of]
            _, hi, new = sk.grid.solve(sk.grid.choose(pick.reshape(sk.V.shape)), V, tol=1e-4,
                                       above=above * per, most=5000)
            if hi <= above * per:
                V = new
            known[key] = hi / per
            if not trace or known[key] < trace[-1]["best"]:
                trace.append({"evaluated": len(known), "best": known[key], "code":
                              _cond(t, atoms).code, "seconds": round(time.time() - began, 1)})
        return known[key]

    def move(t):
        paths = _leaves(t)
        p = rnd.choice(paths)
        old = t
        for i in p:
            old = old[i]
        kind = rnd.choice(["other", "near", "near", "grow", "shrink"])
        if kind == "near":
            return _swap(t, p, min(max(old + rnd.choice([-3, -2, -1, 1, 2, 3]), 0),
                                   len(atoms) - 1))
        if kind == "grow" and len(paths) < 4:
            new = rnd.choice(["&&", "||"]), old, rnd.randrange(len(atoms))
            return _swap(t, p, new)
        if kind == "shrink" and p:
            up = t
            for i in p[:-1]:
                up = up[i]
            return _swap(t, p[:-1], up[3 - p[-1]])
        return _swap(t, p, rnd.randrange(len(atoms)))
    now = rnd.randrange(len(atoms))
    v, best = value(now, 1.0), 1.0
    since = 0
    while time.time() - began < seconds:
        t = move(now)
        x = value(t, 1.5 * v)
        if x < v or rnd.random() < math.exp(-(x - v) / (0.01 * v)):
            now, v = t, x
        since = 0 if v < best else since + 1
        best = min(best, v)
        if since > 400:                                      # start again elsewhere
            now, since, best = rnd.randrange(len(atoms)), 0, 1.0
            v = value(now, 1.0)
    return {"seed": seed, "evaluated": len(known), "best": trace[-1]["best"],
            "code": trace[-1]["code"], "trace": trace}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=8)
    ap.add_argument("--hardware", nargs="+", default=["levels", "sums"])
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    out = {}
    for hw in a.hardware:
        g = search(Spec.load(SPEC), hw, {"B": a.size}, tol=1e-4)
        out[hw] = {"bound": g.bound, "guided": {"trace": g.trace, "best": g.rows[0]["proved"]}}
        say(f"{hw}: guided {g.rows[0]['proved']:.5f} after {len(g.rows)} programs, "
            f"{g.seconds:.0f} s")
        with ProcessPoolExecutor(a.seeds) as pool:
            out[hw]["random"] = list(pool.map(
                wander, [(a.size, hw, s, a.seconds) for s in range(a.seeds)]))
        for r in out[hw]["random"]:
            say(f"  random {r['seed']}: {r['best']:.5f} after {r['trace'][-1]['evaluated']} of "
                f"{r['evaluated']} programs, {r['trace'][-1]['seconds']:.0f} s: {r['code']}")
    (RESULTS / "ablation.json").write_text(json.dumps({"size": a.size, **out}, indent=1) + "\n")


if __name__ == "__main__":
    main()
