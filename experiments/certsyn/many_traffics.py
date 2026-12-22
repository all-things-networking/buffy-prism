"""Write one condition for several traffic models at once.

    python experiments/certsyn/many_traffics.py [--sizes 6 8 12] [--hardware levels sums]

A rule written for one traffic model may do badly under another. Here every model has its own
lower bound over all programs, and the search minimises the largest ratio of a rule's proved loss
to the bound of the same model. The score of a condition is linear in the weights of guide.py, so
the weights of the models can be added up. The model where the best rule does worst counts more
in the next round.
"""

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from large_search import RESULTS, RULE, SPEC, say

from certsyn.grid import Grid
from certsyn.guide import _cond, _holds, _truth, propose, simplify, skeleton
from certsyn.sketch import comparisons, fill, set_constants
from certsyn.synth import Spec

# (load, skew): all arrival probabilities times the load, then those of the first connection
# times 1 - skew and those of the second times 1 + skew.
MODELS = [(0.6, 0.0), (0.8, 0.0), (1.0, 0.0), (1.1, 0.0), (1.0, 0.4), (1.0, -0.4)]
LAWS = {"v00": (2, 0.3, -1), "v11": (1, 0.5, -1), "v01": (1, 0.28, 1), "v10": (2, 0.1, 1)}


def with_traffic(text: str, load: float, skew: float) -> str:
    for q, (packets, p, side) in LAWS.items():
        p = p * load * (1 + side * skew)
        text, n = re.subn(rf"traffic xbar\.{q} ~ [^;]+;",
                          f"traffic xbar.{q} ~ {{0: {1 - p:.6f}, {packets}: {p:.6f}}};", text)
        assert n == 1 and p <= 1
    return text


def ratios(base: str, code: str, bounds, tol: float = 1e-4) -> list[float]:
    """A rule's proved loss over the bound, for every model."""
    out = []
    for m, b in zip(MODELS, bounds):
        text = fill(with_traffic(base, *m), {"SWITCH": code, "REMEMBER": ""})
        g = Grid(text, "xbar", "all")
        out.append(float(g.solve(g.choose(), tol=tol)[1] / b))
    return out


def search(spec, base: str, hardware: str, seconds: float, threads: int, rounds: int = 12,
           each: int = 6, keep: int = 400, patience: int = 3):
    began, pool = time.time(), ThreadPoolExecutor(threads)
    atoms = comparisons(spec, "SWITCH", hardware)
    symbols = sorted(set().union(*(a.reads for a in atoms)))
    sks = list(pool.map(lambda m: skeleton(spec, with_traffic(base, *m), {"REMEMBER": ""},
                                           "SWITCH", symbols, 1e-4), MODELS))
    s0, K, depth = sks[0], len(sks), spec.hardware[hardware]["comparisons"]
    assert all((s.of == s0.of).all() and (s.free == s0.free).all() for s in sks)
    F = np.stack([_holds(s0, spec, a, s0.grid.reader.consts) for a in atoms])
    _, first = np.unique(F, axis=0, return_index=True)
    atoms, F = [atoms[i] for i in sorted(first)], F[sorted(first)].astype(np.float32)

    def run(t, top):
        pick = np.zeros(s0.V.size, dtype=bool)
        pick[s0.free] = _truth(t, F)[s0.of] > 0
        out, D = [], []
        for s in sks:
            moves = s.grid.choose(pick.reshape(s.V.shape))
            hi = s.grid.solve(moves, s.V, tol=1e-4, above=3 * top * s.bound, most=5000)[1]
            out.append(float(hi / s.bound))
            if out[-1] > 3 * top:
                return out, None
            D.append(s.grid.frequencies(moves, tol=1e-6, most=5000).ravel()[s.free])
        return out, D

    mix, best, seen = [[s.start] for s in sks], {}, set()
    weight, rows, scored, stale = np.ones(K) / K, 0, 0, 0
    for r in range(rounds):
        def total(w, D):
            return sum(w[k] * D[k] * sks[k].regret / sks[k].bound for k in range(K))
        mean = [np.mean(m, axis=0) for m in mix]
        jobs = [(total(w, mean), range(1, depth + 1)) for w in (np.ones(K) / K, weight)]
        jobs += [(total(w, b["D"]), [n]) for w in (np.ones(K) / K, weight)
                 for n, b in best.items()]
        batch, before = [], {n: max(b["ratios"]) for n, b in best.items()}
        for w, sizes in jobs:
            got, n = propose(np.bincount(s0.of, w, F.shape[1]), F, max(sizes), keep, 4 * each)
            scored += n
            for size in sizes:
                taken = 0
                for _, t in got[size]:
                    t = simplify(t, F)
                    code = _cond(t, atoms).code
                    if code not in seen and taken < 2:
                        seen.add(code)
                        taken += 1
                        batch.append(t)
        top = min(before.values(), default=10.0)
        for t, (x, D) in zip(batch, pool.map(lambda t: run(t, top), batch)):
            rows += 1
            if D is None:
                continue
            for k in range(K):
                mix[k] = mix[k][:1] + (mix[k][1:] + [D[k]])[-16:]
            c = _cond(t, atoms)
            for n in range(c.comparisons, depth + 1):
                if n not in best or max(x) < max(best[n]["ratios"]):
                    best[n] = {"code": c.code, "ratios": x, "D": D}
        z = min(best.values(), key=lambda b: max(b["ratios"]))
        weight = weight * np.exp(2 * (np.array(z["ratios"]) - max(z["ratios"])))
        weight = np.maximum(weight / weight.sum(), 0.02)
        weight /= weight.sum()
        say(f"  round {r + 1}: {rows} evaluated, {scored:,} scored, at most "
            f"{max(z['ratios']):.3f}x  {z['code']}  [{time.time() - began:.0f} s]")
        better = any(max(b["ratios"]) < 0.999 * before.get(n, np.inf) for n, b in best.items())
        stale = 0 if better else stale + 1
        if stale >= patience or time.time() - began > seconds:
            break
    return {"bounds": [s.bound / s.grid.rate for s in sks], "steps": [s.bound for s in sks],
            "rules": {n: {"code": b["code"], "ratios": b["ratios"]}
                      for n, b in sorted(best.items())},
            "evaluated": rows, "scored": scored, "seconds": round(time.time() - began, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[6, 8, 12])
    ap.add_argument("--hardware", nargs="+", default=["levels", "sums"])
    ap.add_argument("--seconds", type=float, default=600, help="limit per search")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--out", default="many_traffics.json")
    a = ap.parse_args()
    spec, out = Spec.load(SPEC), RESULTS / a.out
    one = json.loads((RESULTS / "large_search.json").read_text())
    done = json.loads(out.read_text()) if out.exists() else {}
    for size in a.sizes:
        base = set_constants(spec.program.read_text(), {"B": size})
        for hw in a.hardware:
            say(f"{size} packets, {hw}")
            r = search(spec, base, hw, a.seconds, a.threads)
            steps = r.pop("steps")
            tuned = min(one[str(size)][hw]["by_size"].values(), key=lambda z: z["proved"])["code"]
            r["one model"] = {"code": tuned, "ratios": ratios(base, tuned, steps)}
            r["empty"] = {"code": RULE["SWITCH"], "ratios": ratios(base, RULE["SWITCH"], steps)}
            for n, z in [*r["rules"].items(), ("written for load 1", r["one model"]),
                         ("nothing to send", r["empty"])]:
                say(f"  {n}: at most {max(z['ratios']):.3f}x  "
                    f"{[round(x, 2) for x in z['ratios']]}  {z['code']}")
            done.setdefault(str(size), {})[hw] = r
            out.write_text(json.dumps(done, indent=1) + "\n")


if __name__ == "__main__":
    main()
