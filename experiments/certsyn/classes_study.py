"""Write an admission rule for a switch with too many states to list, guided by a certificate.

    python experiments/certsyn/classes_study.py [--sizes 2x12 3x24] [--weight 4]

Half of the ports receive bursts (class A), the others steadier traffic (class B). They share a
buffer, and a lost packet of class B counts `weight` times. The rule has one condition per class.
Its hardware can read the port's own queue length and the total. The steps are:

1. Prove a lower bound on the weighted loss of every rule. Its certificate F says, in every
   state, how much worse it is to take a packet than to refuse it.
2. Start from the rule that takes every packet while there is room. Simulate it, add up these
   scores where its packets arrive, and take the conditions with the best sums. Simulate the most
   promising rules, and repeat from the best one.
3. Prove an upper bound on the weighted loss of the best rule.

For comparison, Dynamic Thresholds with an alpha per class is simulated for many alphas. Small
switches (2 ports per class) are also solved exactly, by value iteration over all states.
"""

import argparse
import itertools
import json
import time
from concurrent.futures import ThreadPoolExecutor
from math import comb
from pathlib import Path

import numpy as np

from certsyn.guide import _cond, _truth, propose, simplify
from certsyn.ports import Kind, Ports
from certsyn.sketch import _python, comparisons
from certsyn.synth import Spec

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SPEC = HERE / "admission_sketch.toml"          # the grammar of the conditions
BURSTS = dict(arrive=(0.1, 2.0), send=1.0, up=0.02, down=0.1)
STEADY = dict(arrive=(0.3, 1.4), send=1.0, up=0.1, down=0.2)
ALPHAS = (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 16)


def say(s=""):
    print(s, flush=True)


class Search:
    def __init__(self, p: Ports, cost, threads: int):
        self.p, self.cost, self.pool = p, cost, ThreadPoolExecutor(threads)
        self.x, self.s = (z.ravel() for z in np.indices((p.M + 1, p.M + 1)))
        self.cells = np.flatnonzero((self.x <= self.s) & (self.s < p.M))
        every = comparisons(Spec.load(SPEC), "ADMIT", "switch")
        f = np.stack([self.holds(a.code) for a in every])
        _, first = np.unique(f, axis=0, return_index=True)
        first = [j for j in sorted(first) if f[j].any()]
        self.atoms, self.F = [every[j] for j in first], f[first].astype(np.float32)
        self.seen = {}

    def holds(self, code):
        names = {"own": self.x, "s": self.s, "M": self.p.M, "min": np.minimum, "max": np.maximum}
        return np.broadcast_to(eval(_python(code), {"__builtins__": {}}, names),
                               self.x.shape)[self.cells]              # codes from the grammar

    def table(self, trees):
        """The rule with these conditions, one per class, as a table by class, x and s."""
        out = np.zeros((self.p.C, len(self.x)), bool)
        for c, t in enumerate(trees):
            out[c, self.cells] = _truth(t, self.F) > 0
        return out.reshape(self.p.C, self.p.M + 1, -1)

    def code(self, trees):
        return [_cond(t, self.atoms).code for t in trees]

    def losses(self, tables, runs=1200, steps=8000, seed=1):
        """Weighted losses, all on the same random numbers."""
        got = self.pool.map(lambda z: self.p.simulate(z, runs, steps, seed=seed)[0], tables)
        return np.array(list(got)).reshape(-1, self.p.C) @ self.cost

    def scores(self, v, admit, seed):
        """For each class and cell (x, s): how much worse taking a packet is than refusing it,
        per unit of time, over the states that the rule visits."""
        p = self.p
        _, _, (P, X) = p.simulate(admit, 2000, 8000, seed=seed, keep=40_000)
        worse, w, s = p.change(v, P, X) - self.cost[p.cls], np.zeros((p.C, len(self.x))), X.sum(1)
        for k, c in enumerate(p.cls):
            ok = s < p.M
            np.add.at(w[c], (X[:, k] * (p.M + 1) + s)[ok],
                      (worse[:, k] * p.lam[c][P[:, k]])[ok] / len(X))
        return w[:, self.cells]

    def run(self, v, admit, depth, rounds=6, tries=7):
        """The best rule found, as (one tree per class, table, loss)."""
        w, now, trees = 0.0, float(self.losses([admit])[0]), None
        say(f"  start: loss {now:.5f}")
        for r in range(rounds):
            w, best = w + self.scores(v, admit, seed=100 + r), now
            mine = []
            for c in range(self.p.C):
                got, _ = propose(w[c], self.F, depth, 200, 6)
                mine.append(sorted((z for d in got for z in got[d]), key=lambda z: z[0])[:tries])
            fresh = {}
            for z in itertools.product(*mine):
                t = tuple(simplify(t, self.F) for _, t in z)
                table = self.table(t)
                if table.tobytes() not in self.seen:
                    fresh.setdefault(table.tobytes(), (t, table))
            for key, (t, table), x in zip(fresh, fresh.values(),
                                          self.losses([z for _, z in fresh.values()])):
                self.seen[key] = x
                if x < now:
                    now, admit, trees = float(x), table, t
            say(f"  round {r + 1}: {len(self.seen)} rules simulated, best {now:.5f}  "
                f"{self.code(trees) if trees else ''}")
            if now == best:
                break
        return trees, admit, now


def least(p: Ports, cost, admit=None, tol=3e-4):
    """Exact, by value iteration over all states: (lower, upper) limits on the weighted loss of
    a rule, or on the least loss of all rules."""
    N, M, x = p.N, p.M, np.indices((p.M + 1,) * p.N)
    s, phases = x.sum(axis=0), list(itertools.product((0, 1), repeat=p.N))
    inside, full, V = s <= M, s >= M, np.zeros((2 ** N, *s.shape))
    at = {q: i for i, q in enumerate(phases)}
    ok = None if admit is None else [admit[c][x[k], np.minimum(s, M)]
                                     for k, c in enumerate(p.cls)]

    def shift(A, k, d):
        B, a, b = A.copy(), [slice(None)] * N, [slice(None)] * N
        a[k], b[k] = (slice(0, M), slice(1, M + 1))[::d]
        B[tuple(a)] = A[tuple(b)]
        return B
    while True:
        W = np.zeros_like(V)
        for i, q in enumerate(phases):
            for k, c in enumerate(p.cls):
                kind, up = p.kinds[c], np.where(full, np.inf, shift(V[i], k, 1) - V[i])
                W[i] += kind.arrive[q[k]] * (np.minimum(cost[c], up) if ok is None
                                             else np.where(ok[k], up, cost[c]))
                W[i] += kind.send * (shift(V[i], k, -1) - V[i])
                other = at[q[:k] + (1 - q[k],) + q[k + 1:]]
                W[i] += (kind.down if q[k] else kind.up) * (V[other] - V[i])
        low, high = W[:, inside].min(), W[:, inside].max()
        if high - low < tol * high:
            return float(low), float(high)
        V = V + np.where(inside, W, 0.0) / p.clock
        V -= V[(0,) * V.ndim]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["2x12", "3x24"], help="ports per class x buffer")
    ap.add_argument("--weight", type=float, default=4.0, help="of a lost packet of class B")
    ap.add_argument("--depth", type=int, default=2, help="comparisons per class")
    ap.add_argument("--seconds", type=float, default=600, help="limit per proof")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    out = RESULTS / "classes.json"
    done = json.loads(out.read_text()) if out.exists() else {}
    for size in a.sizes:
        (n, M), t0 = map(int, size.split("x")), time.time()
        p = Ports([Kind(n, **BURSTS), Kind(n, **STEADY)], M)
        cost = np.array([1.0, a.weight]) / (p.offered @ [1.0, a.weight])
        find, count = Search(p, cost, a.threads), 2 ** p.N * comb(M + p.N, p.N)
        say(f"{n} + {n} ports, {M} packets, {count:.3g} states, {len(find.atoms)} comparisons")
        row = {"weight": a.weight, "states": count}

        start, row["floor"] = p.rule(lambda x, s: s < M), 0.0
        admit, trees = start, None
        for part in (0.25, 1.0):                       # the second bound starts from a good rule
            _, _, states = p.simulate(admit, 2000, 12_000, keep=3000)
            low, v = p.prove(float(find.losses([admit])[0]), states, None, cost, like=admit,
                             seconds=part * a.seconds, threads=a.threads, log=say)
            row["floor"] = max(low, row["floor"])
            say(f"  every rule loses at least {low:.5f}  [{time.time() - t0:.0f} s]")
            got, admit, _ = find.run(v, admit, a.depth)
            trees = got or trees
        row |= {"rule": find.code(trees), "rules simulated": len(find.seen)}

        pairs = list(itertools.product(ALPHAS, repeat=2))
        tables = [p.rule(*(lambda x, s, b=b: x < b * (M - s) for b in z)) for z in pairs]
        x = find.losses(tables)
        i = int(np.argmin(x))
        row["thresholds"] = {"alphas": pairs[i]}
        for name, rule in (("ours", admit), ("thresholds", tables[i]), ("start", start)):
            loss, error, seen = p.simulate(rule, 4000, 24_000, seed=7, keep=3000)
            row.setdefault(name, {})
            row[name] |= {"simulated": float(loss @ cost), "error": float(error @ cost),
                          "by class": (loss / p.offered).tolist()}
            states = seen if name == "ours" else states
            say(f"  {name}: {row[name]}")
        high, u = p.prove(row["ours"]["simulated"], states, admit, cost, seconds=a.seconds,
                          threads=a.threads, log=say)
        row["proved"] = high
        say(f"  proved at most {high:.5f}  [{time.time() - t0:.0f} s]")
        if n == 2:
            row["exact"] = {name: least(p, cost, rule) for name, rule in (
                ("best possible", None), ("ours", admit), ("thresholds", tables[i]))}
            say(f"  exact: {row['exact']}  [{time.time() - t0:.0f} s]")
        done[f"{n}+{n}x{M}"] = row | {"seconds": round(time.time() - t0)}
        out.write_text(json.dumps(done, indent=1) + "\n")
        np.savez_compressed(RESULTS / f"classes_{n}+{n}x{M}.npz", floor=v, rule=u)


if __name__ == "__main__":
    main()
