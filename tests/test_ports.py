"""Checks of the many-port certificates (src/certsyn/ports.py) against brute force over all states
of small switches. Run: python tests/test_ports.py"""

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from certsyn.ports import Kind, Ports  # noqa: E402


def brute(p: Ports, v, admit, cost):
    """Drift plus cost in every state, straight from the definition of F and of the events."""
    H, f = p.tables(v)

    def counts(q, X):
        return [sum(1 for k in range(p.N) if p.cls[k] == c and test(q[k], X[k]))
                for c in range(p.C)
                for test in (lambda z, x: z, lambda z, x: x and not z, lambda z, x: x and z)]

    def F(q, X):
        n, s = counts(q, X), sum(X)
        i = [tuple(z) for z in p.counts].index(tuple(n))
        j = [tuple(z) for z in p.ons].index(tuple(n[::3]))
        whole = [sum(x for c, x in zip(p.cls, X) if c == r) for r in range(p.R - 2 * p.C)]
        return (H[i, s] + sum(f[2 * c + z, j, x, s] for c, z, x in zip(p.cls, q, X))
                + sum(f[2 * p.C + c, j, x, s] for c, x in enumerate(whole)))
    out, caps = {}, p.longest(admit)
    for q in itertools.product((0, 1), repeat=p.N):
        for X in itertools.product(*(range(caps[c] + 1) for c in p.cls)):
            s = sum(X)
            if s > p.M:
                continue
            now, total = F(q, X), 0.0
            for k, c in enumerate(p.cls):
                kind = p.kinds[c]
                more, less = (tuple(x + d * (j == k) for j, x in enumerate(X)) for d in (1, -1))
                change = F(q, more) - now if s < p.M else np.inf
                total += kind.arrive[q[k]] * (
                    min(cost[c], change) if admit is None else
                    change if admit[c, X[k], s] else cost[c])
                if X[k]:
                    total += kind.send * (F(q, less) - now)
                other = tuple(z ^ (j == k) for j, z in enumerate(q))
                total += (kind.down if q[k] else kind.up) * (F(other, X) - now)
            out[q, X] = total
    return out, counts


def switches():
    p = Ports(3, 6)
    yield p, p.rule(lambda x, s: x < 4 * (6 - s)), [1.0]
    p = Ports(4, 5)
    yield p, p.rule(lambda x, s: x < 5 - s), [1.0]
    p = Ports([Kind(2, (0.1, 2.0), 1.0, 0.02, 0.1), Kind(1, (0.3, 1.4), 1.3, 0.1, 0.2)], 5)
    yield p, p.rule(lambda x, s: x + s < 6, lambda x, s: x < 4), [1.0, 2.5]
    p = Ports([Kind(1), Kind(1, (0.5, 1.0)), Kind(1, (0.3, 1.4), 1.3)], 5)
    yield p, p.rule(lambda x, s: x + s < 6, lambda x, s: x < 4, lambda x, s: s < 4), [1, 2.5, 3]


def test_check_is_the_extreme_over_all_states():
    rng = np.random.default_rng(0)
    for p, rule, cost in switches():
        v = rng.normal(size=p.K)
        for admit in (rule, None):
            bound, worst = p.check(v, admit, cost)
            true, counts = brute(p, v, admit, cost)
            if admit is None:
                assert 0 <= min(true.values()) - bound < 1e-8
            else:
                assert 0 <= bound - max(true.values()) < 1e-8
            # Every case as well: the extreme over the states with these counts and this total.
            sign, best, got = (1 if admit is not None else -1), {}, {}
            for (q, X), y in true.items():
                key = *counts(q, X), sum(X)
                best[key] = max(best.get(key, -np.inf), sign * y)
            for shape, (on, _, s), w in zip(p.shapes, p._cases[1], worst):
                busy = shape.sum(axis=2)
                for i in range(len(w)):
                    key = *(int(z) for c in range(p.C) for z in (on[i, c], *busy[c])), int(s[i])
                    got[key] = max(got.get(key, -np.inf), w[i])
            assert {k for k, y in got.items() if np.isfinite(y)} == set(best)
            assert max(abs(got[k] - y) for k, y in best.items()) < 1e-9


def test_rows_and_worst_states():
    rng = np.random.default_rng(1)
    for p, rule, cost in switches():
        v = rng.normal(size=p.K)
        for admit in (rule, None):
            true, _ = brute(p, v, admit, cost)
            P, X = (np.array(z) for z in zip(*true))
            D, c = p.rows(P, X, p.choose(v, P, X, admit, cost), cost)
            assert np.abs(D @ v + c - list(true.values())).max() < 1e-9
            sign, worst = (1 if admit is not None else -1), p.check(v, admit, cost)[1]
            for shape, case, w in zip(p.shapes, p._cases[1], worst):
                if len(w):
                    P, X, take = p.lengths(v, admit, shape, case, cost)
                    assert (X.sum(axis=1) == case[2]).all()
                    assert all((P[:, p.cls == c].sum(axis=1) == case[0][:, c]).all()
                               for c in range(p.C))
                    D, c = p.rows(P, X, take, cost)
                    assert np.abs(sign * (D @ v + c) - w).max() < 1e-9


def test_proofs_hold_the_simulated_loss():
    p = Ports(3, 8)
    rule = p.rule(lambda x, s: x < 4 * (8 - s))
    (loss,), (error,), states = p.simulate(rule, 1000, 8000, keep=1500)
    high, _ = p.prove(loss, states, rule, seconds=15)
    low, _ = p.prove(loss, states, seconds=25, like=rule)
    best = 0.18475 * p.offered[0]                      # the least possible loss, by iteration
    assert low < best < high
    assert loss - 4 * error < high < 1.06 * loss and low > 0.95 * best
    print(f"  simulated {loss:.4f} +- {error:.4f}, proved at most {high:.4f}; every rule: "
          f"at least {low:.4f}, best possible {best:.4f}")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
