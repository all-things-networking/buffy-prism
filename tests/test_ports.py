"""Checks of the many-port certificates (src/certsyn/ports.py) against brute force over all states
of small switches. Run: python tests/test_ports.py"""

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from certsyn.ports import Ports  # noqa: E402


def brute(p: Ports, v, admit):
    """Drift plus cost in every state, straight from the definition of F and of the events."""
    H, f = p.tables(v)

    def F(q, X):
        on, s = sum(q), sum(X)
        a, b = (sum(x > 0 and z == phase for x, z in zip(X, q)) for phase in (0, 1))
        return H[on, a, b, s] + sum(f[z, on, x, s] for x, z in zip(X, q))
    out, cap = {}, p.longest(admit)
    for q in itertools.product((0, 1), repeat=p.N):
        for X in itertools.product(range(cap + 1), repeat=p.N):
            s = sum(X)
            if s > p.M:
                continue
            now, total = F(q, X), 0.0
            for k in range(p.N):
                one = tuple(int(j == k) for j in range(p.N))
                more, less = (tuple(x + d * o for x, o in zip(X, one)) for d in (1, -1))
                change = F(q, more) - now if s < p.M else np.inf
                if admit is None:
                    total += p.arrive[q[k]] * min(1.0, change)
                else:
                    total += p.arrive[q[k]] * (change if admit[X[k], s] else 1.0)
                if X[k]:
                    total += p.send * (F(q, less) - now)
                other = tuple(z ^ o for z, o in zip(q, one))
                total += (p.down if q[k] else p.up) * (F(other, X) - now)
            out[q, X] = total
    return out


def switches():
    for N, M, alpha in ((3, 6, 4), (4, 5, 1)):
        p = Ports(N, M)
        yield p, p.rule(lambda x, s, alpha=alpha: x < alpha * (M - s))


def test_check_is_the_extreme_over_all_states():
    rng = np.random.default_rng(0)
    for p, rule in switches():
        v = rng.normal(size=p.K)
        for admit, pick in ((rule, max), (None, min)):
            bound, worst = p.check(v, admit)
            true = brute(p, v, admit)
            assert abs(bound - pick(true.values())) < 1e-8
            assert (bound >= max(true.values())) if admit is not None else \
                (bound <= min(true.values()))
            # Every case as well: the extreme over the states with these counts and this total.
            sign, best = (1 if admit is not None else -1), {}
            for (q, X), y in true.items():
                a, b = (sum(x > 0 and z == phase for x, z in zip(X, q)) for phase in (0, 1))
                key = sum(q), a, b, sum(X)
                best[key] = max(best.get(key, -np.inf), sign * y)
            got = {}
            for (a1, a0, b1, b0), case, w in zip(p.shapes, p._cases[1], worst):
                for on, s, y in zip(case[0], case[3], w):
                    key = on, a1 + a0, b1 + b0, s
                    got[key] = max(got.get(key, -np.inf), y)
            assert {k for k, y in got.items() if np.isfinite(y)} == set(best)
            assert max(abs(got[k] - y) for k, y in best.items()) < 1e-9


def test_rows_and_worst_states():
    rng = np.random.default_rng(1)
    for p, rule in switches():
        v = rng.normal(size=p.K)
        for admit in (rule, None):
            true = brute(p, v, admit)
            P, X = (np.array(z) for z in zip(*true))
            D, c = p.rows(P, X, p.choose(v, P, X, admit))
            assert np.abs(D @ v + c - list(true.values())).max() < 1e-9
            sign, worst = (1 if admit is not None else -1), p.check(v, admit)[1]
            for shape, case, w in zip(p.shapes, p._cases[1], worst):
                if len(w):
                    P, X, take = p.lengths(v, admit, shape, case)
                    assert (X.sum(axis=1) == case[3]).all() and (P.sum(axis=1) == case[0]).all()
                    D, c = p.rows(P, X, take)
                    assert np.abs(sign * (D @ v + c) - w).max() < 1e-9


def test_proofs_hold_the_simulated_loss():
    p = Ports(3, 8)
    rule = p.rule(lambda x, s: x < 4 * (8 - s))
    loss, error, states = p.simulate(rule, 1000, 8000, keep=1500)
    high, _ = p.prove(loss, states, rule, seconds=15)
    low, _ = p.prove(loss, states, seconds=25, like=rule)
    assert 0.18473 * p.load < loss + 4 * error         # the best possible loss, by iteration
    assert low < 0.18476 * p.load < high
    assert loss - 4 * error < high < 1.06 * loss and low > 0.9 * loss
    other = p.rule(lambda x, s: x < 3)                 # the lower bound holds for any rule
    assert low < p.simulate(other, 1000, 8000)[0]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
