"""Tests of the shared-buffer model (shared.py) and the admission study: python tests/test_shared.py
(or pytest, if installed). The test that compiles is skipped if buffyc-mc is not available."""

import itertools
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "certsyn")]

from admission_study import SPEC, Problem, bound, known_rules, on_chain  # noqa: E402

from certsyn.model import find_compiler  # noqa: E402
from certsyn.shared import PORTS, Shared, Traffic  # noqa: E402
from certsyn.synth import Spec  # noqa: E402

M = 9
S = Shared(M)
RULES = {"alpha 1": [S.x[i] < M - S.total for i in range(PORTS)],
         "alpha 4": [S.x[i] < 4 * (M - S.total) for i in range(PORTS)],
         "per port": [S.x[0] + 4 * S.total < 25, S.x[1] < 5, S.x[0] + S.x[2] < 8]}


def _losses(model, pick, side=1):
    return np.array([model.solve(np.eye(PORTS)[i], pick, tol=1e-8)[side] for i in range(PORTS)])


def test_losses_agree_forwards_and_backwards():
    for pick in RULES.values():
        _, lost, N = S.frequencies(pick, tol=1e-12)
        assert np.abs(lost - _losses(S, pick)).max() < 1e-7
        assert abs(sum(d.sum() for d in N.values()) - S.rates.sum()) < 1e-9   # one per packet


def test_differences_between_rules_are_exact():
    """The loss of C minus that of R is the sum, over how often C makes each decision, of what
    the decision changes under R. The search uses this with the frequencies of R."""
    for (_, r), (_, c) in itertools.permutations(RULES.items(), 2):
        _, lost_c, N = S.frequencies(c, tol=1e-13)
        for k in range(PORTS):
            A, cost = {}, np.eye(PORTS)[k]
            _, base, V = S.solve(cost, r, tol=1e-10)
            S.step(V, cost, r, lambda f, i, j, a, A=A: A.__setitem__((f, i, j), a))
            change = sum((d * A[f, i, j] * (1.0 * (c[i] & S.room) - (r[i] & S.room))).sum()
                         for (f, i, j), d in N.items())
            assert abs(base + change - lost_c[k]) < 1e-8


def test_no_rule_beats_the_bound():
    p = Problem(Spec.load(SPEC), M)
    p.limit = np.array([np.inf, 0.12, 0.12])
    best, mu = bound(p, lambda text: None)
    rng, within = np.random.default_rng(0), 0
    for _ in range(300):
        a, b, k = rng.integers(0, 3, 3), rng.integers(1, 9, 3), rng.integers(8, 60, 3)
        pick = [a[i] * S.x[i] + b[i] * S.total < k[i] for i in range(PORTS)]
        x, _ = p.run(pick)
        assert x[0] + mu @ (x - p.limit)[1:] >= best - 1e-7
        if (x <= p.limit).all():
            within += 1
            assert x[0] >= best
    print(f"  bound {best:.4f}, {within} of 300 random rules within the limits")
    assert within > 5


def test_range_covers_the_traffic_inside_it():
    pick, d = RULES["per port"], 0.15
    proved = [S.fraction(i, pick, d) for i in range(PORTS)]
    exact = _losses(S, pick) / S.rates
    assert np.abs(np.array([S.fraction(i, pick) for i in range(PORTS)]) / exact - 1).max() < 1e-4
    T, rng = Traffic(), np.random.default_rng(1)
    ends = [T.scaled(-d), T.scaled(d)]
    for _ in range(12):                                # every part from one end of the range
        on = tuple(tuple(ends[rng.integers(2)].on[i][j] for j in (0, 1)) for i in (0, 1))
        laws = tuple(tuple(ends[rng.integers(2)].arrive[i][k] for k in range(len(T.arrive[i])))
                     for i in range(PORTS))
        model = Shared(M, Traffic(on, laws))
        assert (_losses(model, pick, 0) / model.rates <= proved).all()
    highest = Shared(M, ends[1])
    ratio = np.array(proved) / (_losses(highest, pick) / highest.rates)
    print("  proved for the range / loss at the highest rates:", ratio.round(3))
    assert ratio.max() < 1.15


def test_proofs_pass_the_check_on_buffys_chain():
    try:
        find_compiler()
    except FileNotFoundError as e:
        print("  skipped:", e)
        return
    spec, ports = Spec.load(SPEC), ["own + 4 * s < 25", "own < 5", "(q0 + q2 < 8) && (s < 8)"]
    p = Problem(spec, M)
    pick = [RULES["per port"][0], RULES["per port"][1], RULES["per port"][2] & (S.total < 8)]
    code = f"i == 0 ? ({ports[0]}) : (i == 1 ? ({ports[1]}) : ({ports[2]}))"
    with tempfile.TemporaryDirectory() as tmp:
        got = on_chain(spec, p, code, ports, Path(tmp) / "x.buffy", "test")
    print("  chain", got, "grid", p.prove(pick))
    assert np.abs(np.array(got["proved"]) / p.prove(pick) - 1).max() < 1e-6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name, flush=True)
