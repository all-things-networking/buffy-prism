"""Tests of the proofs for large queues (factored.py): python tests/test_factored.py (or pytest,
if installed). Tests that compile Buffy programs are skipped if buffyc-mc is not available."""

import sys
import tempfile
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "certsyn")]

from large_queues import MODEL, crossbar, simulate, template  # noqa: E402

from certsyn.analysis import stationary  # noqa: E402
from certsyn.certify import verify  # noqa: E402
from certsyn.factored import (Factored, Template, Trend, curves, minimax,  # noqa: E402
                              prove, stretch)
from certsyn.grid import Grid  # noqa: E402
from certsyn.model import build, find_compiler  # noqa: E402
from certsyn.pipeline import Unsupported  # noqa: E402
from certsyn.sketch import set_constants  # noqa: E402

# Three queues, a random choice, and a register that makes the program wait.
TOY = """
const B = 3;
toy(buffer a, buffer b, buffer c, buffer out) {
    global int<0..1> rest = 0;
    local int coin;
    coin ~ bernoulli(0.3);
    if (rest == 1) { rest = 0; }
    else if (backlog-p(a) > 0 && coin == 1) { move-p(a, out, 1); }
    else if (backlog-p(b) > 0) { move-p(b, out, 1); }
    else { move-p(c, out, 1); rest = coin; }
}
network {
    capacity toy.a = B;
    capacity toy.b = B;
    capacity toy.c = B;
    traffic toy.a ~ bernoulli(0.2);
    traffic toy.b ~ {0: 0.8, 1: 0.1, 2: 0.1};
    traffic toy.c ~ bernoulli(0.15);
}
reward all: drops-p(toy.a) + drops-p(toy.c);
"""


def _listed(text: str, chain: Factored, name: str):
    """The chain Buffy builds, with each state's mode and queue lengths."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "x.buffy"
        path.write_text(text)
        k = build(path)
    X = np.stack([k.var(f"{name}_{q}") for q in chain.queues], axis=1).astype(int)
    M = np.stack([k.var(f"{name}_{r}") for r in chain.reader.registers], axis=1).astype(int)
    return k, X, [tuple(int(v) for v in m) for m in M]


def _cases():
    yield TOY, Factored(TOY, "toy", "all"), Grid(TOY, "toy", "all"), "toy"
    yield set_constants(MODEL.read_text(), {"B": 4}), *crossbar(4), "xbar"


def _compiler() -> bool:
    try:
        find_compiler()
        return True
    except FileNotFoundError as e:
        print("  skipped:", e)
        return False


def test_grid_is_the_listed_chain():
    if not _compiler():
        return
    for text, chain, grid, name in _cases():
        k, X, M = _listed(text, chain, name)
        at = np.array([grid.modes.index(m) for m in M]), np.ravel_multi_index(X.T, grid.shape)
        V = np.random.default_rng(0).normal(size=(len(grid.modes), grid.size))
        PV = grid.arrivals(grid.after(V, grid.choose()))
        assert np.abs(k.P @ V[at] - PV[at]).max() < 1e-12
        assert np.abs(k.rewards["all"] - grid.cost[at[1]]).max() < 1e-12
        lo, hi, _ = grid.solve(grid.choose())
        pi, _ = stationary(k.P)
        assert lo <= float(pi @ k.rewards["all"]) <= hi
        assert all(chain.possible(m, x[None])[0] for m, x in zip(M, X))
        assert sum(chain.count(m) for m in chain.modes) >= k.n
        # Frequencies after the arrivals: compare the mean length of every queue.
        D = grid.frequencies(grid.choose(), tol=1e-12)
        after = grid.arrivals(np.tile(np.arange(grid.size) % grid.shape[-1],
                                      (len(grid.modes), 1)).astype(float))
        assert abs(D.sum() - 1) < 1e-9
        assert abs(pi @ after[at] - (D * (np.arange(grid.size) % grid.shape[-1])).sum()) < 1e-7


def test_check_is_the_maximum_over_every_state():
    for _, chain, _, _ in _cases():
        T = Template(chain, curves([0.3], [0.5]), core=(1, 2))
        a = np.random.default_rng(3).normal(size=T.K)
        X = np.array(list(product(*(range(c + 1) for c in chain.cap))))
        top = -np.inf
        for m in chain.choices:
            Y = X[chain.possible(m, X)]
            assert chain.count(m) == len(Y)
            D, c, steps = T.rows(m, Y)
            top = max(top, float(((D @ a + c) / steps).max()))
        got, over = T.check(a, level=top - 0.5)
        assert top <= got <= top + 1e-9
        for m, Y in over.items():
            D, c, steps = T.rows(m, Y)
            assert chain.possible(m, Y).all() and ((D @ a + c) / steps > top - 0.5 - 1e-9).all()


def test_template_proof_passes_the_check_of_the_listed_chain():
    if not _compiler():
        return
    trend = Trend.of(crossbar, 4, 6)
    chain, grid = crossbar(6)
    pf = prove(template(6, 0.17), trend.size_of(6), trend.guess(6))
    lo, hi, _ = grid.solve(grid.choose())
    assert hi <= pf.cost <= 1.25 * lo
    k, X, M = _listed(set_constants(MODEL.read_text(), {"B": 6}), chain, "xbar")
    F, M = np.zeros(k.n), np.array(M)
    for m in chain.modes:
        i = np.flatnonzero((M == m).all(axis=1))
        F[i] = pf.template.value(pf.a, m, X[i], pf.cost)
    g, _, _ = verify(k.P, k.rewards["all"], F)
    print(f"  proved {pf.cost:.6f}, listed chain {g:.6f}, true cost {hi:.6f}")
    assert g <= pf.cost * (1 + 1e-9)
    # A damaged proof is not accepted at the same bound.
    assert pf.template.check(pf.a * 0.9)[0] > pf.cost


def test_states_of_a_small_queue_start_a_larger_one():
    old, new = crossbar(8)[0], crossbar(16)[0]
    rng = np.random.default_rng(0)
    X = {m: rng.integers(0, 9, (50, 4)) for m in old.choices}
    for m, Y in stretch(X, 8, 16, rng).items():
        assert Y.min() >= 0 and Y.max() <= 16 and new.possible(m, Y).any()


def test_minimax_agrees_with_a_library_solver():
    rng = np.random.default_rng(1)
    A, c, t = rng.normal(size=(300, 20)), rng.normal(size=300) + 1, rng.uniform(1, 2, 300)
    a, g = minimax(A, c, t, most=5.0, low=-10.0, tol=1e-6)
    r = linprog(np.r_[np.zeros(20), 1], A_ub=np.hstack([A, -t[:, None]]), b_ub=-c,
                bounds=[(-5, 5)] * 20 + [(None, None)])
    assert abs(g - r.fun) < 1e-4 and np.abs(a).max() <= 5


def test_hand_written_simulator_agrees():
    grid = crossbar(8)[1]
    lo, hi, _ = grid.solve(grid.choose())
    runs = [simulate((8, s, 1.0)) for s in range(4)]
    mean, err = np.mean(runs), np.std(runs, ddof=1) / 2
    print(f"  exact {hi / grid.rate:.5f}, simulated {mean:.5f} +- {err:.5f}")
    assert abs(mean - hi / grid.rate) < 5 * err + 1e-4


def test_programs_that_compare_lengths_are_refused():
    text = TOY.replace("backlog-p(b) > 0", "backlog-p(b) > backlog-p(c)")
    try:
        Factored(text, "toy", "all")
    except Unsupported:
        return
    raise AssertionError("accepted a comparison of lengths")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name, flush=True)
