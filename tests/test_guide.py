"""Tests of the search guided by the best choices (grid.py, guide.py): python tests/test_guide.py
(or pytest, if installed). The test that compiles is skipped if buffyc-mc is not available."""

import json
import sys
import tempfile
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "certsyn")]

from large_search import SPEC, prove_on_chain  # noqa: E402

from certsyn.grid import Grid  # noqa: E402
from certsyn.guide import _truth, polish, propose, search  # noqa: E402
from certsyn.model import find_compiler  # noqa: E402
from certsyn.sketch import fill, set_constants  # noqa: E402
from certsyn.synth import Spec  # noqa: E402

EXP = ROOT / "experiments" / "certsyn"
SMALL = Spec.load(EXP / "xbar_sketch.toml")


def _open(size: int) -> Grid:
    """The crossbar with its condition left open."""
    text = fill(SMALL.program.read_text(), {"SWITCH": "coin == 1", "REMEMBER": ""})
    return Grid(set_constants(text, {"B": size}), "xbar", "all", "ANY")


def test_values_agree_with_the_recorded_proofs():
    done = json.loads((EXP / "results" / "xbar_sketch.json").read_text())
    lo, hi, _ = _open(4).solve()
    assert abs(lo / 0.8 - done["bound"]["bound"]) < 1e-7 and lo <= hi
    for row in done["hardware"].values():         # the third program runs in cycles
        g = Grid(fill(SMALL.program.read_text(), row["code"]), "xbar", "all")
        low, high, _ = g.solve(g.choose())
        assert low / 0.8 - 1e-9 <= row["finished"]["computed"]["loss"] <= high / 0.8 + 1e-9


def test_loss_is_the_best_loss_plus_the_regrets():
    g = _open(5)
    lo, hi, V = g.solve(tol=1e-9)
    A = g.after(V, g.to[1]) - g.after(V, g.to[0])
    rng = np.random.default_rng(0)
    for pick in (g.symbol("mineq") < 1, g.symbol("mine") + 2 < g.symbol("other"),
                 (rng.random(V.shape) < 0.5) & (g.symbol("mine") < 3)):
        moves = g.choose(pick)
        D = g.frequencies(moves, tol=1e-11)
        regret = np.where(pick, np.maximum(A, 0), np.maximum(-A, 0))
        cost = g.solve(moves, tol=1e-9)[1]
        assert abs(hi + (D * regret).sum() - cost) < 1e-7
        assert cost >= lo


def test_range_covers_the_traffic_inside_it():
    text = set_constants(fill(SMALL.program.read_text(),
                              {"SWITCH": "mine + 1 < other || mineq < 1", "REMEMBER": ""}), {"B": 4})
    g, d = Grid(text, "xbar", "all"), 0.2
    assert abs(g.fraction(g.choose()) * g.rate / g.solve(g.choose())[1] - 1) < 1e-4
    proved, seen = g.fraction(g.choose(), d), []
    for ends in product((1 - d, 1 + d), repeat=4):
        h = Grid(text, "xbar", "all")
        h.laws = [{0: 1 - sum(p * f for a, p in law.items() if a),
                   **{a: p * f for a, p in law.items() if a}} for law, f in zip(h.laws, ends)]
        parts = [h._queue(j, law) for j, law in enumerate(h.laws)]
        h.arrive = [A for A, _ in parts]
        h.cost = sum(h._along(j, lost) for j, (_, lost) in enumerate(parts)).ravel()
        rate = sum(a * p for law in h.laws for a, p in law.items())
        seen.append(h.solve(h.choose())[0] / rate)
    print(f"  proved {proved:.5f}, largest of {len(seen)} corners {max(seen):.5f}")
    assert max(seen) <= proved <= 1.1 * max(seen)


def test_scores_agree_with_trying_everything():
    rng = np.random.default_rng(1)
    F = (rng.random((12, 40)) < rng.random((12, 1))).astype(np.float32)
    w = rng.normal(size=40)
    got, _ = propose(w, F, 3, 200, 5)
    scale = np.abs(w).sum()
    pairs = [(op, a, b) for op in ("&&", "||") for a, b in product(range(12), repeat=2)]
    triples = [(op, p, c) for op in ("&&", "||") for p in pairs for c in range(12)]
    for size, trees in ((1, range(12)), (2, pairs), (3, triples)):
        best = min(float(_truth(t, F) @ w) for t in trees) / scale
        assert abs(got[size][0][0] - best) < 1e-5, size
        for s, t in got[size]:
            assert abs(float(_truth(t, F) @ w) / scale - s) < 1e-5


def test_polishing_never_makes_a_condition_worse():
    rng = np.random.default_rng(2)
    F = (rng.random((15, 60)) < 0.5).astype(np.float32)
    w = rng.normal(size=60).astype(np.float32)
    for _ in range(20):
        a, b, c, d = map(int, rng.integers(0, 15, 4))
        t = ("||", ("&&", a, b), ("&&", c, d))
        score, new = polish(t, w, F, np.ones(60, dtype=np.float32))
        assert score <= float(_truth(t, F) @ w) + 1e-5
        assert abs(score - float(_truth(new, F) @ w)) < 1e-4


def test_finds_the_program_of_the_beam_search():
    done = json.loads((EXP / "results" / "xbar_sketch.json").read_text())["hardware"]
    r = search(SMALL, "lengths", rounds=3)
    print(f"  best {r.rows[0]['proved']:.6f} after {len(r.rows)} programs, {r.seconds:.0f} s")
    assert r.rows[0]["proved"] <= done["lengths"]["finished"]["proved"]["loss"] * (1 + 1e-4)
    assert r.bound <= r.rows[0]["proved"]


def test_the_grid_proof_passes_the_check_of_the_listed_chain():
    try:
        find_compiler()
    except FileNotFoundError as e:
        print("  skipped:", e)
        return
    code = {"SWITCH": "(own0q < 1 || mine + 4 < other) && (oth1 + 2 * cfg >= 3 || mine < 2)",
            "REMEMBER": ""}
    with tempfile.TemporaryDirectory() as tmp:
        got = prove_on_chain(Spec.load(SPEC), code, 5, Path(tmp) / "x.buffy", "test")
    print(" ", got)
    assert abs(got["grid"] - got["chain"]) < 1e-8


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name, flush=True)
