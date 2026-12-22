"""Tests of the search for what a program remembers (src/certsyn/memory.py), and of the bound for
every program on the same hardware (src/certsyn/window.py).
Run with BUFFYC set: python tests/test_memory.py"""

import random
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "certsyn")]

from memory_study import SEES, as_trees, comparisons, on_chain, text  # noqa: E402

from certsyn.grid import Grid  # noqa: E402
from certsyn.memory import Memory, Table, as_code, search  # noqa: E402
from certsyn.window import Window  # noqa: E402

B = 4
OPEN = Grid(text(B, 2, "coin == 1", "reg = 0;"), "xbar", "all", "ANY")


def random_table(mem, rng):
    return Table((rng.random((mem.O, mem.K)) < 0.5) & mem.free[:, None],
                 rng.integers(0, mem.K, (mem.O, mem.K)))


def test_without_memory_it_is_the_grid():
    mem = Memory(OPEN, SEES, 1)
    act = (mem.cases[:, 0] + mem.cases[:, 1] == 0) & mem.free
    low, high, _ = mem.solve(mem.moves(Table(act[:, None], np.zeros((mem.O, 1), int))), tol=1e-7)
    g = Grid(text(B, 2, "own0q + own1q < 1", "reg = 0;"), "xbar", "all")
    want = g.solve(g.choose(), tol=1e-7)
    assert abs(high - want[1] / g.rate) < 1e-7 and low <= high


def test_scores_give_the_exact_difference():
    """loss(s) - loss(t) is the sum of the scores with the values of t and the visits of s."""
    mem, rng = Memory(OPEN, SEES, 3), np.random.default_rng(0)
    o, r = np.indices((mem.O, mem.K))
    for _ in range(3):
        s, t = random_table(mem, rng), random_table(mem, rng)
        _, x, V = mem.solve(mem.moves(t), tol=1e-9, most=50_000)
        y = mem.solve(mem.moves(s), tol=1e-9, most=50_000)[1]
        G = mem.scores(V, mem.frequencies(mem.moves(s), tol=1e-11, most=50_000)[1])
        gain = G[o, r, s.act.astype(int), s.next] - G[o, r, t.act.astype(int), t.next]
        assert abs(gain.sum() / OPEN.rate - (y - x)) < 1e-7


def test_finished_programs_are_proved_on_buffys_chain():
    mem, rng = Memory(OPEN, SEES, 3), np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as d:
        t = mem.tidy(random_table(mem, rng))
        _, change, remember = as_trees(mem, t)
        got = on_chain(text(B, 3, change, remember), Path(d) / "random.buffy", "a random table")
    assert abs(got["chain"] - t.loss) < 1e-6 and abs(got["grid"] - t.loss) < 1e-6


def test_window_of_one_step_by_hand():
    """The program knows the lengths before the arrivals, and which queues are empty after them."""
    g, V = OPEN, np.zeros((len(OPEN.modes), OPEN.size))
    x = np.stack(np.unravel_index(np.arange(g.size), g.shape))
    labels = ((x > 0) * np.array([[1], [2], [4], [8]])).sum(axis=0)
    for _ in range(300):
        new = np.tile(g.cost, (len(V), 1))
        for f in range(16):
            here = labels == f
            new += np.minimum(*(g.arrivals(V.ravel()[g.to[a][0][1]] * here) for a in (0, 1)))
        d, V = new - V, new - new[0, 0]
    low, room = Window(g, 1).solve(tol=1e-6)
    assert abs(low - d.min() / g.rate) < 1e-6 and 0 <= room < 1e-6


def test_window_bounds_every_table():
    full = OPEN.solve()[0] / OPEN.rate
    lows = [Window(OPEN, d).solve()[0] for d in (1, 2, 3, 4)]
    assert full < lows[0] < lows[1] < lows[2] < lows[3]
    exact = Window(OPEN, 1, label=lambda length: length).solve(tol=1e-5)[0]
    assert abs(exact - full) < 2e-4                    # nothing is hidden: the bound of Grid
    mem, rng = Memory(OPEN, SEES, 3), np.random.default_rng(2)
    tables = [mem.improve(random_table(mem, rng), most=k) for k in (0, 3, 40, 40, 40)]
    print(f"  every program at least {lows[3]:.5f}, tables {[round(t.loss, 5) for t in tables]}")
    assert all(t.loss > lows[3] for t in tables)


def simulate(change, remember, steps, seed):
    """The crossbar with a one-bit register, by hand."""
    draw, q = random.Random(seed).random, [0] * 4      # v00 v11 | v01 v10
    cfg = wait = reg = lost = came = 0
    for _ in range(steps):
        for j, (n, p) in enumerate(((2, 0.3), (1, 0.5), (1, 0.28), (2, 0.1))):
            if draw() < p:
                came += n
                lost += max(q[j] + n - B, 0)
                q[j] = min(q[j] + n, B)
        own, oth = ((0, 1), (2, 3))[cfg], ((0, 1), (2, 3))[1 - cfg]
        see = [int(q[j] > 0) for j in (*own, *oth)] + [cfg, wait, reg]
        if wait:
            wait -= 1
        elif change(*see):
            cfg, wait = 1 - cfg, 1
        else:
            for j in own:
                q[j] = max(q[j] - 1, 0)
        reg = int(remember(*see))
    return lost / came


def test_one_bit_helps_and_a_simulator_agrees():
    plain = search(Memory(OPEN, SEES, 1), 3)
    mem = Memory(OPEN, SEES, 2)
    table = search(mem, 8, [mem.widen(Table(plain.act, plain.next))])
    code = min((as_code(mem, table, comparisons(mem), 4, first) for first in (0, 1)),
               key=lambda c: c[2].loss)
    names = "lambda own0q, own1q, oth0q, oth1q, turn, busy, reg: "
    change, remember = (eval(names + c.replace("&&", "and").replace("||", "or"))
                        for c in code[:2])
    runs = [simulate(change, remember, 100_000, s) for s in range(6)]
    mean, error = np.mean(runs), np.std(runs, ddof=1) / 6 ** 0.5
    print(f"  no memory {plain.loss:.5f}, one bit {table.loss:.5f}, as code {code[2].loss:.5f}, "
          f"simulated {mean:.5f} +- {error:.5f}")
    assert OPEN.solve()[0] / OPEN.rate < table.loss < plain.loss
    assert abs(mean - code[2].loss) < 5 * error


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
