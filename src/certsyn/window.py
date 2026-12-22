"""A lower bound for every program that sees only part of its queues, however much it remembers.

Grid.solve bounds the loss of programs that see every queue length. Hardware that shows only a
label per queue, such as "empty" or "not empty", allows fewer programs. They are hard to bound
exactly, because a program can keep the whole history of labels in its registers.

`Window` gives them something more: in every step the program also learns the exact lengths from
d - 1 steps earlier. A program may ignore that, so a bound for the stronger programs holds for all
programs on the real hardware. The stronger programs need to remember only

    the lengths y at the start of the window, the d labels of every queue since then,
    and their own choices since then.

The queues gain packets independently and a choice acts on every queue separately. Given the
choices, what is known about one queue does not depend on the others, so a step is again one small
matrix per queue. Most combinations of y and labels are impossible (a long queue cannot look empty
two steps later), which keeps the arrays small. The bound grows with d.

With Q a value per (choices, y and labels of every queue), min (T Q - Q) is the bound, for any Q.
"""

from __future__ import annotations

import time

import numpy as np

from .grid import EPS, Grid


class Window:
    def __init__(self, grid: Grid, d: int, label=lambda length: min(length, 1)):
        """`grid` has an open choice. `label` is what the hardware shows of a queue's length."""
        if any(len(grid.to[a]) > 1 for a in grid.acts):
            raise ValueError("programs with coins are not supported")
        self.grid, self.d, self.queues = grid, d, range(len(grid.shape))
        self.see = [np.array([label(x) for x in range(n)]) for n in grid.shape]
        self.steps = self._steps()
        self.lost = [sum(p * np.maximum(np.arange(n) + a - n + 1, 0) for a, p in law.items()) * y
                     for n, law, y in zip(grid.shape, grid.laws, grid.lossy)]
        self.known = {}
        # A node is the mode at the start of the window and the choices in it.
        nodes = [(m, ()) for m in range(len(grid.modes))]
        for _ in range(d - 1):
            nodes = [(m, (*c, a)) for m, c in nodes for a in self._open(self._mode(m, c))]
        self.nodes = nodes
        self._plan()

    # --- the program, queue by queue ----------------------------------------------------------

    def _steps(self) -> dict:
        """(mode, choice) -> (next mode, for every queue its next length by its length)."""
        g, out = self.grid, {}
        for m in range(len(g.modes)):
            for a in g.acts:
                t = g.to[a][0][1][m]
                mode, x = t // g.size, np.stack(np.unravel_index(t % g.size, g.shape))
                if (mode != mode[0]).any():
                    raise ValueError("a register depends on the queues beyond the open choice")
                maps = []
                for j, n in enumerate(g.shape):
                    v = np.moveaxis(x[j].reshape(g.shape), j, 0).reshape(n, -1)
                    if (v != v[:, :1]).any():
                        raise ValueError("a queue's moves depend on the other queues")
                    maps.append(tuple(v[:, 0].tolist()))
                out[m, a] = int(mode[0]), tuple(maps)
            if out[m, 0] == out[m, g.acts[-1]]:        # the choice does nothing in this mode
                out.pop((m, 1), None)
        return out

    def _open(self, m: int):
        return (0, 1) if (m, 1) in self.steps else (0,)

    def _mode(self, m: int, choices) -> int:
        for a in choices:
            m = self.steps[m, a][0]
        return m

    def _maps(self, m: int, choices) -> list[tuple]:
        """For every queue, its moves in the steps of the window."""
        out = []
        for a in choices:
            m, maps = self.steps[m, a]
            out.append(maps)
        return [tuple(s[j] for s in out) for j in self.queues]

    def _histories(self, j: int, maps: tuple, count: int) -> dict:
        """(y, labels) -> probability of the labels given y, for `count` labels with the moves
        `maps` between them. Impossible labels are left out."""
        key = j, maps[:max(count - 1, 0)], count
        if key not in self.known:
            out, n = {}, self.grid.shape[j]
            for y in range(n):
                now = {(): np.eye(n)[y]}
                for i in range(count):
                    new = {}
                    for seen, v in now.items():
                        if i:
                            v = np.bincount(maps[i - 1], v, n)
                        v = v @ self.grid.arrive[j]
                        for s in np.unique(self.see[j]):
                            w = np.where(self.see[j] == s, v, 0.0)
                            if w.any():
                                new[(*seen, int(s))] = w
                    now = new
                out |= {(y, seen): v.sum() for seen, v in now.items()}
            self.known[key] = dict(sorted(out.items()))
        return self.known[key]

    def _matrix(self, j: int, maps: tuple) -> np.ndarray:
        """From (y, d labels) to (the next y, the last d - 1 labels), for the moves of d steps."""
        d, A = self.d, self.grid.arrive[j]
        old, full = (self._histories(j, maps, c) for c in (d - 1, d))
        new = self._histories(j, maps[1:], d - 1)
        place, M = {k: i for i, k in enumerate(new)}, np.zeros((len(full), len(new)))
        for i, (y, seen) in enumerate(full):
            for x in np.flatnonzero((self.see[j] == seen[0]) & (A[y] > 0)):
                k = maps[0][x], seen[1:]
                if k in place:
                    M[i, place[k]] += A[y, x] * new[k] / old[y, seen[:-1]]
        return M

    def _plan(self):
        """For every node: its branches (next node, matrices), and how the last label is summed."""
        place, self.plan, made = {n: i for i, n in enumerate(self.nodes)}, [], {}
        for m, c in self.nodes:
            branches, last = [], self._mode(m, c)
            for a in self._open(last):
                maps = self._maps(m, (*c, a))
                for j in self.queues:
                    if (j, maps[j]) not in made:
                        made[j, maps[j]] = self._matrix(j, maps[j])
                after = (self._mode(m, (*c, a)[:1]), (*c, a)[1:])
                branches.append((place[after], [made[j, maps[j]] for j in self.queues]))
            cuts, cost = [], 0.0
            for j, s in enumerate(self._maps(m, c) if c else [()] * len(self.queues)):
                old, full = (list(self._histories(j, s, k)) for k in (self.d - 1, self.d))
                at = {k: i for i, k in enumerate(old)}
                cuts.append(np.searchsorted([at[y, seen[:-1]] for y, seen in full],
                                            np.arange(len(old))))
                cost = cost + self.grid._along(j, self.lost[j][[y for y, _ in old]])
            self.plan.append((branches, cuts, cost))
        self.shapes = [tuple(map(len, cuts)) for _, cuts, _ in self.plan]
        self.size = sum(int(np.prod(s)) for s in self.shapes)

    # --- the bound ----------------------------------------------------------------------------

    @staticmethod
    def _expect(matrices, W):
        """The product of the matrices, the ones that enlarge W the least first."""
        for j in sorted(range(len(matrices)), key=lambda j: np.divide(*matrices[j].shape)):
            W = np.moveaxis(np.tensordot(matrices[j], W, axes=([1], [j])), 0, j)
        return W

    def step(self, Q: list[np.ndarray]) -> list[np.ndarray]:
        """T Q: the best choice for every label of the current step, then the sum over them."""
        out = []
        for branches, cuts, cost in self.plan:
            W = None
            for i, matrices in branches:
                U = self._expect(matrices, Q[i])
                W = U if W is None else np.minimum(W, U, out=W)
            for j, cut in enumerate(cuts):
                W = np.add.reduceat(W, cut, axis=j)
            out.append(W + cost)
        return out

    def solve(self, tol: float = 1e-3, seconds: float = np.inf, most: int = 100_000):
        """(lower bound on the loss per arriving packet, how much larger it could get)."""
        Q, best, began = [np.zeros(s) for s in self.shapes], 0.0, time.time()
        for _ in range(most):
            new = self.step(Q)
            low = min(float((a - b).min()) for a, b in zip(new, Q))
            high = max(float((a - b).max()) for a, b in zip(new, Q))
            err = 4 * (max(map(sum, self.shapes)) + 9) * EPS * max(np.abs(q).max() for q in new)
            best = max(best, low - err)
            z = new[0].flat[0]
            Q = [q - z for q in new]
            if high - low < tol * high or time.time() - began > seconds:
                break
        return best / self.grid.rate, (high - low) / self.grid.rate
