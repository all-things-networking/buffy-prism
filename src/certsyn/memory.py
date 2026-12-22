"""Write what a program remembers, for hardware that sees little of its queues.

The sketch leaves one choice open. The hardware shows the program an observation, such as which
queues are non-empty. A register with K values is added, and the program becomes a table

    (observation, register)  ->  (choice, next value of the register).

`Memory` evaluates such a table exactly on the grid of queue lengths (grid.py), with one copy of the
grid per value of the register. Every value it returns is a proved bound, as in Grid.solve.

`search` improves tables. For the current table, let D be the frequencies of its states and V its
long-run values. The sum of D V(next state) over the states behind one entry of the table says, to
first order, how good every other content of that entry would be. The search changes the entries
with the largest gains, evaluates the new table, and halves the number of changes if that did not
help. A program that sees only part of the state can get stuck in a local optimum, so the search
restarts many times from the best table with some entries changed at random.

`as_code` turns a table with a one-bit register into two conditions from a grammar.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .grid import EPS, Grid
from .guide import propose, simplify


@dataclass
class Table:
    act: np.ndarray                  # [observation, register]: the open choice
    next: np.ndarray                 # [observation, register]: the register afterwards
    loss: float = np.inf             # proved upper bound, per arriving packet
    V: np.ndarray | None = None


class Memory:
    def __init__(self, grid: Grid, symbols: list[str], K: int, reader=None):
        """`symbols` are the variables of the program that the hardware shows it."""
        if any(len(grid.to[a]) > 1 for a in grid.acts):
            raise ValueError("programs with coins are not supported")
        self.grid, self.K, self.symbols = grid, K, symbols
        self.modes, self.size = len(grid.modes), grid.size
        self.n = self.modes * self.size                # states per value of the register
        self.to = [grid.to[a][0][1].ravel() for a in (0, 1)]
        seen = np.stack([grid.symbol(s, reader).ravel() for s in symbols])
        self.cases, self.of = np.unique(seen, axis=1, return_inverse=True)
        self.cases, self.of = self.cases.T, self.of.ravel()       # [observation, symbol]
        self.O = len(self.cases)
        # The choice matters only in some observations, such as when no change is under way.
        self.free = np.bincount(self.of, self.to[0] != self.to[1], self.O) > 0

    def moves(self, t: Table) -> np.ndarray:
        """The next state of every (register, mode, lengths after the arrivals)."""
        out = np.empty((self.K, self.n), dtype=np.int64)
        for r in range(self.K):
            out[r] = np.where(t.act[self.of, r], self.to[1], self.to[0]) + \
                t.next[self.of, r] * self.n
        return out

    def _arrivals(self, W, back=False):
        return self.grid.arrivals(W.reshape(self.K * self.modes, self.size), back).reshape(
            self.K, self.n)

    def solve(self, T, V=None, tol: float = 2e-4, most: int = 4000, above: float = np.inf):
        """(lower, upper, V): proved bounds on the loss per arriving packet."""
        V, rate = np.zeros(T.shape) if V is None else V, self.grid.rate
        cost = np.tile(self.grid.cost, self.modes)
        keep, last = 0.0, np.inf
        for i in range(1, most + 1):
            new = self._arrivals(V.ravel()[T]) + cost
            if i % 4 == 0 or i == most:
                d = new - V
                lo, hi = float(d.min()), float(d.max())
                if hi - lo <= tol * hi or lo > above * rate or i == most:
                    break
            if i % 64 == 0:
                keep, last = 0.5 if hi - lo > 0.7 * last else keep, hi - lo     # as in Grid.solve
                V, new = V - V[0, 0], new - new[0, 0]
            V = keep * V + (1 - keep) * new if keep else new
        err = 2 * (sum(self.grid.shape) + 9) * EPS * (2 * np.abs(V).max() + cost.max())
        return (lo - err) / rate, (hi + err) / rate, V

    def frequencies(self, T, D=None, tol: float = 1e-6, most: int = 4000):
        """(D, Y): how often each state starts a step, and how often it is seen by the program."""
        if D is None:
            D = np.zeros(T.shape)
            D[0, 0] = 1.0
        for i in range(1, most + 1):
            Y = self._arrivals(D, back=True)
            new = np.bincount(T.ravel(), weights=Y.ravel(), minlength=Y.size).reshape(D.shape)
            gone = float(np.abs(new - D).sum())
            D = (D + new) / 2 if i % 512 > 256 else new
            if gone < tol:
                break
        return D, self._arrivals(D, back=True)

    def scores(self, V, Y) -> np.ndarray:
        """[observation, register, choice, next register]: the value of each content of each
        entry, summed over the states behind the entry."""
        G = np.full((self.O, self.K, 2, self.K), np.inf)
        for r in range(self.K):
            for a in (0, 1):
                for m in range(self.K):
                    G[:, r, a, m] = np.bincount(self.of, Y[r] * V[m][self.to[a]], self.O)
        G[~self.free, :, 1] = np.inf
        return G

    def improve(self, t: Table, until: float = np.inf, most: int = 200) -> Table:
        """Change entries as long as that lowers the loss."""
        T, D, share = self.moves(t), None, 1.0
        _, now, V = self.solve(T, t.V)
        for _ in range(most):
            if time.time() > until:
                break
            D, Y = self.frequencies(T, D)
            G = self.scores(V, Y).reshape(self.O, self.K, -1)
            own = np.take_along_axis(G, (t.act * self.K + t.next)[:, :, None], axis=2)[:, :, 0]
            best, gain = G.argmin(axis=2), own - G.min(axis=2)
            order, count = np.argsort(-gain.ravel()), int((gain > 1e-12).sum())
            k, better = max(1, int(count * share)), None
            while count and better is None:
                act, new, c = t.act.copy(), t.next.copy(), order[:k]
                act.ravel()[c], new.ravel()[c] = (best.ravel()[c] // self.K).astype(bool), \
                    best.ravel()[c] % self.K
                s = Table(act, new)
                T2 = self.moves(s)
                _, x, V2 = self.solve(T2, V, above=now)
                if x < now * (1 - 1e-5):
                    better = s, T2, V2, x
                elif k == 1:
                    break
                else:
                    k = max(1, k // 3)
            if better is None:
                break
            t, T, V, now = better
            share = min(1.0, 2 * k / count)
        return Table(t.act, t.next, now, V)

    def starts(self) -> list[Table]:
        """Never change the register, or count up in one kind of observation. The first symbol
        should be 0 when the choice 1 is a sensible one."""
        out, r = [], np.tile(np.arange(self.K), (self.O, 1))
        act = np.repeat((self.free & (self.cases[:, 0] == 0))[:, None], self.K, axis=1)
        out.append(Table(act, r))
        for j in range(len(self.symbols) if self.K > 1 else 0):
            up = np.minimum(r + (self.cases[:, j] > 0)[:, None], self.K - 1)
            out.append(Table(act, np.where(act, 0, up)))
        return out

    def widen(self, t: Table) -> Table:
        """The same behaviour with this (larger) register. New values start as copies."""
        old = t.act.shape[1]
        copy = np.arange(self.K) % old
        return Table(t.act[:, copy], t.next[:, copy])

    def tidy(self, t: Table) -> Table:
        """The same table with a tight bound. Entries that never come up lead back to the start,
        because the bound covers all states, also those that the program never reaches."""
        used = self.used(t)
        s = Table(np.where(used, t.act, (self.cases[:, :1] == 0) & self.free[:, None]),
                  np.where(used, t.next, 0))
        _, s.loss, s.V = self.solve(self.moves(s), tol=1e-6, most=100_000)
        return s

    def used(self, t: Table) -> np.ndarray:
        """[observation, register]: does the entry ever come up?"""
        _, Y = self.frequencies(self.moves(t))
        return np.stack([np.bincount(self.of, y, self.O) for y in Y], axis=1) > 1e-15


def search(mem: Memory, seconds: float, starts=(), seed: int = 0, log=lambda text: None) -> Table:
    """The best table found in the given time."""
    rng, began, best, tried = np.random.default_rng(seed), time.time(), None, 0
    todo = [*starts, *mem.starts()]
    while todo or time.time() - began < seconds:
        if todo:
            t = todo.pop(0)
        else:                                          # change some entries of the best table
            t = Table(best.act.copy(), best.next.copy(), V=best.V)
            c = rng.integers(0, t.act.size, rng.integers(1, 3 + 16 * min(mem.K - 1, 2)))
            t.next.ravel()[c] = rng.integers(0, mem.K, len(c))
            c = rng.choice(np.flatnonzero(np.repeat(mem.free, mem.K)), rng.integers(1, 6))
            t.act.ravel()[c] ^= True
        t, tried = mem.improve(t, until=began + 1.3 * seconds), tried + 1
        if best is None or t.loss < best.loss * (1 - 1e-6):
            best = t
            log(f"    table {tried}: {t.loss:.5f}  [{time.time() - began:.0f} s]")
        if best is not None and time.time() - began > 1.3 * seconds:
            break
    return best


def as_code(mem: Memory, t: Table, holds: dict[str, np.ndarray], depth: int, first: int = 0,
            rounds: int = 8, each: int = 12):
    """Two conditions for a table with a one-bit register: one for the choice, one for the next
    value of the register. They are fitted in turn, and `first` says which one comes first.
    `holds` gives each comparison's truth value as [observation, register]. Returns (condition
    for the choice, condition for the register, table)."""
    names = [n for n in holds]
    F = np.stack([holds[n].ravel() for n in names])
    _, keep = np.unique(F, axis=0, return_index=True)
    names, F = [names[i] for i in sorted(keep)], F[sorted(keep)].astype(np.float32)

    def text(c):
        return f"({text(c[1])}) {c[0]} ({text(c[2])})" if isinstance(c, tuple) else names[c]

    def truth(c):
        if isinstance(c, tuple):
            a, b = truth(c[1]), truth(c[2])
            return a & b if c[0] == "&&" else a | b
        return F[c] > 0
    codes, best, stale = [None, None], None, 0
    t = Table(t.act, t.next, t.loss, t.V)
    for i in range(2 * rounds):
        part = (i + first) % 2                         # 0: the choice, 1: the register
        T = mem.moves(t)
        _, t.loss, t.V = mem.solve(T, t.V)
        G = mem.scores(t.V, mem.frequencies(T)[1])
        if part == 0:
            G[~mem.free, :, 1] = G[~mem.free, :, 0]
            pair = [np.take_along_axis(G[:, :, a], t.next[:, :, None], axis=2) for a in (0, 1)]
        else:
            pair = [np.take_along_axis(G[:, :, :, m], t.act[:, :, None].astype(int), axis=2)
                    for m in (0, 1)]
        w = (pair[1] - pair[0]).ravel()
        found, had = None, codes[part]
        some = [0] if had is None else [had]           # any condition, if nothing depends on it
        if np.abs(w).sum() > 0:
            got, _ = propose(w, F, depth, 300, each)
            some += [simplify(c, F) for d in got for _, c in got[d][:each]]
        for c in some:
            y = truth(c).reshape(t.act.shape)
            s = Table(y & mem.free[:, None], t.next) if part == 0 else Table(t.act, y.astype(int))
            _, s.loss, s.V = mem.solve(mem.moves(s), t.V, above=np.inf if not found
                                       else found[0].loss)
            if found is None or s.loss < found[0].loss * (1 - 1e-6):
                found = s, c
        t, codes[part] = found
        if None in codes:
            continue
        if best is None or t.loss < best[2].loss * (1 - 1e-5):
            best, stale = (text(codes[0]), text(codes[1]), t), 0
        else:
            stale += 1
            if stale > 1:
                break
    return best
