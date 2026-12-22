"""Exact values of a program on the full grid of queue lengths, without listing its chain.

A step of the chain has two parts. First every queue gains its own arrivals, and loses the
packets that do not fit. The queues do this independently, so its expectation is one small matrix
per queue. Then the program looks at the lengths and moves packets, which sends every point of
the grid to one other point (or to one per outcome of the program's coins). `Grid` reads both
parts from the Buffy program, for any condition the program may contain.

A gap in the code can be left open as a choice. With V a value per (registers, lengths), and
T V (x) = c(x) + E[min over the choices of V(next)],

    min (T V - V)  <=  the long-run cost of every program that fills the gap,

and for one program, with its own choice in place of the minimum, max (T V - V) is an upper
bound. Both hold for every V, so the iteration that finds V needs no trust.
"""

from __future__ import annotations

import re
from itertools import product

import numpy as np

from .pipeline import COMPARE, Reader, Unsupported

EPS = np.finfo(float).eps
ARITH = {"+": np.add, "-": np.subtract, "*": np.multiply, "min": np.minimum, "max": np.maximum}


def traffic(text: str) -> dict[str, dict[int, float]]:
    """queue -> {packets arriving in a step: probability}."""
    out = {}
    for q, dist in re.findall(r"(?m)^\s*traffic\s+\w+\.(\w+)\s*~\s*([^;]+);", text):
        m = re.fullmatch(r"bernoulli\(([\d.]+)\)", dist.strip())
        if m:
            law = {1: float(m.group(1))}
        elif re.fullmatch(r"\{[\d.:,\s]+\}", dist.strip()):
            law = {int(a): float(p) for a, p in re.findall(r"(\d+)\s*:\s*([\d.]+)", dist)}
        else:
            raise Unsupported(f"traffic {dist.strip()}")
        law[0] = 1.0 - sum(p for a, p in law.items() if a)
        out[q] = {a: p for a, p in sorted(law.items()) if p > 0}
    return out


class Grid:
    """The chain of one method. States are (mode, x): the registers, and the queue lengths at
    the start of a step, before the arrivals. Arrays have one row per mode and one column per
    point of the grid of lengths."""

    def __init__(self, text: str, name: str, reward: str, choice: str | None = None):
        """`choice` names the probability constant of a coin whose outcome is left open."""
        text = re.sub(r"//[^\n]*", "", text)
        rd = self.reader = Reader(text, name, (choice,) if choice else ())
        arrivals = traffic(text)
        self.queues = [q for q in rd.queues if q in arrivals]
        caps = dict(re.findall(r"capacity\s+\w+\.(\w+)\s*=\s*(\w+)\s*;", text))
        self.cap = [int(caps[q]) if caps[q].isdigit() else int(rd.consts[caps[q]])
                    for q in self.queues]
        self.shape = tuple(c + 1 for c in self.cap)
        self.size = int(np.prod(self.shape))
        m = re.search(rf"reward\s+{reward}\s*:\s*([^;]+);", text)
        parts = [re.fullmatch(r"drops-p\(\w+\.(\w+)\)", t.strip()) for t in m.group(1).split("+")]
        if not all(parts):
            raise Unsupported(f"reward {m.group(1)}")
        lossy = {p.group(1) for p in parts}
        self.rate = sum(a * p for q in lossy for a, p in arrivals[q].items())
        self.arrive, cost = [], np.zeros(self.shape)
        for j, q in enumerate(self.queues):
            x, A = np.arange(self.shape[j]), np.zeros((self.shape[j],) * 2)
            lost = np.zeros(self.shape[j])
            for a, p in arrivals[q].items():
                A[x, np.minimum(x + a, self.cap[j])] += p
                lost += p * np.maximum(x + a - self.cap[j], 0)
            self.arrive.append(A)
            if q in lossy:
                cost = cost + self._along(j, lost)
        self.cost = cost.ravel()
        self._read(choice)

    def _along(self, j: int, v: np.ndarray) -> np.ndarray:
        return np.reshape(v, [-1 if i == j else 1 for i in range(len(self.shape))])

    # --- what the program does ----------------------------------------------------------------

    def _values(self, roots, mode: dict, coins: dict) -> dict[int, np.ndarray]:
        """Every node the roots need, as an array over the lengths (after the arrivals)."""
        g, val = self.reader.g, {}
        for i in g.below(roots):
            n = g.nodes[i]
            a = [val[x] for x in g.args(i)]
            if n[0] == "const":
                val[i] = np.asarray(n[1])
            elif n[0] == "reg":
                v = mode[n[1]]
                val[i] = np.asarray(bool(v) if n[1] in g.bits else v)
            elif n[0] in ("len", "flag"):
                j = self.queues.index(n[1])
                x = self._along(j, np.arange(self.shape[j]))
                val[i] = x > 0 if n[0] == "flag" else x
            elif n[0] == "draw":
                val[i] = np.asarray(coins[i])
            elif n[0] == "not":
                val[i] = ~a[0]
            elif n[0] == "num":
                val[i] = a[0].astype(int)
            elif n[0] == "select":
                val[i] = np.where(a[0], a[1], a[2])
            elif n[0] in ("&&", "||"):
                val[i] = a[0] & a[1] if n[0] == "&&" else a[0] | a[1]
            else:
                val[i] = (COMPARE.get(n[0]) or ARITH[n[0]])(*a)
        return val

    def _read(self, choice):
        rd, g = self.reader, self.reader.g
        roots = [*(rd.env[r] for r in rd.registers), *(c for c, *_ in rd.moves)]
        draws = [i for i in g.below(roots) if g.nodes[i][0] == "draw"]
        free = [i for i in draws if g.nodes[i][2] == choice]
        chance = [i for i in draws if i not in free]
        self.start = tuple(int(rd.initial.get(r, 0)) for r in rd.registers)
        self.modes, rows = [self.start], []
        place = {self.start: 0}
        k = 0
        while k < len(self.modes):
            mode, row = dict(zip(rd.registers, self.modes[k])), {}
            for act in ((0, 1) if free else (0,)):
                for flips in product((False, True), repeat=len(chance)):
                    p = 1.0
                    for i, hit in zip(chance, flips):
                        p *= g.nodes[i][2] if hit else 1 - g.nodes[i][2]
                    coins = dict(zip(chance, flips)) | {i: bool(act) for i in free}
                    val = self._values(roots, mode, coins)
                    new = [np.broadcast_to(val[rd.env[r]], self.shape).astype(int).ravel()
                           for r in rd.registers]
                    at = np.zeros(self.size, dtype=np.int64)
                    for j, q in enumerate(self.queues):
                        sent = sum(val[c] * n for c, src, _, n in rd.moves if src == q)
                        x = np.maximum(self._along(j, np.arange(self.shape[j])) - sent, 0)
                        at = at * self.shape[j] + np.broadcast_to(x, self.shape).ravel()
                    if new:
                        kinds, which = np.unique(np.stack(new, axis=1), axis=0,
                                                 return_inverse=True)
                    else:
                        kinds, which = np.zeros((1, 0), int), np.zeros(self.size, int)
                    ids = []
                    for m in map(tuple, kinds.tolist()):
                        if m not in place:
                            place[m] = len(self.modes)
                            self.modes.append(m)
                        ids.append(place[m])
                    row[act, flips] = p, at + np.asarray(ids)[which.ravel()] * self.size
            rows.append(row)
            k += 1
        self.acts = sorted({a for a, _ in rows[0]})
        # to[act] = [(probability, target of every state)], one entry per outcome of the coins
        self.to = {a: [(rows[0][a, f][0], np.stack([r[a, f][1] for r in rows]))
                       for f in product((False, True), repeat=len(chance))] for a in self.acts}

    def symbol(self, name: str) -> np.ndarray:
        """A local variable or register of the program in every (mode, lengths after the
        arrivals). Registers are read as they are at the start of the step."""
        rd, out = self.reader, []
        for m in self.modes:
            mode = dict(zip(rd.registers, m))
            if name in mode:
                out.append(np.full(self.size, mode[name]))
            else:
                i = rd.env[name]
                v = self._values([i], mode, {})[i]
                out.append(np.broadcast_to(v, self.shape).astype(int).ravel())
        return np.stack(out)

    # --- one step -----------------------------------------------------------------------------

    def choose(self, pick: np.ndarray | None = None) -> list[tuple[float, np.ndarray]]:
        """The moves of one program: the open choice is 1 where `pick` is true."""
        if pick is None:
            return self.to[0]
        return [(p, np.where(pick, b, a)) for (p, a), (_, b) in zip(self.to[0], self.to[1])]

    def after(self, V: np.ndarray, moves) -> np.ndarray:
        """E V(next) from the lengths after the arrivals."""
        flat = V.ravel()
        if len(moves) == 1:
            return flat[moves[0][1]]
        return sum(p * flat[t] for p, t in moves)

    def arrivals(self, W: np.ndarray, back: bool = False) -> np.ndarray:
        """The expectation over the arrivals, or with `back` the arrivals' effect on a
        distribution of the lengths."""
        m, n = len(W), len(self.shape)
        left, right = m, self.size
        for j in range(n):
            A = self.arrive[j].T if back else self.arrive[j]
            right //= self.shape[j]
            W = np.matmul(A, W.reshape(left, self.shape[j], right))
            left *= self.shape[j]
        return W.reshape(m, self.size)

    # --- values -------------------------------------------------------------------------------

    def solve(self, moves=None, V=None, tol: float = 1e-6, most: int = 200_000,
              above: float = np.inf):
        """(lower, upper, V) for one program, or with `moves` None for the best choice in every
        state. The bounds are proved: they hold for this V whatever its accuracy, and include
        the rounding error of the last step. Costs are per step. Stops early once the lower
        bound is over `above`."""
        V = np.zeros((len(self.modes), self.size)) if V is None else V
        outcomes, keep, last = len(self.to[0]), 0.0, np.inf
        for t in range(1, most + 1):
            if moves is None:
                W = np.minimum(self.after(V, self.to[0]), self.after(V, self.to[1]))
            else:
                W = self.after(V, moves)
            new = self.arrivals(W) + self.cost
            if t % 4 == 0 or t == most:
                d = new - V
                lo, hi = float(d.min()), float(d.max())
                if hi - lo <= tol * abs(hi) or lo > above or t == most:
                    break
            if t % 64 == 0:
                # A program that runs in cycles, such as a timer, never settles under plain
                # iteration. Averaging with the previous values makes it settle.
                if hi - lo > 0.7 * last:
                    keep = 0.5
                last = hi - lo
                V = V - V[0, 0]
                new = new - new[0, 0]
            V = keep * V + (1 - keep) * new if keep else new
        ops = 2 * (sum(self.shape) + outcomes + 8)
        err = ops * EPS * (2 * np.abs(V).max() + self.cost.max())
        return lo - err, hi + err, V

    def frequencies(self, moves, D=None, tol: float = 1e-6, most: int = 200_000) -> np.ndarray:
        """How often each (mode, lengths after the arrivals) occurs in the long run."""
        if D is None:
            D = np.zeros((len(self.modes), self.size))
            D[0, 0] = 1.0
        keep, last = 0.0, np.inf
        for t in range(1, most + 1):
            X = self.arrivals(D, back=True)
            flat = X.ravel()
            new = sum(p * np.bincount(to.ravel(), weights=flat, minlength=flat.size)
                      for p, to in moves).reshape(D.shape)
            gone = float(np.abs(new - D).sum())
            if t % 64 == 0:
                keep, last = (0.5 if gone > 0.7 * last else keep), gone
            D = keep * D + (1 - keep) * new if keep else new
            if gone < tol:
                break
        return self.arrivals(D, back=True)
