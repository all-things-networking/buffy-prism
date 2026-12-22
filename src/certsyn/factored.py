"""Certificates for large queues, without listing the chain.

Some programs look at their queues only through "is it empty?". Then, once the registers (the
mode) and the set of non-empty queues are known, the program's decision is known, and every
queue moves on its own: it gains its own arrivals and loses the packets the program sends.
`Factored` reads this structure from the Buffy program. Its state is (mode, x), where x holds
the queue lengths at the start of a step. The arrivals come first, then the program looks at the
queues and sends. Only an empty queue can change between "empty" and "not empty" in the
arrivals, so given which queues are empty in x, the queues are still independent.

  `Template`           F(mode, x) = a sum of products of functions of single lengths, with a
                       number of terms that does not depend on the size of the queues
  `Template.check`     max of c + PF - F over every mode and every possible x. PF is again such
                       a sum, so the check needs no chain and stores nothing per state

As everywhere in certsyn, c + PF - F <= g in every state proves that the long-run average of c
is at most g, whatever F is and however it was found.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import map_coordinates

from .grid import EPS, Grid, traffic
from .pipeline import ARITH, COMPARE, Reader, Unsupported


class Factored:
    """The chain of one method with independent arrivals, as moves of single queues."""

    def __init__(self, text: str, name: str, reward: str):
        text = re.sub(r"//[^\n]*", "", text)
        rd = self.reader = Reader(text, name)
        self.arrivals = traffic(text)
        self.queues = [q for q in rd.queues if q in self.arrivals]
        if len(self.queues) < 3:
            raise Unsupported("fewer than three queues (list the chain instead)")
        caps = dict(re.findall(r"capacity\s+\w+\.(\w+)\s*=\s*(\w+)\s*;", text))
        self.cap = [int(rd.consts.get(caps[q], caps[q]) if not caps[q].isdigit() else caps[q])
                    for q in self.queues]
        m = re.search(rf"reward\s+{reward}\s*:\s*([^;]+);", text)
        parts = [re.fullmatch(r"drops-p\(\w+\.(\w+)\)", t.strip()) for t in m.group(1).split("+")]
        if not all(parts):
            raise Unsupported(f"reward {m.group(1)}")
        self.lossy = [q in {p.group(1) for p in parts} for q in self.queues]
        for n in rd.g.below([*(rd.env[r] for r in rd.registers), *(c for c, *_ in rd.moves)]):
            if rd.g.nodes[n][0] == "len":
                raise Unsupported("the program compares queue lengths")
        # Every mode that can be reached, and what the program does in it.
        start = tuple(rd.initial.get(r, 0) for r in rd.registers)
        self.modes, todo, self.acts = [start], [start], {}
        while todo:
            mode = todo.pop()
            for pat in product((0, 1), repeat=len(self.queues)):
                self.acts[mode, pat] = self._act(mode, pat)
                for _, nxt, _ in self.acts[mode, pat]:
                    if nxt not in self.modes:
                        self.modes.append(nxt)
                        todo.append(nxt)
        self.modes.sort()
        self.reach = self._reach(start)
        self.leaps = self._leaps()
        self.choices = sorted({m for m, _ in self.leaps})      # modes with a decision

    def _act(self, mode, pat) -> list[tuple[float, tuple, tuple]]:
        """(probability, next mode, packets sent per queue) of a step."""
        rd, g = self.reader, self.reader.g
        roots = [rd.env[r] for r in rd.registers] + [c for c, *_ in rd.moves]
        order = g.below(roots)
        draws = [i for i in order if g.nodes[i][0] == "draw"]
        regs, flags = dict(zip(rd.registers, mode)), dict(zip(self.queues, pat))
        out: dict[tuple, float] = {}
        for outcome in product((False, True), repeat=len(draws)):
            val, prob = dict(zip(draws, outcome)), 1.0
            for i, hit in val.items():
                prob *= g.nodes[i][2] if hit else 1 - g.nodes[i][2]
            for i in order:
                n = g.nodes[i]
                a = [val[x] for x in g.args(i)]
                if n[0] == "draw":
                    continue
                val[i] = (n[1] if n[0] == "const" else
                          (bool(regs[n[1]]) if n[1] in g.bits else regs[n[1]]) if n[0] == "reg"
                          else bool(flags[n[1]]) if n[0] == "flag" else
                          not a[0] if n[0] == "not" else int(a[0]) if n[0] == "num" else
                          (a[1] if a[0] else a[2]) if n[0] == "select" else
                          (a[0] and a[1]) if n[0] == "&&" else (a[0] or a[1]) if n[0] == "||"
                          else (COMPARE.get(n[0]) or ARITH[n[0]])(*a))
            nxt = tuple(int(val[rd.env[r]]) for r in rd.registers)
            sent = [0] * len(self.queues)
            for c, src, _, k in rd.moves:
                if val[c]:
                    sent[self.queues.index(src)] += k
            key = (nxt, tuple(sent))
            out[key] = out.get(key, 0.0) + prob
        return [(p, *k) for k, p in out.items()]

    # --- single queues ----------------------------------------------------------------------

    def move(self, j: int, sent: int, seen: int | None = None):
        """Queue j over one step, for every length at its start: [(probability, length after the
        arrivals and the sending, packets lost)]. With `seen`, given that the program sees an
        empty (0) or non-empty (1) queue; used only where the queue starts empty."""
        x, law = np.arange(self.cap[j] + 1), self.arrivals[self.queues[j]]
        if seen is not None:
            law = {a: p for a, p in law.items() if (a > 0) == bool(seen)}
            total = sum(law.values())
            law = {a: p / total for a, p in law.items()}
        return [(p, np.maximum(np.minimum(x + a, self.cap[j]) - sent, 0),
                 self.lossy[j] * np.maximum(x + a - self.cap[j], 0)) for a, p in law.items()]

    def sights(self, pat: tuple) -> list[tuple[float, tuple, tuple]]:
        """From a state where the queues are (non-)empty as in `pat`: (probability, what the
        program sees after the arrivals, `seen` for each queue)."""
        out = []
        for sight in product((0, 1), repeat=len(pat)):
            prob = 1.0
            for q, was, now in zip(self.queues, pat, sight):
                empty = self.arrivals[q].get(0, 0.0)
                prob *= float(now) if was else (1 - empty if now else empty)
            if prob > 0:
                out.append((prob, sight, tuple(None if was else now
                                               for was, now in zip(pat, sight))))
        return out

    def rate(self) -> float:
        """Packets arriving per step at the queues whose losses are counted."""
        return sum(a * p for q, x in zip(self.queues, self.lossy) if x
                   for a, p in self.arrivals[q].items())

    def _reach(self, start) -> dict:
        """mode -> for each pair of queues, which two lengths they can have together. A state
        is considered possible if all its pairs are."""
        pairs = list(combinations(range(len(self.queues)), 2))
        can = {m: {(a, b): np.zeros((self.cap[a] + 1, self.cap[b] + 1), dtype=bool)
                   for a, b in pairs} for m in self.modes}
        for a, b in pairs:
            can[start][a, b][0, 0] = True
        changed = True
        while changed:
            changed = False
            for mode, pat in self.acts:
                here = {(a, b): self.within(can[mode][a, b], pat[a], pat[b]) for a, b in pairs}
                if not all(x.any() for x in here.values()):
                    continue
                for _, sight, seen in self.sights(pat):
                    for (_, nxt, sent), (a, b) in product(self.acts[mode, sight], pairs):
                        x, y = np.nonzero(here[a, b])
                        for (_, ta, _), (_, tb, _) in product(self.move(a, sent[a], seen[a]),
                                                              self.move(b, sent[b], seen[b])):
                            if not can[nxt][a, b][ta[x], tb[y]].all():
                                can[nxt][a, b][ta[x], tb[y]] = changed = True
        return can

    @staticmethod
    def within(table: np.ndarray, x: int, y: int) -> np.ndarray:
        """The part of a pair's table where the queues are (non-)empty as x and y say."""
        out = np.zeros_like(table)
        cut = (slice(1, None) if x else slice(0, 1), slice(1, None) if y else slice(0, 1))
        out[cut] = table[cut]
        return out

    def possible(self, mode, X: np.ndarray) -> np.ndarray:
        """Which of the points X (points x queues) can occur in the mode."""
        return np.all([t[X[:, a], X[:, b]] for (a, b), t in self.reach[mode].items()], axis=0)

    def count(self, mode) -> int:
        """How many states of the mode are possible (all combinations whose pairs are)."""
        n, t = len(self.queues), self.reach[mode]
        total = 0
        for head in product(*(range(c + 1) for c in self.cap[:n - 3])):
            if not all(t[a, b][head[a], head[b]] for a, b in combinations(range(n - 3), 2)):
                continue
            ok = [np.all([t[a, b][head[a]] for a in range(n - 3)] or
                         [np.ones(self.cap[b] + 1, bool)], axis=0) for b in range(n - 3, n)]
            x, y, z = (t[n - 3, n - 2], t[n - 3, n - 1], t[n - 2, n - 1])
            x, y, z = (m.astype(np.int64) for m in (x, y, z))
            total += int(((ok[0][:, None] * x * ok[1]) * (y * ok[2] @ z.T)).sum())
        return total

    def _leaps(self) -> dict:
        """(mode, pattern) -> [(probability, next mode, path)] until the next decision. A path
        has one (packets sent, seen) per step. Modes in which the program has no choice, such as
        waiting out a change of connection, are passed through at once."""
        n, free = len(self.queues), {}
        for m in self.modes:
            acts = {tuple(self.acts[m, pat]) for pat in product((0, 1), repeat=n)}
            if len(acts) == 1 and len(act := acts.pop()) == 1 and act[0][1] != m:
                free[m] = act[0]
        out = {}
        for mode, pat in self.acts:
            if mode in free:
                continue
            total: dict[tuple, float] = {}
            for prob, sight, seen in self.sights(pat):
                for p, nxt, sent in self.acts[mode, sight]:
                    path = [(sent, seen)]
                    while nxt in free and len(path) <= len(self.modes):
                        path.append((free[nxt][2], (None,) * n))
                        nxt = free[nxt][1]
                    if nxt in free:
                        raise Unsupported("the program can wait forever")
                    key = nxt, tuple(path)
                    total[key] = total.get(key, 0.0) + prob * p
            out[mode, pat] = [(p, *key) for key, p in total.items()]
        return out


# --- the linear program ----------------------------------------------------------------------

def _room(v: np.ndarray, dv: np.ndarray) -> float:
    neg = dv < 0
    return min(1.0, float((-v[neg] / dv[neg]).min())) if neg.any() else 1.0


def _refined(apply, L, d: np.ndarray, b: np.ndarray, most: int = 12) -> np.ndarray:
    """Solve apply(x) = b by conjugate gradients, with the factor L of the matrix (scaled by d)
    as the preconditioner. The matrix is nearly singular close to the optimum, and the factor
    alone leaves errors that stop the interior-point method early."""
    def near(r):
        return d * cho_solve(L, d * r, check_finite=False)
    x = near(b)
    r = b - apply(x)
    z = near(r)
    p, rz = z, float(r @ z)
    start = float(np.abs(b).max())
    for _ in range(most):
        if not rz > 0 or np.abs(r).max() <= 1e-12 * start:
            break
        q = apply(p)
        pq = float(p @ q)
        if not pq > 0:
            break
        x, r = x + rz / pq * p, r - rz / pq * q
        z = near(r)
        rz, old = float(r @ z), rz
        p = z + rz / old * p
    return x


def minimax(A: np.ndarray, c: np.ndarray, t: np.ndarray, most: float = 100.0, low: float = 0.5,
            tol: float = 5e-3, iters: int = 90, start=None) -> tuple[np.ndarray, float]:
    """Coefficients |a| <= most that nearly minimise g = max((A a + c) / t, low), and that g.
    An interior-point method (Mehrotra's predictor-corrector). The limits on `a` give a start
    that is feasible for the problem and its dual, so the method cannot run away. `start` gives
    coefficients to begin from. Any result is safe to use, since the bound comes from
    `Template.check`."""
    A, c, t = np.vstack([A, np.zeros((1, A.shape[1]))]), np.r_[c, low], np.r_[t, 1.0]
    n, K = A.shape
    x = np.zeros(K + 1)
    if start is not None:
        x[:K] = np.clip(start, -0.95 * most, 0.95 * most)
    x[K] = ((A @ x[:K] + c) / t).max() * 1.1 + 1

    def slack():
        return np.maximum(np.r_[x[K] * t - c - A @ x[:K], most - x[:K], most + x[:K]], 1e-14)

    def rows(z):
        return np.r_[A @ z[:K] - t * z[K], z[:K], -z[:K]]

    def cols(u):
        return np.r_[A.T @ u[:n] + u[n:n + K] - u[n + K:], -(t @ u[:n])]
    s = slack()
    y = 1 / s[:n]
    y /= y @ t
    q = A.T @ y
    spare = max(1e-3, float(np.abs(q).mean()))
    y = np.r_[y, np.maximum(-q, 0) + spare, np.maximum(q, 0) + spare]
    goal = np.r_[np.zeros(K), 1.0]
    for _ in range(iters):
        rd, gap = -(goal + cols(y)), float(s @ y)
        if gap <= tol * max(x[K], 0.01) and np.abs(rd).max() < 1e-2:
            break
        h = y / s
        B = A * np.sqrt(h[:n])[:, None]
        H = np.empty((K + 1, K + 1))
        H[:K, :K] = B.T @ B
        H[:K, K] = H[K, :K] = -(A.T @ (h[:n] * t))
        H[K, K] = (h[:n] * t) @ t
        H[np.arange(K), np.arange(K)] += h[n:n + K] + h[n + K:]
        d = 1 / np.sqrt(np.diag(H))
        H = H * d[:, None] * d
        H[np.diag_indices(K + 1)] += 1e-13
        L = cho_factor(H, lower=True, overwrite_a=True, check_finite=False)

        def step(rc):
            dx = _refined(lambda v: cols(h * rows(v)), L, d, rd - cols(rc / s))
            ds = -rows(dx)
            return dx, ds, (rc - y * ds) / s
        dx, ds, dy = step(-s * y)
        mu = gap / len(s)
        after = float((s + _room(s, ds) * ds) @ (y + _room(y, dy) * dy)) / len(s)
        dx, ds, dy = step(min(1.0, (after / mu) ** 3) * mu - s * y - ds * dy)
        x, y = x + 0.99 * _room(s, ds) * dx, y + 0.99 * _room(y, dy) * dy
        s = slack()
    return x[:K], float(((A @ x[:K] + c) / t).max())


# --- templates -----------------------------------------------------------------------------

def curves(up, down):
    """Functions of one length: exponentials that grow towards the full queue at the rates `up`
    or towards the empty queue at the rates `down`, and indicators of the two ends."""
    def make(cap: int) -> np.ndarray:
        q = np.arange(cap + 1.0)
        return np.array([np.ones(cap + 1), *(np.exp(r * (q - cap)) for r in up),
                         *(np.exp(-r * q) for r in down), q == 0, q == cap], dtype=float)
    return make


@dataclass
class Template:
    """F(mode, x) = a sum of products of functions of single queue lengths, with one set of
    coefficients per mode in which the program has a choice.

    `functions(cap)` gives the functions, one per row, the constant first, with values between
    0 and 1. Every product over one or two queues is a term. Products over three or more
    queues use only the functions listed in `core`. The number of terms does not depend on the
    capacity of the queues."""

    chain: Factored
    functions: Callable[[int], np.ndarray]
    core: tuple[int, ...] = ()

    def __post_init__(self):
        self.phi = [self.functions(cap) for cap in self.chain.cap]
        self.m, self.n = len(self.phi[0]), len(self.phi)
        index = [(0,) * self.n]
        for r in range(1, self.n + 1):
            use = range(1, self.m) if r <= 2 else self.core
            for group in combinations(range(self.n), r):
                for choice in product(use, repeat=r):
                    at = dict(zip(group, choice))
                    index.append(tuple(at.get(j, 0) for j in range(self.n)))
        self.index = np.array(index)              # terms x queues: which function of each queue
        self.terms = len(index)
        self._after: dict = {}

    @property
    def K(self) -> int:
        return self.terms * len(self.chain.choices)

    def after(self, j: int, path: tuple) -> tuple[np.ndarray, np.ndarray]:
        """Queue j after the steps (sent, seen) of a path: the expected value of its functions,
        and the packets it is expected to lose on the way."""
        if (j, path) not in self._after:
            f, lost = self.phi[j], np.zeros(self.chain.cap[j] + 1)
            for sent, seen in reversed(path):
                step = self.chain.move(j, sent, seen)
                f = sum(p * f[:, to] for p, to, _ in step)
                lost = sum(p * (gone + lost[to]) for p, to, gone in step)
            self._after[j, path] = f, lost
        return self._after[j, path]

    def _next(self, path):
        """`after` for every queue."""
        got = [self.after(j, tuple((sent[j], seen[j]) for sent, seen in path))
               for j in range(self.n)]
        return [f for f, _ in got], [lost for _, lost in got]

    def _features(self, phi, X: np.ndarray) -> np.ndarray:
        """One row per point of X (points x queues), one column per term."""
        out = np.ones((len(X), self.terms))
        for j in range(self.n):
            out *= phi[j][:, X[:, j]].T[:, self.index[:, j]]
        return out

    def rows(self, mode, X: np.ndarray):
        """At points X of a mode: PF - F as a linear map of the coefficients, the expected cost
        until the next decision, and the expected number of steps until then."""
        ch, at = self.chain, {m: i * self.terms for i, m in enumerate(self.chain.choices)}
        D, c, steps = np.zeros((len(X), self.K)), np.zeros(len(X)), np.zeros(len(X))
        D[:, at[mode]:at[mode] + self.terms] -= self._features(self.phi, X)
        pats = X > 0
        for pat in np.unique(pats, axis=0):
            i = np.flatnonzero((pats == pat).all(axis=1))
            for p, nxt, path in ch.leaps[mode, tuple(int(z) for z in pat)]:
                phi, lost = self._next(path)
                D[i, at[nxt]:at[nxt] + self.terms] += p * self._features(phi, X[i])
                c[i] += p * sum(lost[j][X[i, j]] for j in range(self.n))
                steps[i] += p * len(path)
        return D, c, steps

    def value(self, a: np.ndarray, mode, X: np.ndarray, bound: float) -> np.ndarray:
        """F at points X of any mode. Where the program only waits, F follows from the next
        step: F = c + PF - bound."""
        ch = self.chain
        if mode in ch.choices:
            i = ch.choices.index(mode) * self.terms
            return self._features(self.phi, X) @ a[i:i + self.terms]
        (_, nxt, sent), = ch.acts[mode, (0,) * self.n]
        out = np.full(len(X), -bound)
        for step in product(*(ch.move(j, sent[j]) for j in range(self.n))):
            p = np.prod([z[0] for z in step])
            Y = np.stack([z[1][X[:, j]] for j, z in enumerate(step)], axis=1)
            lost = sum(z[2][X[:, j]] for j, z in enumerate(step))
            out += p * (lost + self.value(a, nxt, Y, bound))
        return out

    def check(self, a: np.ndarray, level: float | None = None, seed: int = 0, few: int = 40):
        """The proved bound: the largest (c + PF - F) / steps over every mode with a decision
        and every possible x, with the rounding error added. Where the program only waits, F is
        defined by equality, which adds nothing to the maximum. The lengths of the last three
        queues are handled as one array and the others value by value, so nothing is stored per
        state. With `level`, also returns points of each mode where the value is above it (for
        each value of the leading queues the highest and a few at random), for the search."""
        ch, n, T, rng = self.chain, self.n, self.terms, np.random.default_rng(seed)
        co = {}
        for i, m in enumerate(ch.choices):        # coefficients by the function of each queue
            co[m] = np.zeros((self.m,) * n)
            co[m][tuple(self.index.T)] = a[i * T:(i + 1) * T]
        worst, over = -np.inf, {m: [] for m in ch.choices}
        x, y, z = range(n - 3, n)
        for (mode, pat), act in ch.leaps.items():
            can = {(p, q): ch.within(t, pat[p], pat[q])
                   for (p, q), t in ch.reach[mode].items()}
            if not all(t.any() for t in can.values()):
                continue
            cut = [slice(1, None) if v else slice(0, 1) for v in pat]
            parts, size, steps = [(-1.0, mode, self.phi, None)], np.abs(co[mode]).sum(), 0.0
            for p, m, path in act:
                parts.append((p, m, *self._next(path)))
                size += p * (np.abs(co[m]).sum() + sum(v.max() for v in parts[-1][3]))
                steps += p * len(path)
            allowed = (can[x, y][cut[x], cut[y]][:, :, None]
                       & can[x, z][cut[x], cut[z]][:, None, :]
                       & can[y, z][cut[y], cut[z]][None, :, :])
            start = [0 if v == 0 else 1 for v in pat]
            for head in product(*(range(start[j], ch.cap[j] + 1 if pat[j] else 1)
                                  for j in range(n - 3))):
                if not all(can[p, q][head[p], head[q]] for p, q in combinations(range(n - 3), 2)):
                    continue
                ok = allowed
                for p, v in enumerate(head):
                    ok = ok & can[p, x][v, cut[x]][:, None, None] \
                        & can[p, y][v, cut[y]][None, :, None] & can[p, z][v, cut[z]][None, None, :]
                if not ok.any():
                    continue
                R = np.zeros(ok.shape)
                for p, m, phi, lost in parts:
                    C = co[m]
                    for j, v in enumerate(head):
                        C = np.tensordot(phi[j][:, v], C, axes=(0, 0))
                    C = np.tensordot(C, phi[z][:, cut[z]], axes=(2, 0))
                    C = np.tensordot(phi[y][:, cut[y]], C, axes=(0, 1))          # y, x fn, z
                    R += p * np.tensordot(phi[x][:, cut[x]], C, axes=(0, 1))
                    if lost is not None:
                        R += p * (sum(lost[j][v] for j, v in enumerate(head))
                                  + lost[x][cut[x]][:, None, None] + lost[y][cut[y]][:, None]
                                  + lost[z][cut[z]])
                R[~ok] = -np.inf
                flat = R.ravel()
                k = int(flat.argmax())
                err = 8.0 * (n * (self.m + 2) + len(act) + 8) * EPS * size
                worst = max(worst, (float(flat[k]) + err) / steps)
                if level is not None and flat[k] > level * steps:
                    hit = np.flatnonzero(flat > level * steps)
                    hit = np.r_[k, hit if len(hit) <= few else rng.choice(hit, few, replace=False)]
                    at = np.unravel_index(hit, R.shape)
                    over[mode].append(np.stack(
                        [*(np.full(len(hit), v) for v in head),
                         *(v + start[j] for j, v in zip((x, y, z), at))], axis=1))
        return worst, {m: np.unique(np.vstack(v), axis=0) for m, v in over.items() if v}


# --- finding a template proof -----------------------------------------------------------------

@dataclass
class Proof:
    """A proved bound `cost` on the long-run cost per step, and the template's coefficients."""

    template: Template
    a: np.ndarray
    cost: float
    lp: float                       # about the best cost this template can prove
    rounds: int
    seconds: float
    states: dict                    # mode -> the states that decided the coefficients


def sample(chain: Factored, mode, size: int, rng) -> np.ndarray:
    """Possible states of a mode: some with every queue near an end or on a coarse grid, some
    uniformly at random."""
    near = [np.unique(np.r_[0:4, c - 3:c + 1, np.linspace(0, c, 7).astype(int)]) for c in chain.cap]
    X = np.vstack([np.stack([rng.choice(v, 60_000) for v in near], axis=1),
                   np.stack([rng.integers(0, c + 1, 120_000) for c in chain.cap], axis=1)])
    X = np.unique(X, axis=0)
    X = X[chain.possible(mode, X)]
    return X if len(X) <= size else X[rng.choice(len(X), size, replace=False)]


def prove(template: Template, size_of, g: float, first: dict | None = None,
          seconds: float = 150.0, close: float = 1.03, states: int = 4000, keep: int = 24_000,
          margin: float = 1e-4, seed: int = 0, log=lambda text: None) -> Proof:
    """Fit a template by linear programs over a growing set of states. `size_of(mode, X)`
    guesses the size of F / g at states X, and `g` the cost; both only guide the search. Each
    round fits the coefficients on the states so far, checks them everywhere, and adds states
    where the check found more than the program promised. `margin` leaves room for the solver's
    tolerance. Ends when the proved cost is within the factor `close` of the program's."""
    T, chain, rng, began = template, template.chain, np.random.default_rng(seed), time.time()

    def rows(m, X):
        D, c, steps = T.rows(m, X)
        w = size_of(m, X)
        return D / w[:, None], c / g / w + margin, steps / w
    X = {m: sample(chain, m, states, rng) for m in chain.choices}
    for m, extra in (first or {}).items():
        X[m] = np.unique(np.vstack([X[m], extra[chain.possible(m, extra)]]), axis=0)
    D, c, t = (np.concatenate(z) for z in zip(*(rows(m, X[m]) for m in chain.choices)))
    who = np.concatenate([np.full(len(X[m]), i) for i, m in enumerate(chain.choices)])
    at = np.vstack([X[m] for m in chain.choices])
    # An orthogonal basis of the functions: exponentials with close rates are nearly equal.
    norm = np.abs(D).max(axis=0)
    live = norm > 1e-9
    e, V = np.linalg.eigh((D[:, live] / norm[live]).T @ (D[:, live] / norm[live]) / len(D))
    good = e > 1e-12 * e[-1]
    Z = np.zeros((T.K, int(good.sum())))
    Z[live] = V[:, good] / np.sqrt(e[good]) / norm[live][:, None]
    D, best, rounds, wild, a = D @ Z, None, 0, True, None
    while True:
        a, lp = minimax(D, c, t, tol=0.05 if wild else 5e-3, start=a)
        level = max(lp, 0.5)
        top, over = T.check(Z @ a * g, level * 1.004 * g, seed=rounds)
        rounds += 1
        wild = top > 50 * level * g
        if best is None or top < best[1]:
            best = (a, top)
        # The new solution can overshoot in states it has not seen. Points between it and the
        # best proof so far are often better proofs, and show which states to add.
        more = [over]
        for z in (0.03, 0.1, 0.25, 0.5, 0.75):
            mix = best[0] + z * (a - best[0])
            mid, seen = T.check(Z @ mix * g, level * 1.004 * g, seed=rounds)
            more.append(seen)
            if mid < best[1]:
                best = (mix, mid)
        log(f"round {rounds}: {len(c)} states, {Z.shape[1]} terms, program {lp:.4g}, "
            f"proved {best[1] / g:.4g} (last {top / g:.4g}), {time.time() - began:.0f} s")
        if best[1] <= close * level * g or time.time() - began > seconds:
            break
        if len(c) > keep:
            k = np.argsort(lp * t - c - D @ a)[:3 * keep // 4]
            D, c, t, who, at = D[k], c[k], t[k], who[k], at[k]
        for i, m in enumerate(chain.choices):
            Y = [seen[m] for seen in more if m in seen]
            if not Y:
                continue
            Y = np.unique(np.vstack(Y), axis=0)
            Y = Y if len(Y) <= 12_000 else Y[rng.choice(len(Y), 12_000, replace=False)]
            d, cy, ty = rows(m, Y)
            d = d @ Z
            k = np.argsort(lp * ty - cy - d @ a)
            k = np.unique(np.r_[k[:1200], rng.choice(k, min(len(k), 1000), replace=False)])
            D, c, t = np.vstack([D, d[k]]), np.r_[c, cy[k]], np.r_[t, ty[k]]
            who, at = np.r_[who, np.full(len(k), i)], np.vstack([at, Y[k]])
    k = np.argsort(lp * t - c - D @ a)[:6000]
    return Proof(T, Z @ best[0] * g, best[1], lp * g, rounds, time.time() - began,
                 {m: at[k][who[k] == i] for i, m in enumerate(chain.choices)})


def stretch(states: dict, old: int, new: int, rng) -> dict:
    """States of queues with capacity `old`, moved to capacity `new`: in proportion (three
    copies, two of them jittered), and with lengths near an end kept at that distance."""
    out = {}
    for m, X in states.items():
        far = np.rint(X * (new / old)).astype(int)
        ends = np.where(X <= 2, X, np.where(X >= old - 2, new - (old - X), far))
        out[m] = np.unique(np.clip(np.vstack(
            [far, ends, *(far + rng.integers(-2, 3, X.shape) for _ in range(2))]), 0, new), axis=0)
    return out


@dataclass
class Trend:
    """How F and the cost grow with the capacity, from exact solutions of two small sizes. For
    large queues, log F grows in proportion when lengths and capacity do."""

    small: int
    cost: float
    decay: float                    # the cost falls by this factor exp(-decay) per packet
    logs: dict

    @classmethod
    def of(cls, make: Callable[[int], tuple[Factored, "Grid"]], a: int, b: int) -> "Trend":
        costs = []
        for cap in (a, b):
            chain, grid = make(cap)
            lo, hi, F = grid.solve(grid.choose(), tol=1e-3)
            costs.append(float(np.sqrt(lo * hi)))
        F = dict(zip(grid.modes, (F - F.min()).reshape(-1, *grid.shape)))
        logs = {m: np.log(np.maximum(F[m] / costs[1], 1.0)) for m in chain.choices}
        return cls(b, costs[1], float(np.log(costs[0] / costs[1]) / (b - a)), logs)

    def guess(self, cap: int) -> float:
        return self.cost * float(np.exp(-self.decay * (cap - self.small)))

    def size_of(self, cap: int):
        k = cap / self.small
        return lambda m, X: np.exp(np.minimum(30.0, k * map_coordinates(
            self.logs[m], np.asarray(X, dtype=float).T / k, order=1, mode="nearest")))
