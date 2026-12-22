"""Proofs for a network from one contract per program.

N programs run on their own switches. In every step program i sends d_i packets, which it records
in a register, to a shared link that sends `rate` packets per step. The link's queue follows

    q' = max(q + d_1 + ... + d_N - rate, 0),

so q counts what is left after the link has sent. In Buffy, packets that cross a connection wait in the
buffer until the next step, and a buffer for q packets needs room for q + rate.

The chain of the whole network is the product of the programs' chains and q, far too large to list.
`Link` bounds P(q >= b) from facts about the programs one at a time.

Let S_n be the packets that arrived in the last n steps, minus n * rate. In the long run, q >= b
with b > 0 means that some S_n is at least b, so some n has S_n >= b > S_(n-1). Hence

    max_n P(S_n >= b)  <=  P(q >= b)  <=  sum_n P(S_n >= b > S_(n-1)).

The programs are independent, so the law of S_n is a convolution of one law per program. In the
long run each program is in its stationary distribution, wherever it started, unless its chain has a
period. Programs with a period, such as those that send in every second step, can take turns if they
share a clock, or all send at once. For them, `Module` has to know which state variable is the clock,
and `Link` by how much each program's clock is ahead. The bounds are then averages over the phases of
the clock, and the programs are independent given the phase. The second event also depends on the packets sent in the oldest step of the window, because
S_n - S_(n-1) is that step's arrivals minus the rate. The contract of a program is therefore

  `Module.windows`   the joint law of the packets sent in n steps and in the first of them, for
                     every n up to a horizon
  `Module.ends`      the same with the packets of each of the last one or two steps as well, for the
                     loss at a link with little space (`Link.lost`)
  `Module.beyond`    for the longer windows, numbers x and m for some theta, with
                     E exp(theta * packets sent in n steps) <= x m^(n - horizon)

The contract does not mention the program's states, the other programs or the link.

All bounds are for the long run. A program that almost never leaves a cycle has no period, but two
copies of it stay in step, or out of step, for a very long time, and the bounds do not cover that time.
"""

from __future__ import annotations

from math import comb, exp, expm1, log

import numpy as np
import scipy.fft
import scipy.sparse as sp
from scipy.sparse.csgraph import breadth_first_order, connected_components
from scipy.sparse.linalg import splu

EPS = np.finfo(float).eps


def merge(P: sp.csr_matrix, label: np.ndarray) -> tuple[np.ndarray, float]:
    """A partition that refines `label` and gives equal states equal probabilities of moving into
    every class, so that the future labels of states in one class have the same law. Also the
    largest relative difference between such probabilities, which is a rounding error."""
    part = np.unique(label, axis=0, return_inverse=True)[1].ravel()
    while True:
        into = P @ sp.csr_matrix((np.ones(len(part)), (np.arange(len(part)), part)))
        into.sort_indices()
        # Rows whose entries agree to about nine digits get equal marks.
        entry = np.stack([into.indices, np.round(np.log(into.data) * 1e9)], axis=1)
        kinds = np.unique(entry, axis=0, return_inverse=True)[1].ravel()
        marks = np.random.default_rng(0).integers(0, 2**63, (kinds.max() + 1, 2), dtype=np.uint64)
        sums = np.stack([np.add.reduceat(marks[kinds, c], into.indptr[:-1]) for c in (0, 1)], axis=1)
        _, new = np.unique(np.column_stack([part.astype(np.uint64), sums]), axis=0,
                           return_inverse=True)
        if new.max() == part.max():
            break
        part = new.ravel()
    one = np.unique(part, return_index=True)[1]
    same = into[one][part]
    same.sort_indices()
    if (same.indptr != into.indptr).any() or (same.indices != into.indices).any():
        raise ValueError("the merged states differ")
    apart = float(abs(same.data / into.data - 1).max())
    if apart > 1e-12:
        raise ValueError("the merged states differ")
    return part, apart


def period(P: sp.csr_matrix, state: int) -> int:
    """The period of the chain, from the distances to `state`, which it visits again and again."""
    order, back = breadth_first_order(P, state)
    far = np.full(P.shape[0], -1)
    far[state] = 0
    for s in order[1:]:
        far[s] = far[back[s]] + 1
    E = P.tocoo()
    seen = far[E.row] >= 0
    return int(np.gcd.reduce(np.abs(far[E.row] + 1 - far[E.col])[seen]))


class Module:
    """The chain of one program, and the packets it sent in the step that led to each state.
    States that no future output can tell apart are merged first."""

    def __init__(self, P, sent, clock=None):
        P, sent = sp.csr_matrix(P), np.asarray(sent, dtype=int)
        P.eliminate_zeros()
        clock = np.zeros(len(sent), int) if clock is None else np.asarray(clock, dtype=int)
        self.part, self.apart = merge(P, np.column_stack([sent, clock]))
        one = np.unique(self.part, return_index=True)[1]
        self.P = (P @ sp.csr_matrix((np.ones(len(sent)), (np.arange(len(sent)), self.part))))[one]
        self.P.sort_indices()
        self.sent, self.clock = sent[one], clock[one]
        self.phases = int(self.clock.max()) + 1
        E = self.P.tocoo()
        if (self.clock[E.col] != (self.clock[E.row] + 1) % self.phases).any():
            raise ValueError("the clock has to move on by one in every step")
        self.n, self.most = len(self.sent), int(self.sent.max())
        # `slip` covers the rounding of one step: a product with P, and the sum of up to `terms`
        # entries of the given chain in each entry of P. Probabilities that differ by a factor of up
        # to 1 + e change every entry of the stationary distribution by at most (1 + e)^(2 n).
        terms = int(np.diff(P.indptr).max()) + 4
        self.slip = self.apart + (self.n + 9 + terms) * EPS
        self.pi = self._stationary() * (1 + 3 * self.n * (self.apart + terms * EPS))
        self._windows, self._growth, self._beyond, self._ends = {}, {}, {}, {}

    def _stationary(self) -> np.ndarray:
        """An upper bound on every entry of the stationary distribution. It is a few 1e-9 too large in
        relative terms, and more for tiny entries and for chains that almost never leave a set of
        states.

        With 0 a frequent state, pi(s) / pi(0) is the smallest v >= 0 with
        v(s) = P(0, s) + sum_{r != 0} v(r) P(r, s). Every v that is at least the right-hand side
        is above it, and every bounded w that is at most the right-hand side is below it."""
        if self.n == 1:
            return np.ones(1)
        x = np.full(self.n, 1 / self.n)
        T = self.P.T.tocsr()
        for _ in range(500):
            x = (x + T @ x) / 2
        parts, part = connected_components(self.P, connection="strong")
        E = self.P.tocoo()
        if parts - len(np.unique(part[E.row[part[E.row] != part[E.col]]])) > 1:
            raise ValueError("the program has several sets of states that it never leaves")
        zero = int(x.argmax())
        if (d := period(self.P, zero)) != self.phases:
            raise ValueError(f"the program has a period of {d} steps and a clock of {self.phases}")
        rest = np.flatnonzero(np.arange(self.n) != zero)
        R = self.P[rest][:, rest].T.tocsc()
        first = np.asarray(self.P[zero, rest].todense()).ravel()
        lu = splu((sp.identity(len(rest), format="csc") - R).tocsc())
        u, room = np.maximum(lu.solve(first), 0.0), lu.solve(np.ones(len(rest)))
        size = int(np.diff(R.tocsr().indptr).max()) + 5
        for eta in 10.0 ** np.arange(-16, -8):
            v, w = u * (1 + 1e-9) + eta * room, np.maximum(u * (1 - 1e-9) - eta * room, 0.0)
            up, down = first + R @ v, first + R @ w
            if (v >= up * (1 + size * EPS)).all() and \
                    ((w <= down * (1 - size * EPS)) | (w == 0)).all():
                pi = np.empty(self.n)
                pi[zero], pi[rest] = 1.0, v
                return pi / (1 + w.sum()) * (1 + (self.n + 9) * EPS)
        raise ValueError("no proof for the stationary distribution")

    def _start(self, phase: int) -> np.ndarray:
        """The distribution over the states after a step that leaves the clock at `phase`."""
        return self.pi * (self.clock == phase % self.phases) * self.phases

    def windows(self, horizon: int, phase: int = 0) -> np.ndarray:
        """[n - 1, j, k]: the probability that in n steps the program sends k packets, j of them
        in the first step, which leaves the clock at `phase`."""
        phase %= self.phases
        if len(self._windows.get(phase, ())) < horizon:
            J, K = self.most + 1, horizon * self.most + 1
            into, out = self.P.T.tocsr(), np.zeros((horizon, J, K))
            rows = [np.flatnonzero(self.sent == j) for j in range(J)]
            V, pi = np.zeros((self.n, J, K)), self._start(phase)
            for j, r in enumerate(rows):
                V[r, j, j] = pi[r]
            for n in range(horizon):
                top = (n + 1) * self.most + 1                   # no more packets than this so far
                out[n, :, :top] = V[:, :, :top].sum(axis=0)
                if n + 1 < horizon:
                    U = (into @ V[:, :, :top].reshape(self.n, -1)).reshape(self.n, J, top)
                    for j, r in enumerate(rows):
                        V[r, :, :j] = 0.0
                        V[r, :, j:j + top] = U[r]
            self._windows[phase] = out * (1 + 40 * horizon * self.slip)
        return self._windows[phase][:horizon]

    def ends(self, middle: int, newest: int, phase: int = 0) -> np.ndarray:
        """[d_1, ..., d_newest, d, k]: the probability that the program sends d packets in a step that
        leaves the clock at `phase`, then k in `middle` steps, and then d_newest, ..., d_1 in single
        steps. So d_1 belongs to the last step."""
        J, key = self.most + 1, (newest, phase % self.phases)
        rows = [self.sent == j for j in range(J)]
        if key not in self._ends:
            after, pi = np.ones((self.n, 1)), self._start(phase)    # [state, d_1 ... d_newest]
            for _ in range(newest):
                after = np.stack([self.P @ (after * r[:, None]) for r in rows], axis=2)
                after = after.reshape(self.n, -1)
            self._ends[key] = after, [], np.stack([pi * r for r in rows], axis=1)[:, :, None]
        after, laws, V = self._ends[key]                            # V: [state, d, k] after the middle
        while len(laws) <= middle:
            law = (after.T @ V.reshape(self.n, -1)).reshape((J,) * (newest + 1) + (-1,))
            laws.append(law * (1 + 40 * (len(laws) + newest + 1) * self.slip))
            U = (self.P.T.tocsr() @ V.reshape(self.n, -1)).reshape(V.shape)
            V = np.zeros((self.n, J, V.shape[2] + self.most))
            for j, r in enumerate(rows):
                V[r, :, j:j + U.shape[2]] = U[r]
            self._ends[key] = after, laws, V
        return laws[middle]

    def growth(self, theta: float) -> tuple[float, np.ndarray]:
        """(log m, G) with G >= 1 and P_theta G <= m G, where P_theta weighs each move by
        exp(theta * packets sent)."""
        if theta not in self._growth:
            A, G = self.P @ sp.diags(np.exp(theta * self.sent)), np.ones(self.n)
            for _ in range(20_000):
                new = A @ G
                if not G.min() > 0 or not np.isfinite(new).all():
                    raise OverflowError("theta is too large for this program")
                r = new / G
                if r.max() / r.min() < 1 + 1e-7:
                    break
                G = (G + new / r.max()) / 2                 # with a period, a full step goes round
                G /= G.max()
            G = G / G.min()
            m = float((A @ G / G).max()) * (1 + 2 * self.slip + 4 * EPS * (theta * self.most + 2))
            if not (np.isfinite(m) and np.isfinite(G).all()):
                raise OverflowError("no bound on the growth")
            self._growth[theta] = log(m) * (1 + 4 * EPS) + 4 * EPS, G
        return self._growth[theta]

    def beyond(self, horizon: int, theta: float, phase: int = 0) -> tuple[float, float]:
        """(log x, log m) with E exp(theta * packets sent in n steps) <= x m^(n - horizon) for all
        n >= horizon, if the first step leaves the clock at `phase`."""
        key = horizon, theta, phase % self.phases
        if key not in self._beyond:
            m, G = self.growth(theta)
            y, size, peak = self._start(phase) * np.exp(theta * self.sent), 0.0, 0.0
            into = (self.P @ sp.diags(np.exp(theta * self.sent))).T.tocsr()
            for step in range(horizon):
                y = into @ y if step else y                 # scaled at once: the next step can overflow
                size, y = size + log(y.sum()), y / y.sum()
                peak = max(peak, abs(size))
            x = size + log(float(y @ G)) + 4 * horizon * (self.slip +
                                                          EPS * (peak + theta * self.most + 2))
            if not np.isfinite(x):
                raise OverflowError("no bound on the long windows")
            self._beyond[key] = x, m
        return self._beyond[key]


class Link:
    """A link that sends `rate` packets per step, fed by `modules`, a list of (module, count) or,
    for programs with a clock, (module, count, how far its clock is ahead).

    `high[b]` and `low[b]` are proved bounds on P(q >= b) for b up to `most`. Without a given
    horizon, it is long enough for the windows beyond it to add at most `longer`."""

    def __init__(self, modules, rate: int, most: int = 200, horizon: int | None = None,
                 longer: float = 1e-8):
        if any(a.phases > 1 and not ahead for a, _, *ahead in modules):
            raise ValueError("say how far the clock of each program is ahead")
        self.modules = modules = [(a, n, *(ahead or [0])) for a, n, *ahead in modules]
        self.rate, self.horizon = rate, horizon or 125
        self.phases = self._phases()
        self.mean = sum(n * float(a.pi @ a.sent) for a, n, _ in modules)
        if self.mean >= rate:
            raise ValueError("the link is overloaded")
        b = np.arange(most + 1)
        while horizon is None and self.horizon < 4000 and \
                self._beyond(b[:1], self.horizon)[0] > longer:
            self.horizon *= 2
        horizon, theta = self.horizon, self._theta()
        self.high, self.low = np.zeros(most + 1), np.zeros(most + 1)
        self._later = np.zeros((horizon + 1, most + 1))      # what the windows longer than n add
        self.top = top = sum(n * a.most for a, n, _ in modules)
        for n in range(1, horizon + 1):
            size = 2 ** int(np.ceil(np.log2(top * n + 2)))
            sums = 2 * size * (1 + 3 * theta) * EPS          # for the sums over the law, and its tilt
            start, low = np.minimum(b + rate * n, size), np.zeros(most + 1)
            for phase in self.phases:
                total, law, room = self._law(n, theta, size, phase)
                above = np.append(total[::-1].cumsum()[::-1], 0.0)
                # The laws of the contracts are upper bounds, with a total above 1.
                extra = np.prod([a.windows(horizon, phase + z)[n - 1].sum() ** m
                                 for a, m, z in modules]) - 1
                slack = np.exp(np.minimum(room - theta * (b + rate * n), 700)) / (1 - exp(-theta))
                low += np.maximum(above[start] * (1 - sums) - slack - max(extra, 0), 0)
                for D, row in enumerate(law, rate + 1):             # b <= S_n < b + D - rate
                    c = np.append(row[::-1].cumsum()[::-1], 0.0)
                    self.high += (c[start] - c[np.minimum(start + D - rate, size)] +
                                  sums * c[start] + slack) / len(self.phases)
            self.low = np.maximum(self.low, low / len(self.phases))
            self._later[n] = self.high
        added = 2 * (horizon * len(self.phases) * max(top - rate, 0) + 2) * EPS         # to `high` so far
        self.high = self.high * (1 + added) + self._beyond(b, horizon)
        self._later = self.high - self._later + added * self.high
        self.high[0] = self.low[0] = 1.0
        if not (np.isfinite(self.high).all() and np.isfinite(self.low).all()):
            raise OverflowError("no bound within the range of the numbers")
        self.high = np.minimum(self.high, 1.0)

    def _phases(self) -> range:
        """The phases of the network's clock, up to a shift that maps the network to itself."""
        d = int(np.lcm.reduce([a.phases for a, _, _ in self.modules]))
        def seen(shift):
            all_ = {}
            for a, n, z in self.modules:
                key = id(a), (z + shift) % a.phases
                all_[key] = all_.get(key, 0) + n
            return all_
        return range(next(s for s in range(1, d + 1) if d % s == 0 and seen(s) == seen(0)))

    def _theta(self) -> float:
        """A tilt that makes the interesting totals likely, for the accuracy of the transform."""
        t = 1.0
        while t > 1e-3:
            try:
                if self._spare(t) >= 0:
                    break
            except OverflowError:                           # long bursts of many packets
                pass
            t /= 1.2
        return t

    def _spare(self, theta: float) -> float:
        """At most theta * rate - log m for the whole network."""
        out, into = theta * self.rate, sum(n * a.growth(theta)[0] for a, n, _ in self.modules)
        return out - into - 8 * EPS * (out + into)

    def _law(self, n: int, theta: float, size: int,
             phase: int) -> tuple[np.ndarray, np.ndarray, float]:
        """The probability of k packets in n steps, for k >= n * rate, and [D - rate - 1, k] the
        probability of that with D > rate packets in the first step. The transform works on
        the law times exp(theta k), scaled to total 1. Also the log of a bound on the error at
        k, before the factor exp(-theta k)."""
        Z, scale = np.ones((1, size // 2 + 1), complex), 0.0
        for a, count, ahead in self.modules:
            f = a.windows(self.horizon, phase + ahead)[n - 1][:, :n * a.most + 1]
            y, some = theta * np.arange(f.shape[1]), f.sum(axis=0)
            with np.errstate(divide="ignore"):
                at = int((np.log(some) + y).argmax())
            half = np.exp(np.where(some > 0, y - y[at], 0.0) / 2)      # the square can overflow
            f = f * half * half
            weight = f.sum()
            h = np.fft.rfft(f / weight, size, axis=1)
            scale += count * (log(weight) + y[at])
            if len(h) == 2:                            # a power of h[0] + h[1] x
                up = [np.ones_like(h)]
                for _ in range(count):
                    up.append(up[-1] * h)
                h, count = np.stack([comb(count, j) * up[count - j][0] * up[j][1]
                                     for j in range(count + 1)]), 1
            for _ in range(count):
                new = np.zeros((len(Z) + len(h) - 1, Z.shape[1]), complex)
                for j in range(len(h)):
                    new[j:j + len(Z)] += Z * h[j]
                Z = new
        want = np.concatenate([Z.sum(axis=0)[None], Z[self.rate + 1:]])
        law = np.maximum(np.fft.irfft(want, size, axis=1), 0.0)
        back = np.exp(np.minimum(scale - theta * np.arange(size), 700))
        back[:n * self.rate] = 0.0
        law *= back
        return law[0], law[1:], scale + log(max(size, 64) * len(Z) * EPS)

    def standard(self, b) -> np.ndarray:
        """For comparison: the bound of stochastic network calculus for such programs, which uses
        exponential moments and adds them up over all windows."""
        return np.minimum(self._beyond(np.asarray(b), 1, first=True), 1.0)

    def _beyond(self, b: np.ndarray, horizon: int, first: bool = False) -> np.ndarray:
        """The windows longer than the horizon: sum_n E exp(theta (S_n - b)), the best theta.
        With `first`, the window of the horizon counts too."""
        best, top = np.ones(len(b)), self._theta()
        for theta in top * np.linspace(0.1, 1.0, 19):
            spare = self._spare(theta)
            if spare > 1e-9:
                x = np.max([sum(n * a.beyond(horizon, float(theta), phase + z)[0]
                                for a, n, z in self.modules) for phase in self.phases])
                out = theta * (self.rate * horizon + b)
                x = x - out + 8 * EPS * (abs(x) + out)
                best = np.minimum(best, np.exp(np.minimum(x, 700)) * (1 if first else exp(-spare))
                                  / -expm1(-spare) * (1 + 1e-9))
        return best

    def buffer(self, chance: float) -> int | None:
        """The smallest b with a proof of P(q >= b) <= chance."""
        ok = self.high <= chance
        return int(ok.argmax()) if ok.any() else None

    def lost(self, room: int, newest: int = 0, cells: int = 2**21, longest: int = 250) -> float:
        """An upper bound on the packets lost per step at a link that can keep `room` packets
        after it has sent.

        Suppose the link loses at least j packets in a step. Go back in time from there to the last
        step after which it was empty, n steps ago. In the long run there is one, because less than
        `rate` packets arrive per step on average. The link held at most `room` packets in between and was
        never empty, so S_m >= j for all m <= n, and S_n >= room + j. Hence some n has

            S_n >= room + j > S_m >= j   for all 0 < m < n,

        and the packets lost per step are at most the sum of these chances over n and j. The bound
        keeps the conditions for m = n - 1 and for the `newest` steps, m = 1, ..., newest, as long as
        the transform has at most `cells` entries. For windows of more than `longest` steps, and for
        all with `newest` = 0, it only uses S_(n-1) < room + j. That is the sum of P(q >= room + j) for
        a link with unlimited space. For `newest` > 0 and a link without room, only n = 1 is left, and
        the result is as exact as the stationary distributions."""
        most = self.top - self.rate
        if room + most >= len(self.high):
            raise ValueError("the bounds do not reach that far")
        quick = float(self.high[room + 1:room + most + 1].sum()) * (1 + 1e-12)
        if not newest or longest < 1:
            return quick
        rest = self._later[:, room + 1:room + most + 1].sum(axis=1) * (1 + 1e-12)
        theta, total, paths = self._theta(), 0.0, {}
        for n in range(1, min(longest, self.horizon) + 1):
            for near in range(min(newest, n - 1), -1, -1):
                size = 2 ** int(np.ceil(np.log2(self.top * (n - 1 - near) + 2)))
                if (self.top + 1) ** (near + 1) * size <= 2 * cells:
                    break
            if (n == 1, near) not in paths:
                paths[n == 1, near] = self._paths(room, near, n == 1)
            total += self._window(n, near, size, theta, paths[n == 1, near])
            if not room:
                return total
            if rest[n] < 1e-3 * total:
                break
        return min(float(total + rest[n]) * (1 + 1e-9), quick)

    def room(self, limit: float, newest: int = 2) -> tuple[int, float] | None:
        """The smallest room for which `lost` proves at most `limit` packets lost per step, and that
        bound. The quick bound finds a first room, and the sharper one goes down from there."""
        reach = len(self.high) - self.top + self.rate - 1
        room = next((k for k in range(reach) if self.lost(k) <= limit), None)
        if room is None:
            return None
        best = room, self.lost(room, newest)
        while room and (less := self.lost(room - 1, newest)) <= limit:
            room, best = room - 1, (room - 1, less)
        return best

    def _paths(self, room: int, near: int, only: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The combinations of arrivals in the newest `near` steps and in the oldest one that meet the
        conditions of `lost`, for every j: their place in the transform, the packets that have to
        arrive in the middle for S_(n-1), without the rate, and S_n. `only` is for windows of one step."""
        grid = np.indices((self.top + 1,) * (near + 1)).reshape(near + 1, -1)
        S, jump = np.cumsum(grid[:near] - self.rate, axis=0), grid[near] - self.rate
        out = []
        for j in range(1, self.top - self.rate + 1):
            if only:                                                    # S_0 = 0
                at = np.flatnonzero(jump >= room + j)
                out.append((at, 0 * at, jump[at]))
                continue
            inside = ((S >= j) & (S < room + j)).all(axis=0)
            for before in range(max(j, room + j - jump.max()), room + j):              # S_(n-1)
                at = np.flatnonzero(inside & (before + jump >= room + j))
                out.append((at, before - (S[-1][at] if near else 0 * at), before + jump[at]))
        return tuple(np.concatenate([x[i] for x in out]) if out else np.zeros(0, int) for i in range(3))

    def _window(self, n: int, near: int, size: int, theta: float, paths) -> float:
        """The chance of the paths of `lost` that last n steps, at most, summed over j.

        The transform works on the law times exp(theta * packets), scaled to total 1. Its error in
        the mean square is at most 8 log2(entries) EPS for each program and for the way back, and as
        many EPS again as four times the lengths that are not powers of two."""
        at, middle, end = paths
        shape, steps = (self.top + 1,) * (near + 1) + (size,), n - 1 - near
        middle = middle + self.rate * steps
        fits = (middle >= 0) & (middle <= self.top * steps)
        at, middle, end = at[fits], middle[fits], end[fits]
        if not len(at):
            return 0.0
        total, programs = 0.0, sum(count for _, count, _ in self.modules)
        error = EPS * (programs + 1) * (8 * np.log2(np.prod(shape, dtype=float)) + 4 * sum(shape[:-1]) + 8)
        for phase in self.phases:
            F, scale = 1.0, 0.0
            for a, count, ahead in self.modules:
                f = a.ends(steps, near, phase + ahead)
                with np.errstate(divide="ignore"):
                    y = np.log(f) + theta * np.indices(f.shape).sum(axis=0)
                shift = y.max()
                f = np.exp(y - shift)
                weight = f.sum()
                F = F * scipy.fft.rfftn(f / weight, shape) ** count
                scale += count * (shift + log(weight))
            law = np.maximum(scipy.fft.irfftn(F, shape).reshape(-1, size)[at, middle], 0) + error
            total += float(law @ np.exp(np.minimum(scale - theta * (self.rate * n + end), 700)))
        return total / len(self.phases) * (1 + 1e-9)

    def needed(self, chance: float) -> int:
        """Proved: P(q >= b) > chance for every smaller b > 0."""
        ok = self.low <= chance
        return int(ok.argmax()) if ok.any() else len(ok)


def least_lost(sends, rate: int, room: int) -> float:
    """A lower bound on the packets lost per step, in the long run, at a link of `rate` packets per step
    that can keep `room` packets after it has sent, for all independent programs whose chains have no
    period. `sends` is as in `least`.

    If m programs send in the same step, the link holds at least m packets before it serves, and it
    loses at least m - rate - room of them."""
    law = np.ones(1)
    for p in sends:
        law = np.convolve(law, [1 - p, p])
    over = np.maximum(np.arange(len(law)) - rate - room, 0)
    return float(law @ over) * (1 - 1e-9)             # more than covers the rounding


def least(sends, rate: int, chance: float) -> int:
    """No independent programs whose chains have no period need less buffer than this, in the long run,
    at a link of `rate` packets per step. Programs that count steps have a period. They can take
    turns if they start in different slots, and need less.

    `sends[i]` is a lower bound on the packets per step that program i sends on average. Each one
    sends at most one per step. If its chain has no period, it sends in a given step with probability
    at least sends[i] in the long run, independently of the others. If m programs send in the same
    step, at least m - rate packets wait at its end, whatever the programs are."""
    law = np.ones(1)
    for p in sends:
        law = np.convolve(law, [1 - p, p])
    tail = law[::-1].cumsum()[::-1] * (1 - 1e-9)      # more than covers the rounding
    b = 1
    while rate + b < len(tail) and tail[rate + b] > chance:
        b += 1
    return b
