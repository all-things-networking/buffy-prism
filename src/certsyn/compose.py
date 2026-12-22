"""Proofs for a network from one contract per program.

N programs run on their own switches. In every step program i sends d_i packets, which it records
in a register, to a shared link that sends `rate` packets per step. The link's queue follows

    q' = max(q + d_1 + ... + d_N - rate, 0).

The chain of the whole network is the product of the programs' chains and q, far too large to list.
`Link` bounds P(q >= b) from facts about the programs one at a time.

Let S_n be the packets that arrived in the last n steps, minus n * rate. In the long run, q >= b
with b > 0 means that some S_n is at least b, so some n has S_n >= b > S_(n-1). Hence

    max_n P(S_n >= b)  <=  P(q >= b)  <=  sum_n P(S_n >= b > S_(n-1)).

The programs are independent, so the law of S_n is a convolution of one law per program. The
second event also depends on the packets sent in the oldest step of the window, because
S_n - S_(n-1) is that step's arrivals minus the rate. The contract of a program is therefore

  `Module.windows`   the joint law of the packets sent in n steps and in the first of them, for
                     every n up to a horizon
  `Module.beyond`    for the longer windows, numbers x and m for some theta, with
                     E exp(theta * packets sent in n steps) <= x m^(n - horizon)

The contract does not mention the program's states, the other programs or the link.
"""

from __future__ import annotations

from math import comb, exp, log

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

EPS = np.finfo(float).eps


def merge(P: sp.csr_matrix, label: np.ndarray) -> np.ndarray:
    """The coarsest partition that refines `label` and gives equal states equal probabilities of
    moving into every class. States of one class cannot be told apart by their future labels."""
    rng, part = np.random.default_rng(0), np.unique(label, return_inverse=True)[1]
    while True:
        # Equal sums over random weights per class: equal rows, except with probability zero.
        mark = np.round(P @ rng.random((part.max() + 1, 2))[part], 9)
        new = np.unique(np.column_stack([part, mark]), axis=0, return_inverse=True)[1].ravel()
        if new.max() == part.max():
            break
        part = new
    into = P @ sp.csr_matrix((np.ones(len(part)), (np.arange(len(part)), part)))
    one = np.unique(part, return_index=True)[1]
    if abs(into - into[one][part]).max() > 1e-13:
        raise ValueError("the merged states differ")
    return part


class Module:
    """The chain of one program, and the packets it sent in the step that led to each state.
    States that no future output can tell apart are merged first."""

    def __init__(self, P, sent):
        P, sent = sp.csr_matrix(P), np.asarray(sent, dtype=int)
        self.part = merge(P, sent)
        one = np.unique(self.part, return_index=True)[1]
        self.P = (P @ sp.csr_matrix((np.ones(len(sent)), (np.arange(len(sent)), self.part))))[one]
        self.P.sort_indices()
        self.sent = sent[one]
        self.n, self.most = len(self.sent), int(self.sent.max())
        self.pi = self._stationary()
        self._windows, self._growth, self._beyond = None, {}, {}

    def _stationary(self) -> np.ndarray:
        """An upper bound on every entry of the stationary distribution, at most 1e-9 too large in
        relative terms, except for entries near the rounding error.

        With 0 a frequent state, pi(s) / pi(0) is the smallest v >= 0 with
        v(s) = P(0, s) + sum_{r != 0} v(r) P(r, s). Every v that is at least the right-hand side
        is above it, and every bounded w that is at most the right-hand side is below it."""
        x = np.full(self.n, 1 / self.n)
        T = self.P.T.tocsr()
        for _ in range(500):
            x = (x + T @ x) / 2
        zero = int(x.argmax())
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

    def windows(self, horizon: int) -> np.ndarray:
        """[n - 1, j, k]: the probability that in n steps the program sends k packets, j of them
        in the first step."""
        if self._windows is None or len(self._windows) < horizon:
            J, K = self.most + 1, horizon * self.most + 1
            into, out = self.P.T.tocsr(), np.zeros((horizon, J, K))
            rows = [np.flatnonzero(self.sent == j) for j in range(J)]
            V = np.zeros((self.n, J, K))
            for j, r in enumerate(rows):
                V[r, j, j] = self.pi[r]
            for n in range(horizon):
                top = (n + 1) * self.most + 1                   # no more packets than this so far
                out[n, :, :top] = V[:, :, :top].sum(axis=0)
                if n + 1 < horizon:
                    U = (into @ V[:, :, :top].reshape(self.n, -1)).reshape(self.n, J, top)
                    for j, r in enumerate(rows):
                        V[r, :, :j] = 0.0
                        V[r, :, j:j + top] = U[r]
            self._windows = out * (1 + 40 * horizon * (self.n + 9) * EPS)
        return self._windows[:horizon]

    def growth(self, theta: float) -> tuple[float, np.ndarray]:
        """(log m, G) with G >= 1 and P_theta G <= m G, where P_theta weighs each move by
        exp(theta * packets sent)."""
        if theta not in self._growth:
            A, G = self.P @ sp.diags(np.exp(theta * self.sent)), np.ones(self.n)
            for _ in range(20_000):
                new = A @ G
                r = new / G
                if r.max() / r.min() < 1 + 1e-7:
                    break
                G = new / new.max()
            G = G / G.min()
            m = float((A @ G / G).max()) * (1 + (self.n + 9) * EPS)
            self._growth[theta] = log(m), G
        return self._growth[theta]

    def beyond(self, horizon: int, theta: float) -> tuple[float, float]:
        """(log x, log m) with E exp(theta * packets sent in n steps) <= x m^(n - horizon) for all
        n >= horizon."""
        key = horizon, theta
        if key not in self._beyond:
            m, G = self.growth(theta)
            y, size = self.pi * np.exp(theta * self.sent), 0.0
            into = (self.P @ sp.diags(np.exp(theta * self.sent))).T.tocsr()
            for _ in range(horizon - 1):
                y = into @ y
                size, y = size + log(y.sum()), y / y.sum()
            x = size + log(float(y @ G)) + 4 * horizon * (self.n + 9) * EPS
            self._beyond[key] = x, m
        return self._beyond[key]


class Link:
    """A link that sends `rate` packets per step, fed by `modules`, a list of (module, count).

    `high[b]` and `low[b]` are proved bounds on P(q >= b) for b up to `most`. Without a given
    horizon, it is long enough for the windows beyond it to add at most `longer`."""

    def __init__(self, modules, rate: int, most: int = 200, horizon: int | None = None,
                 longer: float = 1e-8):
        self.modules, self.rate, self.horizon = modules, rate, horizon or 125
        self.mean = sum(n * float(a.pi @ a.sent) for a, n in modules)
        if self.mean >= rate:
            raise ValueError("the link is overloaded")
        b = np.arange(most + 1)
        while horizon is None and self.horizon < 4000 and \
                self._beyond(b[:1], self.horizon)[0] > longer:
            self.horizon *= 2
        horizon, theta = self.horizon, self._theta()
        self.high, self.low = np.zeros(most + 1), np.zeros(most + 1)
        top = sum(n * a.most for a, n in modules)
        extra = sum(n * max(a.pi.sum() - 1, 0) for a, n in modules)      # the bounds on pi
        for n in range(1, horizon + 1):
            size = 2 ** int(np.ceil(np.log2(top * n + 2)))
            total, law, room = self._law(n, theta, size)
            above = np.append(total[::-1].cumsum()[::-1], 0.0)
            start = np.minimum(b + rate * n, size)
            slack = np.exp(np.minimum(room - theta * (b + rate * n), 700)) / (1 - exp(-theta))
            self.low = np.maximum(self.low, above[start] * (1 - size * EPS) - slack - extra)
            for D, row in enumerate(law, rate + 1):             # b <= S_n < b + D - rate
                c = np.append(row[::-1].cumsum()[::-1], 0.0)
                self.high += c[start] - c[np.minimum(start + D - rate, size)] + \
                    2 * size * EPS * c[start] + slack
        self.high += self._beyond(b, horizon)
        self.high[0] = self.low[0] = 1.0
        self.high = np.minimum(self.high, 1.0)

    def _theta(self) -> float:
        """A tilt that makes the interesting totals likely, for the accuracy of the transform."""
        t = 1.0
        while self._spare(t) < 0 and t > 1e-3:
            t /= 1.2
        return t

    def _spare(self, theta: float) -> float:
        return theta * self.rate - sum(n * a.growth(theta)[0] for a, n in self.modules)

    def _law(self, n: int, theta: float, size: int) -> tuple[np.ndarray, np.ndarray, float]:
        """The probability of k packets in n steps, for k >= n * rate, and [D - rate - 1, k] the
        probability of that with D > rate packets in the first step. The transform works on
        the law times exp(theta k), scaled to total 1. Also the log of a bound on the error at
        k, before the factor exp(-theta k)."""
        Z, scale = np.ones((1, size // 2 + 1), complex), 0.0
        for a, count in self.modules:
            f = a.windows(self.horizon)[n - 1][:, :n * a.most + 1]
            f = f * np.exp(theta * np.arange(f.shape[1]))
            weight = f.sum()
            h, scale = np.fft.rfft(f / weight, size, axis=1), scale + count * log(weight)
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
        return law[0], law[1:], scale + log(size * len(Z) * EPS)

    def standard(self, b) -> np.ndarray:
        """For comparison: the bound of stochastic network calculus for such programs, which uses
        exponential moments and adds them up over all windows."""
        return np.minimum(self._beyond(np.asarray(b), 1, first=True), 1.0)

    def _beyond(self, b: np.ndarray, horizon: int, first: bool = False) -> np.ndarray:
        """The windows longer than the horizon: sum_n E exp(theta (S_n - b)), the best theta.
        With `first`, the window of the horizon counts too."""
        best, top = np.ones(len(b)), self._theta()
        for theta in top * np.linspace(0.1, 1.0, 19):
            parts = [(a.beyond(horizon, float(theta)), n) for a, n in self.modules]
            m = exp(min(sum(n * m for (_, m), n in parts) - theta * self.rate, 1))
            if m < 1 - 1e-9:
                x = sum(n * x for (x, _), n in parts) - theta * (self.rate * horizon + b)
                best = np.minimum(best, np.exp(np.minimum(x, 0)) * (1 if first else m) / (1 - m)
                                  * (1 + 1e-9))
        return best

    def buffer(self, chance: float) -> int | None:
        """The smallest b with a proof of P(q >= b) <= chance."""
        ok = self.high <= chance
        return int(ok.argmax()) if ok.any() else None

    def needed(self, chance: float) -> int:
        """Proved: P(q >= b) > chance for every smaller b > 0."""
        ok = self.low <= chance
        return int(ok.argmax()) if ok.any() else len(ok)
