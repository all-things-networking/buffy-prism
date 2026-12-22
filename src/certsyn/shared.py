"""Admission to a shared buffer, for every combination of queue lengths that fits.

A switch with a few ports shares a buffer of M packets. In each step every port sends one packet,
then packets arrive, port by port, and the program admits or drops each of them. grid.py handles
programs that decide once per step. Here a step holds up to six decisions, one per packet, and
each one sees the packets admitted before it.

`Shared` is a model written by hand for the program in models/dt3.buffy (three ports, two of them
with on-off traffic). It is not read from the Buffy file; the tests compare it with the chain that
Buffy builds. A state is (on0, on1, x) at the start of a step: the phases that the two sources
have during this step, and the queue lengths x. The phases change at the end of a step. A decision
for port i sees the lengths at that moment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

EPS = np.finfo(float).eps
PORTS = 3


@dataclass
class Traffic:
    """on[i] = (P(on | on), P(on | off)) for the ports with phases, and the law of the number of
    packets per step, given the phases: arrive[i][phase] = {packets: probability}."""
    on: tuple = ((0.9, 0.02), (0.8, 0.1))
    arrive: tuple = (({0: 0.9, 1: 0.1}, {2: 1.0}), ({0: 0.8, 1: 0.2}, {1: 0.5, 2: 0.5}),
                     ({0: 0.6, 2: 0.4},))

    def scaled(self, d: float) -> Traffic:
        """More traffic by a fraction d (less if d < 0): bursts start more often and stop less
        often, and all but the smallest number of packets are more likely."""
        on = tuple((1 - (1 - stay) * (1 - d), start * (1 + d)) for stay, start in self.on)
        laws = []
        for port in self.arrive:
            new = []
            for law in port:
                more = {a: p * (1 + d) for a, p in law.items() if a > min(law)}
                new.append({min(law): 1 - sum(more.values()), **more})
                if new[-1][min(law)] < 0:
                    raise ValueError("the probabilities exceed 1")
            laws.append(tuple(new))
        return Traffic(on, tuple(laws))

    def mean(self, i: int, phase: int) -> float:
        """The packets for port i per step, in a step with these phases."""
        return sum(a * p for a, p in self.law(i, phase).items())

    def law(self, i: int, phase: int) -> dict[int, float]:
        laws = self.arrive[i]
        return laws[0] if len(laws) == 1 else laws[(phase >> 1) & 1 if i == 0 else phase & 1]

    def rates(self) -> list[float]:
        out = []
        for i, laws in enumerate(self.arrive):
            mean = [sum(a * p for a, p in law.items()) for law in laws]
            if len(laws) == 1:
                out.append(mean[0])
            else:
                stay, start = self.on[i]
                on = start / (start + 1 - stay)
                out.append(on * mean[1] + (1 - on) * mean[0])
        return out


class Shared:
    def __init__(self, M: int, traffic: Traffic | None = None):
        self.M, self.traffic = M, traffic or Traffic()
        self.rates = np.array(self.traffic.rates())
        cube = np.indices((M + 1,) * PORTS).reshape(PORTS, -1)
        self.x = cube[:, cube.sum(axis=0) <= M]        # the lengths, one column per combination
        self.total = self.x.sum(axis=0)
        self.n = self.x.shape[1]
        self.room = self.total < M                     # a packet can be admitted
        self.index = np.full((M + 1,) * PORTS, -1)
        self.index[tuple(self.x)] = np.arange(self.n)
        self.sent = self.index[tuple(np.maximum(self.x - 1, 0))]
        self.up = []                                   # with one more packet at port i
        for i in range(PORTS):
            y = self.x + (np.arange(PORTS) == i)[:, None] * self.room
            self.up.append(self.index[tuple(y)])
        p, q = self.traffic.on
        self.phase = np.zeros((4, 4))                  # (on0, on1) -> (on0', on1')
        for a, b, c, d in np.ndindex(2, 2, 2, 2):
            pa, pb = p[0] if a else p[1], q[0] if b else q[1]
            self.phase[2 * a + b, 2 * c + d] = (pa if c else 1 - pa) * (pb if d else 1 - pb)

    def step(self, V: np.ndarray, cost, pick=None, watch=None) -> np.ndarray:
        """One step backwards: the expected cost of this step's losses plus V at its end, for V
        of shape (4, n) and a cost per packet lost at each port. Port i admits where `pick[i]`
        holds and there is room. With `pick` None every choice is the best one: it may use the
        phases, all lengths, and the packets that have come so far, but not those still to come.
        `watch` is called for every decision with (phase, port, packets of this port already
        handled in this step, how much worse admitting is than dropping)."""
        after = self.phase @ V
        out = np.empty_like(V)
        for f in range(4):
            Z = after[f]
            for i in range(PORTS - 1, -1, -1):
                law, U = self.traffic.law(i, f), Z     # U: the value once j are handled
                for j in range(max(law) - 1, -1, -1):
                    drop, add = U + cost[i], U[self.up[i]]
                    if watch:
                        watch(f, i, j, np.where(self.room, add - drop, 0.0))
                    more = sum(p for k, p in law.items() if k > j)
                    more /= more + law.get(j, 0.0)     # one more packet comes, given j so far
                    yes = self.room & (add < drop if pick is None else pick[i])
                    U = more * np.where(yes, add, drop) + (1 - more) * Z
                Z = U
            out[f] = Z
        return out[:, self.sent]

    def _walk(self, pick, visit):
        """Follow every combination through the arrivals of a step. `visit(f, i, j, prob, at,
        lost)` is called for every packet, where j packets of its port came before it in this
        step, and with i = PORTS at the end of the step. `at` holds the lengths then, as indices,
        for every combination at the start of the step."""
        def port(f, i, at, prob, lost):
            if i == PORTS:
                visit(f, i, 0, prob, at, lost)
                return
            for k, p in self.traffic.law(i, f).items():
                now, gone = at, lost
                for j in range(k):
                    visit(f, i, j, prob * p, now, None)
                    ok = yes[i][now]
                    gone = gone.copy()
                    gone[i] += ~ok
                    now = np.where(ok, self.up[i][now], now)
                port(f, i + 1, now, prob * p, gone)
        yes = [self.room & y for y in pick]
        for f in range(4):
            port(f, 0, self.sent, 1.0, np.zeros((PORTS, self.n)))

    def chain(self, pick):
        """(P, L): the step under the rule up to the change of phases, as a matrix on (phase,
        lengths), and the expected packets lost at each port."""
        n, rows, cols, data, L = self.n, [], [], [], np.zeros((PORTS, 4, self.n))

        def visit(f, i, j, prob, at, lost):
            if i == PORTS:
                rows.append(f * n + np.arange(n))
                cols.append(f * n + at)
                data.append(np.full(n, prob))
                L[:, f] += prob * lost
        self._walk(pick, visit)
        P = sp.csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(4 * n, 4 * n))
        return P, L

    def solve(self, cost, pick=None, V=None, tol: float = 1e-6, most: int = 100_000):
        """(lower, upper, V): proved bounds on the long-run cost per step of one rule, or of the
        best choices when `pick` is None. In the second case the lower bound holds for every
        rule that decides packet by packet, whatever else it reads or remembers."""
        cost = np.asarray(cost, dtype=float)
        if pick is None:
            step = lambda V: self.step(V, cost)                                   # noqa: E731
        else:
            P, L = self.chain(pick)
            c = np.tensordot(cost, L, axes=1)
            step = lambda V: c + (P @ (self.phase @ V).ravel()).reshape(V.shape)  # noqa: E731
        return self._iterate(step, V, tol, most, 1e-300, float(np.abs(cost).max()))

    def _iterate(self, step, V, tol, most, scale, unit):
        """Repeat the step until its smallest and largest change of V are close: they bound the
        long-run average, for every V. `unit` is the cost of a packet, for the rounding error."""
        V = np.zeros((4, self.n)) if V is None else V
        for t in range(1, most + 1):
            new = step(V)
            if t % 4 == 0 or t == most:
                d = new - V
                lo, hi = float(d.min()), float(d.max())
                if hi - lo <= tol * max(abs(hi), scale):
                    break
            V = new
            if t % 64 == 0:
                V = V - V[0, 0]
        err = 60 * EPS * (2 * np.abs(V).max() + unit)
        return lo - err, hi + err, V

    def _worst(self, pick, cost, around: float, share):
        """V -> the largest expected value in a step plus V after it, for one rule and traffic
        anywhere between `scaled(-around)` and `scaled(around)`, chosen anew in every state. A
        packet that arrives at port i counts for minus share[i]."""
        ends = [self.traffic.scaled(-around), self.traffic.scaled(around)]
        yes = [self.room & y for y in pick]

        def turn(i, on, less, more):
            """The value before source i draws its phase, from the values for off and on."""
            chance = [t.on[i][0 if on else 1] for t in ends]
            return np.maximum(*(p * more + (1 - p) * less for p in chance))

        def step(V):
            out = np.empty_like(V)
            for f in range(4):
                Z = turn(0, f >> 1, *(turn(1, f & 1, V[2 * a], V[2 * a + 1]) for a in (0, 1)))
                for i in range(PORTS - 1, -1, -1):
                    most = max(self.traffic.law(i, f))
                    U = self._after(Z, yes[i], self.up[i], cost[i], most)
                    Z = np.maximum(*(sum(p * U[k] for k, p in t.law(i, f).items())
                                     - share[i] * t.mean(i, f) for t in ends))
                out[f] = Z
            return out[:, self.sent]
        return step

    @staticmethod
    def _after(Z, yes, up, cost, most):
        """The values before k = 0, 1, .. packets of one port, given the value after them."""
        U = [Z]
        for _ in range(most):
            U.append(np.where(yes, U[-1][up], U[-1] + cost))
        return U

    def fraction(self, i: int, pick, around: float = 0.0, tol: float = 1e-5) -> float:
        """A proved upper bound on the fraction of port i's packets lost under the rule, for all
        traffic in the range (see grid.Grid.fraction)."""
        cost, share = np.eye(PORTS)[i], np.zeros(PORTS)
        share[i] = self.solve(cost, pick, tol=tol)[1] / self.rates[i]
        low = min(self.traffic.scaled(-around).mean(i, f) for f in range(4))
        high = max(self.traffic.scaled(around).mean(i, f) for f in range(4))
        V = None
        for _ in range(30):
            step, scale = self._worst(pick, cost, around, share), share[i] * low
            _, g, V = self._iterate(step, V, tol, 100_000, scale, 1.0)
            share[i] += g / (low if g > 0 else high)
            if abs(g) <= 3 * tol * scale:
                break
        return float(share[i])

    def frequencies(self, pick, tol: float = 1e-8, most: int = 100_000):
        """(D, lost, N): how often each (phase, lengths) starts a step, the packets lost per step
        at each port, and how often each decision comes up, as {(phase, port, packets of this
        port already handled in this step): frequencies over the lengths}."""
        P, L = self.chain(pick)
        T, D = P.T.tocsr(), np.zeros((4, self.n))
        D[0, self.index[0, 0, 0]] = 1.0
        for t in range(1, most + 1):
            new = self.phase.T @ (T @ D.ravel()).reshape(D.shape)
            if t % 8 == 0 and np.abs(new - D).sum() < tol:
                break
            D = new
        N: dict = {}

        def visit(f, i, j, prob, at, lost):
            if i < PORTS:
                d = prob * np.bincount(at, D[f], self.n)
                N[f, i, j] = N[f, i, j] + d if (f, i, j) in N else d
        self._walk(pick, visit)
        return D, (L * D).sum(axis=(1, 2)), N
