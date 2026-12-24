"""Types for what a module sends, and one rule for joining modules.

The contract of a stream of packets is a table T with

    P(the stream brings k or more packets in n steps in a row) <= T[n][k]     for every such window,

and the sources of randomness that the stream depends on. A stream that meets a contract also meets every
larger one, and all rules below give a larger result for larger contracts. So the proof for a network
only needs the contracts, and holds for all modules that meet them.

    part     a stream that carries some of the packets of another one meets its contract
    join     streams without a common source are independent, and their windows add up as independent numbers.
             With a common source, P(X + Y >= k) <= P(X >= i) + P(Y >= k + 1 - i) for every i
    link     a link that sends r packets per step and holds q >= b > 0 has had a window of some n steps with
             b + n r or more packets, so P(q >= b) <= sum_n T[n][b + n r]
    output   in n steps the link sends at most n r packets, and at most what it held before plus what came.
             So k or more leave with a chance of at most sum_m T[n + m][k + m r], for k <= n r

The table has a row for every n up to 100, and then for every fiftieth part more, up to H. A window between two
rows is part of a window of the longer row. Windows of more than H steps are covered by moments,
E exp(theta * packets in n steps) <= x m^(n - H) for n >= H and several theta. A link with limited space holds,
sends and passes on less, so its contract holds too.

The table has to hold for every window. A program with a period sends more in some steps of its period than in
others, and its contract is the largest table of all of them. Programs with a period, also those that
share a clock, need no other rule. All bounds are for the long run, as in compose.py.

compose.py proves sharper bounds for given programs, from the joint law of the packets in a window and in its
first step. Those bounds are not monotone, so they hold for these programs only.

lean/Contracts.lean proves the rules, without the moments and the bounds on losses and waits. The arguments for
those, and for rounding, are in contract-types.md of the proposal."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import breadth_first_order

from certsyn.compose import EPS, Module, period
from certsyn.delay import switch

TINY = 1e-290                       # more than all numbers too small for the computer can add up to
THETAS = tuple(0.02 * 2 ** (j / 2) for j in range(16))             # 0.02 to 3.6


def grid(horizon: int) -> np.ndarray:
    """The lengths of the windows that have a row in the table."""
    n = [1]
    while n[-1] < horizon:
        n.append(min(n[-1] + max(1, n[-1] // 50), horizon))
    return np.array(n)


def _tails(law: np.ndarray, steps: np.ndarray, most: int) -> np.ndarray:
    """The tails of the laws in the rows, for windows of `steps` steps with at most `most` packets each."""
    out = law[:, ::-1].cumsum(axis=1)[:, ::-1] * (1 + 2 * law.shape[1] * EPS) + TINY
    out[np.arange(law.shape[1]) > steps[:, None] * most] = 0.0
    out[:, 0] = 1.0
    return np.minimum(out, 1.0)


@dataclass(frozen=True)
class Contract:
    """`tail[i, k]` for windows of grid(H)[i] steps, with 0 for k > steps * most. `moments[theta]` =
    (log x, log m)."""
    horizon: int
    tail: np.ndarray
    moments: dict
    sources: frozenset

    @property
    def most(self) -> int:
        """The most packets in one step."""
        return int(np.flatnonzero(self.tail[0])[-1])

    def law(self) -> np.ndarray:
        """[i, k]: the largest stream that the contract allows brings k packets in a window."""
        return np.maximum(self.tail - np.pad(self.tail, ((0, 0), (0, 1)))[:, 1:], 0.0) + 4 * EPS * self.tail

    def of(self, *sources: str) -> Contract:
        """The same table for another stream, which depends on these sources and nothing else."""
        return Contract(self.horizon, self.tail, self.moments, frozenset(sources))

    def __le__(self, other: Contract) -> bool:
        """Whether every stream that meets this contract meets the other one. It may not have further sources."""
        if self.horizon != other.horizon or not self.sources <= other.sources:
            return False
        a, b = _same_width(self.tail, other.tail)
        return bool((a <= b).all()) and all(
            t in self.moments and self.moments[t][0] <= x and self.moments[t][1] <= m
            for t, (x, m) in other.moments.items())

    def __or__(self, other: Contract) -> Contract:
        """The smallest contract that both streams meet."""
        if self.horizon != other.horizon:
            raise ValueError("the contracts have different horizons")
        a, b = _same_width(self.tail, other.tail)
        moments = {t: tuple(map(max, self.moments[t], other.moments[t])) for t in self.moments.keys() & other.moments}
        return Contract(self.horizon, np.maximum(a, b), moments, self.sources | other.sources)

    def loosened(self, factor: float = 1.05, plus: float = 1e-9, spare: float = 0.002, most: float = 0.25) -> Contract:
        """A larger contract that leaves room for other modules: all chances are `factor` times larger plus `plus`,
        long windows may bring `spare` more packets per step, and only the theta up to `most` are kept."""
        tail = np.minimum(self.tail * factor + plus, 1.0)
        tail[np.arange(tail.shape[1]) > grid(self.horizon)[:, None] * self.most] = 0.0
        tail[:, 0] = 1.0
        moments = {t: (x + np.log(factor) + t * spare * self.horizon, m + t * spare)
                   for t, (x, m) in self.moments.items() if t <= most}
        return Contract(self.horizon, tail, moments, self.sources)


def _same_width(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = max(a.shape[1], b.shape[1])
    return tuple(np.pad(x, ((0, 0), (0, w - x.shape[1]))) for x in (a, b))


def program(P, sent, name: str, horizon: int = 500, thetas=THETAS) -> Contract:
    """The contract of a finite chain that sends `sent[s]` packets in the step that leads to state s. Two outputs
    of one program have the same `name`, and two programs have different ones."""
    P, sent = sp.csr_matrix(P), np.asarray(sent, dtype=int)
    P.eliminate_zeros()
    x = np.full(len(sent), 1 / len(sent))
    for _ in range(200):
        x = (x + P.T @ x) / 2
    zero = int(x.argmax())
    d, clock = period(P, zero), None
    if d > 1:                                                      # the step of the period, for every state
        order, back = breadth_first_order(P, zero)
        if len(order) < len(sent):
            raise ValueError("some states of a program with a period cannot be reached again")
        clock = np.zeros(len(sent), int)
        for s in order[1:]:
            clock[s] = (clock[back[s]] + 1) % d
    a = Module(P, sent, clock)
    steps = grid(horizon)
    law = [a.windows(horizon, z)[steps - 1].sum(axis=1) for z in range(d)]
    tail = np.max([_tails(x, steps, a.most) for x in law], axis=0)
    moments = {}
    for t in thetas:
        try:
            every = [a.beyond(horizon, t, z) for z in range(d)]
        except OverflowError:
            continue
        moments[t] = max(x for x, _ in every), max(m for _, m in every)
    return Contract(horizon, tail, moments, frozenset([name]))


def join(*streams: Contract) -> Contract:
    """The contract of all streams together."""
    if len({c.horizon for c in streams}) > 1:
        raise ValueError("the contracts have different horizons")
    out = streams[0]
    for c in streams[1:]:
        out = _apart(out, c) if not out.sources & c.sources else _shared(out, c)
    return out


def copies(c: Contract, count: int, name: str) -> Contract:
    """The contract of `count` streams from as many modules of the same kind. Their sources are called after
    `name`: the same name means the same modules, and another name means modules that are independent of them."""
    out, power, left = None, c, count
    while left:
        if left & 1:
            out = power if out is None else _apart(out, power)
        left >>= 1
        if left:
            power = _apart(power, power)
    return out.of(*(f"{name}[{i}].{s}" for s in c.sources for i in range(count)))


def _apart(a: Contract, b: Contract) -> Contract:
    p, q = a.law(), b.law()
    law = np.zeros((len(p), p.shape[1] + q.shape[1] - 1))
    for row, n in enumerate(grid(a.horizon)):
        i, j = n * a.most + 1, n * b.most + 1
        law[row, :i + j - 1] = np.convolve(p[row, :i], q[row, :j])
    tail = _tails(law * (1 + 2 * law.shape[1] * EPS), grid(a.horizon), a.most + b.most)
    moments = {t: (_up(a.moments[t][0] + b.moments[t][0]), _up(a.moments[t][1] + b.moments[t][1]))
               for t in a.moments.keys() & b.moments}
    return Contract(a.horizon, tail, moments, a.sources | b.sources)


def _shared(a: Contract, b: Contract) -> Contract:
    """Nothing is known about how the two depend on each other."""
    tail = np.ones((len(a.tail), a.tail.shape[1] + b.tail.shape[1] - 1))
    for row, n in enumerate(grid(a.horizon)):
        x, y = np.append(a.tail[row, :n * a.most + 1], 0.0), np.append(b.tail[row, :n * b.most + 1], 0.0)
        for i in np.unique(np.linspace(0, len(x) - 1, 200).astype(int)):       # any i gives a bound
            k = np.arange(max(i - 1, 0), min(i + len(y) - 2, n * (a.most + b.most)) + 1)
            tail[row, k] = np.minimum(tail[row, k], x[i] + y[k + 1 - i])
        tail[row, n * (a.most + b.most) + 1:] = 0.0
    tail = np.minimum(tail * (1 + 4 * EPS), 1.0)
    tail[:, 0] = 1.0
    moments = {}
    for t in a.moments.keys() & b.moments:                         # Hoelder, with 1 / t = 1 / u + 1 / v
        best = None
        for u in a.moments:
            if u > t * 1.01:
                need = 1 / (1 / t - 1 / u)
                v = min((v for v in b.moments if v >= need * (1 - 1e-12)), default=None)
                if v:
                    x, m = (t / u * a.moments[u][i] + t / v * b.moments[v][i] for i in (0, 1))
                    more = 2e-12 * t * (a.most + b.most)           # if v is slightly too small
                    x, m = x + more * a.horizon, m + more
                    if best is None or m < best[1]:
                        best = x, m
        if best:
            moments[t] = _up(best[0]), _up(best[1])
    return Contract(a.horizon, tail, moments, a.sources | b.sources)


def _up(x: float) -> float:
    return x + 16 * EPS * (abs(x) + 1)


def _spare(theta: float, rate: int, m: float) -> float:
    """At most theta * rate - m."""
    return theta * rate - m - 4 * EPS * (theta * rate + abs(m))


def _long(c: Contract, rate: int, start) -> np.ndarray:
    """sum over n > H of P(a window of n steps brings start + (n - H) * rate packets or more)."""
    best = np.full(np.shape(start), np.inf)
    for t, (x, m) in c.moments.items():
        spare = _spare(t, rate, m)
        if spare > 1e-9:
            y = x - spare - t * np.asarray(start, float)
            best = np.minimum(best, np.exp(np.minimum(y + 16 * EPS * (abs(x) + t * np.abs(start) + 1), 700))
                              / -np.expm1(-spare) * (1 + 1e-9))
    return best


def backlog(c: Contract, rate: int, most: int = 80) -> np.ndarray:
    """[b]: a bound on the chance that a link holds b packets or more after it has sent."""
    n, b = np.arange(1, c.horizon + 1), np.arange(most + 1)
    at, row = b[:, None] + n * rate, np.searchsorted(grid(c.horizon), n)
    some = np.where(at < c.tail.shape[1], c.tail[row, np.minimum(at, c.tail.shape[1] - 1)], 0.0)
    if c.most <= rate:
        return (b == 0).astype(float)
    out = some.sum(axis=1) * (1 + (c.horizon + 4) * EPS) + _long(c, rate, b + c.horizon * rate) + TINY
    out[0] = 1.0
    return np.minimum(out, 1.0)


def output(c: Contract, rate: int) -> Contract:
    """The contract of what the link sends."""
    if c.most <= rate:                                             # nothing ever waits
        return c
    H, r, steps = c.horizon, rate, grid(c.horizon)
    rows = np.searchsorted(steps, np.arange(H + 1))
    tail = np.zeros((len(steps), H * r + 1))
    for row, n in enumerate(steps):
        k = np.arange(n * r + 1)
        for m in range(H - n + 1):
            some = c.tail[rows[n + m], m * r:m * r + len(k)]
            tail[row, :len(some)] += some
        tail[row, k] += _long(c, r, k + (H - n) * r) + TINY
    tail = np.minimum(tail * (1 + (H + 4) * EPS), 1.0)
    tail[:, 0] = 1.0
    moments = {}
    for t in THETAS:
        moments[t] = t * r * H * (1 + 4 * EPS), t * r * (1 + 4 * EPS)
        if t in c.moments and _spare(t, r, c.moments[t][1]) > 1e-9:
            x, m = c.moments[t]
            moments[t] = _up(x - np.log(-np.expm1(-_spare(t, r, m))) + 1e-12), m
    return Contract(H, tail, moments, c.sources)


def lost(c: Contract, rate: int, room: int) -> float:
    """A bound on the packets lost per step at a link that keeps at most `room` packets."""
    high = backlog(c, rate, room + max(c.most - rate, 0) + 1)
    return float(high[room + 1:room + 1 + max(c.most - rate, 0)].sum()) * (1 + 1e-12)


@dataclass(frozen=True)
class Interface:
    """What the rest of a network may rely on: what a module sends, at least how many packets per step on
    average, at most how many of each flow it loses per step, and [w] the share of its packets that wait more than
    w steps."""
    sends: Contract
    sent: float
    lost: np.ndarray
    waits: np.ndarray

    def of(self, *sources: str) -> Interface:
        return Interface(self.sends.of(*sources), self.sent, self.lost, self.waits)

    def __le__(self, other: Interface) -> bool:
        """Whether a module with this interface can take the place of every module with the other one."""
        return (self.sends <= other.sends and self.sent >= other.sent and self._like(other)
                and bool((self.lost <= other.lost).all() and (self.waits <= other.waits).all()))

    def __or__(self, other: Interface) -> Interface:
        """The smallest interface that both modules have."""
        if not self._like(other):
            raise ValueError("the interfaces have different flows or waits")
        return Interface(self.sends | other.sends, min(self.sent, other.sent), np.maximum(self.lost, other.lost),
                         np.maximum(self.waits, other.waits))

    def _like(self, other: Interface) -> bool:
        return self.lost.shape == other.lost.shape and self.waits.shape == other.waits.shape

    def loosened(self, factor: float = 1.05, plus: float = 1e-9, spare: float = 0.002) -> Interface:
        return Interface(self.sends.loosened(factor, plus, spare), max(self.sent - spare, self.sent / 2),
                         self.lost * factor + plus, np.minimum(self.waits * factor + plus, 1.0))


def interface(P, name: str, queue, sent, lost, most: int = 160, horizon: int = 500) -> Interface:
    """The interface of a program, for the packets of one queue: what the queue holds after the step that led to each
    state, and how many packets left it in that step. `lost` has a row for every flow of the program, with how many
    packets the next step loses on average."""
    sent, lost = np.asarray(sent, dtype=int), np.atleast_2d(np.asarray(lost, dtype=float))
    pi = Module(P, np.arange(len(sent))).pi                        # upper bounds, with a total just above 1
    mean = sum(1.0 - float(pi[sent < k].sum()) - 2 * len(pi) * EPS for k in range(1, int(sent.max()) + 1))
    return Interface(program(P, sent, name, horizon), mean, lost @ pi * (1 + 2 * len(pi) * EPS),
                     switch(P, queue, sent, most)[0])


def waits(own: Interface, count: int, name: str, path: list) -> np.ndarray:
    """[w]: a bound on the share of the packets of `count` modules with the interface `own` that wait more than w
    steps, at their module and at the links of `path` together. `path` has a pair for every link: the contracts of
    the streams that join there, and the rate. All queues are first in, first out. The modules get the names that
    `copies` gives them, so other streams of the same modules in `path` need these names as well."""
    if own.sent <= 0:
        raise ValueError("the modules may send nothing, so a share of their packets has no bound")
    if any(own.sends.sources & c.sources for others, _ in path for c in others):
        raise ValueError(f"a stream on the path has a source of `own`: is it one of the modules called {name}?")
    total, w = own.waits, np.arange(len(own.waits))
    stream, brought = copies(own.sends, count, name), count * own.sends.most
    for others, rate in path:
        stream = join(stream, *others)
        high = np.append(backlog(stream, rate, int(w[-1]) * rate + brought), 0.0)
        # Of the packets that come in one step, at most min(brought, q - w * rate) are still there w steps later.
        here = sum(high[w * rate + j] for j in range(1, brought + 1)) / (count * own.sent) * (1 + 1e-9)
        total = np.array([min(total[v] + here[x - v] for v in range(x + 1)) for x in w])      # X > v or Y > x - v
        stream, brought = output(stream, rate), rate if others else min(brought, rate)
    return np.minimum(total * (1 + 1e-12), 1.0)
