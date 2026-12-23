"""Bounds on how long packets wait: at a scheduler, at the links after it, and in total.

All bounds are on the chance that a packet waits more than w steps, over all accepted packets in the long
run. A packet that is sent on in the step in which it came waits 0 steps there. Queues and links are
first in, first out. The fixed time that a connection takes comes on top.

At the switch, a packet that has p packets up to and including itself in its queue after a step leaves in
the step in which the scheduler sends the p-th packet from then on. `switch` follows such a packet through
the chain of the scheduler, so its result is exact up to the bounds on the stationary distribution.

At a link that holds q packets after the step in which a packet came, at most q packets are left to send up
to and including this one, so it leaves after at most ceil(q / rate) further steps.

The waits at two places are not independent. If X and Y are the two waits, X + Y > w means that X > w,
or that X = w + 1 - j and Y >= j for some j from 1 to w + 1. `add` bounds each of these chances by the
smallest of P(X = w + 1 - j), P(Y >= j) and P(X = w + 1 - j) times a bound on Y >= j that holds whatever
happens before. Such a bound exists because the event that `Link` bounds, that some window brings too
many packets, can only become more likely if a source sends more. So

  between two links    let the link before send `rate` packets in every step
  after the switch     let the packet's own scheduler send as much as it can in every step

and the rest of the network is independent of the packet's past.

From some j on, `add` can also use the single chance P(Y >= j) for all the terms together. For the average
packet this is clear. For a packet that comes to the first place at a time t that does not depend on
the queues, Y >= i and X = w + 1 - i mean that the second link holds more than (i - 1) * rate packets
at time t + w + 1 - i. It sends at most `rate` per step, so it holds more than (j - 1) * rate at time
t + w + 1 - j, for all i >= j. That is one event at one fixed time.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from certsyn.compose import EPS, Link, Module, Upstream


def always(packets: int = 1) -> Module:
    """A program that sends `packets` in every step."""
    return Module(sp.csr_matrix(np.ones((1, 1))), np.array([packets]))


def switch(P, queue: np.ndarray, sent: np.ndarray, most: int) -> tuple[np.ndarray, np.ndarray]:
    """[w]: bounds on the chance that a packet waits more than w steps at its scheduler, and exactly w
    steps, for w up to `most`. `queue` is what the packet's queue holds after the step that led to each
    state, and `sent` how many of its packets left in that step."""
    P, queue, sent = sp.csr_matrix(P), np.asarray(queue, dtype=int), np.asarray(sent, dtype=int)
    P.eliminate_zeros()
    n, top = len(queue), int(queue.max())
    pi = Module(P, np.arange(n)).pi                                # unequal labels: no states are merged
    E = P.tocoo()
    came = queue[E.col] + sent[E.col] - queue[E.row]
    if (came < 0).any() or (sent < 0).any():
        raise ValueError("packets leave the queue without being sent")
    flow = pi[E.row] * E.data
    # at[s, p]: the rate at which packets come in and are the p-th in the queue after that step
    at = np.zeros((n, top + 1))
    for p in range(1, top + 1):
        new = (p <= queue[E.col]) & (p > queue[E.col] - came)
        at[:, p] = np.bincount(E.col[new], flow[new], n)
    # Packets sent per step, from below: the bounds on the other states are upper bounds, with total 1.
    rate = sum(1.0 - float(pi[sent < k].sum()) - 2 * n * EPS for k in range(1, int(sent.max()) + 1))
    rate *= 1 - 1e-12
    if rate <= 0:
        raise ValueError("no packets are sent")
    gone = float(flow @ np.maximum(came - queue[E.col], 0))        # sent in the step in which they came
    out, exactly, T = np.empty(most + 1), np.empty(most + 1), P.T.tocsr()
    size = int(np.diff(T.indptr).max()) + 4
    for w in range(most + 1):
        slack = (1 + ((w + 1) * size + 4 * n) * EPS) / rate
        out[w], exactly[w] = at.sum() * slack, gone * slack
        moved = T @ at
        at = np.zeros_like(at)
        for k in np.unique(sent[sent <= top]):                     # more than `top` leave nothing behind
            rows = sent == k
            at[rows, 1:top + 1 - k] = moved[rows, 1 + k:]
        gone = sum(float(moved[sent == k, 1:1 + k].sum()) for k in np.unique(sent))
    return np.minimum(out, 1.0), np.minimum(exactly, 1.0)


def add(exactly: np.ndarray, first: np.ndarray, second: np.ndarray, apart: np.ndarray) -> np.ndarray:
    """[w]: a bound on the chance that X + Y > w. `exactly[v]` bounds X = v, `first[w]` X > w, `second[w]`
    Y > w, and `apart[w]` Y > w given anything about X."""
    out = np.empty(len(first))
    for w in range(len(first)):
        x = exactly[w::-1]                                         # X = w + 1 - j for j = 1, 2, ...
        some = np.minimum(np.minimum(x, second[:w + 1]), x * apart[:w + 1])
        # The terms from some j on can also be replaced by P(Y >= j).
        rest = np.append(second[:w + 1], 0.0)
        out[w] = first[w] + (np.append(0.0, np.cumsum(some)) + rest).min()
    return np.minimum(out * (1 + 1e-12), 1.0)


def _over(link: Link, most: int, packets: int = 0, sent: float = 1.0) -> np.ndarray:
    """[w]: a bound on the chance that a packet waits more than w steps at the link. With `packets`, it is for
    the average packet of a group that brings at most so many in one step, and at least `sent` on average.
    Otherwise it is for a time that does not depend on the queue, and a packet that comes then."""
    high = np.append(np.minimum.accumulate(link.high), link.high[-1])
    at = np.minimum(np.arange(most + 1) * link.rate + 1, len(high) - 1)
    if not packets:
        return high[at]
    # Of the packets that came in a step, at most min(packets, q - w * rate) are still there w steps later.
    each = sum(high[np.minimum(at + j, len(high) - 1)] for j in range(packets))
    return np.minimum(each / sent * (1 + 1e-9), 1.0)


def links(own: Module, count: int, path: list, most: int, held: int = 100, full: float = 0.97,
          given: Link | None = None, longer: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Bounds on the wait at the links of a path, over the packets of `count` equal schedulers `own` that
    feed the first link. `path` has a pair for every link: the list of the other (module, count) that feed
    it, and its rate. The second result holds whatever the packet's own scheduler does. It is 1 if some link
    has a load of more than `full` when that scheduler sends all the time.

    `given` is the proof for the first link, if there is one already. The second result adds at most `longer`
    per link for long windows, and is faster to compute if that is larger."""
    result = []
    for free in (False, True):
        feeds = [(own, count)] if not free else [(own, count - 1), (always(own.most), 1)][count == 1:]
        # The bounds on the stationary distribution are upper bounds with a total just above 1.
        sent = count * (own.mean - 2 * own.most * max(float(own.pi.sum()) - 1, 0.0)) * (1 - 1e-9)
        if sent <= 0:
            raise ValueError("the scheduler sends too rarely for a bound on its average packet")
        total, brought, before = None, count * own.most, None
        for others, rate in path:
            if free and sum(n * a.mean for a, n in feeds + others) >= full * rate:
                total = np.ones(most + 1)
                break
            if given is not None and total is None and not free:
                link = given
            else:
                link = Link(feeds + others, rate, held, longer=longer if free else 1e-8)
            here = _over(link, most) if free else _over(link, most, brought, sent)
            if total is None:
                total = here
            else:
                apart = np.ones(most + 1)
                if sum(n * a.mean for a, n in others) + before < full * rate:
                    apart = _over(Link([(always(before), 1)] + others, rate, held, longer=longer), most)
                total = add(np.append(1.0, total[:-1]), total, here, apart)
            # Packets of others can hold up those of the group, so that more of them leave in one step
            # than came in any step.
            brought, before = rate if others else min(brought, rate), rate
            feeds = [(Upstream(feeds + others, rate), 1)]
        result.append(total)
    return result[0], result[1]


def within(along: tuple[np.ndarray, np.ndarray], room: int, rate: int) -> tuple[np.ndarray, np.ndarray]:
    """The results of `links` for a path of one link that keeps at most `room` packets after it has sent. No
    packet that it accepts waits longer than room / rate steps, rounded up. The others are lost, and count as
    packets that do not wait."""
    can = np.arange(len(along[0])) * rate < room
    return along[0] * can, along[1] * can


def total(at: tuple[np.ndarray, np.ndarray], along: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """The wait at the switch and at the links together, from the results of `switch` and `links`."""
    return add(at[1], at[0], *along)
