"""Tests of the bounds on waiting times, against exact chains of whole small networks in which one packet is
followed from its switch to the end of the path. Run all, or one: test_delay.py NAME SEED"""

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]

from certsyn import delay  # noqa: E402
from certsyn.compose import Link, Module  # noqa: E402
from test_path import program  # noqa: E402


def scheduler(rng, load: float, space: int, most: int):
    """A random switch: (P, queue after the step, packets sent in it). Traffic has two phases."""
    turn = rng.uniform(0.1, 0.5, 2)
    brings = rng.random((2, 3)) ** 2 + 0.05
    brings[0, 1:] *= 0.2
    brings /= brings.sum(axis=1, keepdims=True)
    while brings[:, 1:].sum() / 2 + brings[:, 2].sum() / 2 > load:
        brings[:, 1:] *= 0.9
        brings[:, 0] = 1 - brings[:, 1:].sum(axis=1)
    serves = rng.uniform(0.5, 1, space + 1)
    states, edges, todo = {(0, 0, 0): 0}, [], [(0, 0, 0)]
    while todo:
        x = todo.pop()
        for phase, p in ((x[0], 1 - turn[x[0]]), (1 - x[0], turn[x[0]])):
            for a in range(3):
                held = min(x[1] + a, space)
                for s, g in ((min(held, most), serves[held]), (0, 1 - serves[held])):
                    y = (phase, held - s, s)
                    if y not in states:
                        states[y] = len(states)
                        todo.append(y)
                    edges.append((states[x], states[y], p * brings[phase, a] * g))
    i, j, v = zip(*edges)
    table = np.array(list(states))
    return sp.csr_matrix((v, (i, j)), shape=(len(states),) * 2), table[:, 1], table[:, 2]


def exact(own, count, at_a, rate_a, at_b, rate_b, caps, most):
    """[switch, links, total][w]: the chance that a packet waits more than w steps, over the packets of `count`
    switches `own`. Of the packets that come to a link in one step, those of the other programs go first."""
    P, sent = sp.identity(1, format="csr"), np.zeros((1, 0), int)
    for Q, d in [(own[0], own[2])] * count + at_a + at_b:
        P, sent = (sp.kron(P, Q, format="csr"),
                   np.concatenate([np.repeat(sent, len(d), 0), np.tile(d, len(sent))[:, None]], axis=1))
    n, T, E = len(sent), P.T.tocsr(), P.tocoo()
    mine, a, b = sent[:, :count], sent[:, count:count + len(at_a)].sum(1), sent[:, count + len(at_a):].sum(1)
    qa, qb = (x.ravel()[None] for x in np.indices([c + 1 for c in caps]))
    G, top = qa.size, int(own[1].max()) + 2

    # The network without the packet that is followed
    ya = qa + (mine.sum(1) + a)[:, None]
    yb = qb + b[:, None] + np.minimum(ya, rate_a)
    na, nb = np.minimum(np.maximum(ya - rate_a, 0), caps[0]), np.minimum(np.maximum(yb - rate_b, 0), caps[1])
    cell = na * (caps[1] + 1) + nb
    row = np.arange(n)[:, None]
    law = np.full((n, G), 0.0)
    law[:, 0] = 1 / n
    for i in range(20_000):
        new = np.bincount((row * G + cell).ravel(), (T @ law).ravel(), n * G).reshape(n, G)
        done, law = i % 50 == 0 and abs(new - law).sum() < 1e-12, new
        if done:
            break

    # Places of the packet: 0 has left, then the p-th in its switch, in link A, or in link B
    long = [top, caps[0] + int((mine.sum(1) + a).max()), caps[1] + int(b.max()) + rate_a]
    base = np.cumsum([1, *long])
    size = base[3]
    p = np.arange(size)[None, None]
    queue_of = np.zeros((count, n), int)
    index = np.indices([len(own[1])] * count + [len(d) for _, d in at_a + at_b]).reshape(count + len(at_a + at_b), -1)
    for i in range(count):
        queue_of[i] = own[1][index[i]]

    def follow(start, i):
        """Mass that is left [in the switch, anywhere] after each step."""
        s = mine[:, i][:, None, None]
        in_a = (qa + (a + mine[:, :i].sum(1))[:, None])[:, :, None]         # packets before mine at A
        before_b = (qb + b[:, None])[:, :, None]
        to = np.zeros((n, G, size), int)
        k = p - base[0] + 1                                                # place in the switch
        there = (p >= base[0]) & (p < base[1])
        pos_a = np.where(there & (k <= s), in_a + k, 0)
        to = np.where(there & (k > s), base[0] + k - s - 1, to)
        k = p - base[1] + 1
        there = (p >= base[1]) & (p < base[2])
        pos_a = np.where(there, k, pos_a)
        to = np.where(pos_a > rate_a, base[1] + pos_a - rate_a - 1, to)
        pos_b = np.where((pos_a > 0) & (pos_a <= rate_a), before_b + pos_a, 0)
        k = p - base[2] + 1
        pos_b = np.where(p >= base[2], k, pos_b)
        to = np.where(pos_b > rate_b, base[2] + pos_b - rate_b - 1, to)
        assert to.max() < size
        to = ((row * G + cell)[:, :, None] * size + to).ravel()
        x, left = start, []
        for _ in range(most + 1):
            x = np.bincount(to, x.ravel(), n * G * size).reshape(n, G, size)
            x[:, :, 0] = 0
            left.append((x[:, :, base[0]:base[1]].sum(), x.sum()))
            x = (T @ x.reshape(n, -1)).reshape(n, G, size)
        return np.array(left).T

    came, went, out = 0.0, 0.0, np.zeros((3, most + 1))
    for i in range(count):
        start = np.zeros((n, G, size))
        for x, y, v in zip(E.row, E.col, E.data):
            old = queue_of[i][x]
            for place in range(old + 1, queue_of[i][y] + mine[y, i] + 1):
                start[y, :, base[0] + place - 1] += v * law[x]
        came += start.sum()
        at_switch, all_ = follow(start, i)
        out[0] += at_switch
        out[2] += all_
        start = np.zeros((n, G, size))
        moved = T @ law
        for k in range(1, int(mine.max()) + 1):
            start[:, :, base[0] + k - 1] = moved * (mine[:, i] >= k)[:, None]
        went += start.sum()
        out[1] += follow(start, i)[1]
    assert abs(came / went - 1) < 1e-9, (came, went)
    return out / came


def compare(own, count, at_a, rate_a, at_b, rate_b, caps=(10, 8), most=20):
    true = exact(own, count, at_a, rate_a, at_b, rate_b, caps, most)
    m = Module(own[0], own[2])
    others = [[(Module(Q, d), 1) for Q, d in x] for x in (at_a, at_b)]
    at = delay.switch(own[0], own[1], own[2], most)
    along = delay.links(m, count, [(others[0], rate_a), (others[1], rate_b)], most, held=60, full=0.7)
    in_all = delay.total(at, along)
    assert (abs(at[0] / true[0] - 1)[true[0] > 1e-6] < 1e-6).all(), "the wait at a switch is exact"
    worst = []
    for x, high in ((true[1], along[0]), (true[1], along[1]), (true[2], in_all)):
        assert (high >= x * (1 - 1e-7) - 1e-10).all(), (high / x)[:10]
        seen = (x > 1e-4) & (np.arange(most + 1) * max(rate_a, rate_b) < min(caps) // 2)
        worst.append(float((high / x)[seen].max(initial=1)))
    return worst


def test_random_paths(seed=0, trials=3):
    rng, worst = np.random.default_rng(seed), []
    for _ in range(trials):
        count, rate_a, extra = int(rng.integers(1, 3)), int(rng.integers(1, 3)), bool(rng.integers(0, 2))
        load = rng.uniform(0.3, 0.6) * rate_a
        own = scheduler(rng, min(load / (count + extra), 0.9), 2 if count + extra > 1 else 4, 1 if count > 1 else 2)
        at_a = [program(rng, 2, 2, load / (count + 1))] if extra else []
        rate_b = rate_a + int(rng.integers(0, 2))
        at_b = [program(rng, 2, 2, max(rng.uniform(0.3, 0.6) * rate_b - load, 0.1))]
        try:
            worst.append(compare(own, count, at_a, rate_a, at_b, rate_b))
        except ValueError as e:
            assert "overloaded" in str(e), e
    print("  largest ratios for chances above 1e-4: links %.2f, total %.2f" % tuple(np.max(worst, axis=0)[[0, 2]]),
          f"({len(worst)} networks)")


def test_packets_that_leave_together():
    """A switch that sends one packet at a time behind long bursts of others: at the first link its packets
    wait, and then several of them leave in one step."""
    rng = np.random.default_rng(5)
    own, fair = scheduler(rng, 0.4, 3, 1), np.full((2, 2), 0.5)
    bursts = np.array([[0.9, 0.1], [0.6, 0.4]]), np.array([0, 3])
    print("  largest ratios: links %.2f, whatever the switch does %.2f, total %.2f" %
          tuple(compare(own, 1, [bursts], 2, [(fair, np.array([0, 1]))], 3, caps=(24, 8))))


def test_the_scheduler_by_hand(most=100):
    """The wait at the scheduler of results/edge_8x5.buffy, against a step written here by hand. Needs BUFFYC."""
    from certsyn.model import build
    k = build(Path(__file__).resolve().parents[1] / "experiments" / "certsyn" / "results" / "edge_8x5.buffy")
    proved, _ = delay.switch(k.P, k.var("edge_ib0"), k.var("edge_sent"), most)
    room = 40
    q1 = np.arange(room + 1)

    def moves(law):
        """law[phase, q0, q1, ...] after the traffic of one step, and what the scheduler does with it.
        The traffic depends on the phase before the step, as in Buffy."""
        for phase, traffic in ((0, (0.9, 0.1)), (1, (0.4, 0.3, 0.3))):
            for more, chance in enumerate(traffic):
                for q0 in range(room + 1):
                    x0 = min(q0 + more, room)
                    F = np.zeros_like(law[0, 0])
                    for b, c in ((0, 0.65), (1, 0.35)):
                        np.add.at(F, np.minimum(q1 + b, room), law[phase, q0] * chance * c)
                    yield phase, q0, x0, (x0 > 0) & ((q1 == 0) | (x0 >= 38) | (q1 < 2)), F

    def turn(law):
        return np.stack([0.8 * law[0] + 0.2 * law[1], 0.2 * law[0] + 0.8 * law[1]])

    def step(law):                                                 # without a packet that is followed
        out = np.zeros_like(law)
        for phase, _, x0, go, F in moves(law):
            out[phase, x0 - 1, q1[go]] += F[go]
            np.add.at(out[phase, x0], np.maximum(q1 - 1, 0)[~go], F[~go])
        return turn(out)

    # The chain from Buffy only gives a good start for the long-run law.
    x, T = np.full(k.P.shape[0], 1 / k.P.shape[0]), k.P.T.tocsr()
    while abs(T @ x - x).sum() > 1e-14:
        x = T @ x
    law = np.zeros((2, room + 1, room + 1))
    np.add.at(law, (k.var("on"), k.var("edge_ib0"), k.var("edge_ib1")), x)
    print("  a step written by hand changes the long-run law by %.1e" % abs(step(law) - law).sum())
    assert abs(step(law) - law).sum() < 1e-12

    # at[phase, q0, q1, p]: the packet that is followed is the p-th in q0
    at, came, true = np.zeros((2, room + 1, room + 1, room + 2)), 0.0, np.empty(most + 1)
    for phase, q0, x0, go, F in moves(law):
        for place in range(q0 + 1, x0 + 1):
            came += F.sum()
            if place > 1:
                at[phase, x0 - 1, q1[go], place - 1] += F[go]
            np.add.at(at[phase, x0, :, place], np.maximum(q1 - 1, 0)[~go], F[~go])
    for w in range(most + 1):
        true[w], at = at.sum() / came, turn(at)
        new = np.zeros_like(at)
        for phase, _, x0, go, F in moves(at):
            new[phase, x0 - 1, q1[go], 1:-1] += F[go][:, 2:]
            np.add.at(new[phase, x0], np.maximum(q1 - 1, 0)[~go], F[~go])
        at = new
    print("  largest difference: %.1e, and relative down to a chance of 1e-6: %.1e" %
          (abs(proved - true).max(), abs(proved / true - 1)[true > 1e-6].max()))
    assert (proved > true * (1 - 1e-9)).all() and (proved < true + 1e-8).all()
    assert (proved < true * (1 + 2e-5))[true > 1e-6].all()


def late_or_lost(own, count, rate, room, most):
    """[w]: the exact share of the packets that the link loses or that leave it more than w steps after they came
    to their switch. `count` switches `own` feed a link that keeps `room` packets, those of the first switch
    first. A packet is followed through the chain of the whole network."""
    P, queue, sent = sp.identity(1, format="csr"), np.zeros((1, 0), int), np.zeros((1, 0), int)
    for _ in range(count):
        n = P.shape[0]
        P = sp.kron(P, own[0], format="csr")
        queue, sent = (np.concatenate([np.repeat(x, len(y), 0), np.tile(y, n)[:, None]], axis=1)
                       for x, y in ((queue, own[1]), (sent, own[2])))
    n, T, E = len(sent), P.T.tocsr(), P.tocoo()

    def link(x):
        """The link's part of a step: x[state, held] after the switches moved."""
        out = np.zeros_like(x)
        for q in range(room + 1):
            np.add.at(out, (np.arange(n), np.clip(q + sent.sum(1) - rate, 0, room)), x[:, q])
        return out

    x = np.zeros((n, room + 1))
    x[:, 0] = 1 / n
    for _ in range(6000):
        y = link(T @ x)
        x, change = y, abs(y - x).sum()
        if change < 1e-15:
            break
    bad, came = np.zeros(most + 1), 0.0
    for i in range(count):
        top = int(queue[:, i].max() + sent[:, i].max()) + 1
        # at[p][state, held]: packets that are the p-th in the queue of switch i, before it sends in this step
        at = np.zeros((top + 1, n, room + 1))
        new = queue[E.col, i] + sent[E.col, i] - queue[E.row, i]
        for p in range(1, top + 1):
            y = (p > queue[E.row, i]) & (p <= queue[E.row, i] + new)
            np.add.at(at[p], E.col[y], E.data[y, None] * x[E.row[y]])
        came += at.sum()
        before = sent[:, :i].sum(1)
        for w in range(200):
            after = np.zeros_like(at)
            for p in range(1, top + 1):
                goes = p <= sent[:, i]
                for q in range(room + 1):
                    place = q + before + p                          # in the link, before it sends
                    wait = np.where(place <= rate, 0, -(-(place - rate) // rate)) + w
                    lost = place > rate + room
                    for y, v in ((lost, most + 1), (~lost, 0)):
                        for s in np.flatnonzero(goes & y):
                            bad[:min(max(wait[s], v), most + 1)] += at[p, s, q]
                left = np.where(goes[:, None], 0.0, at[p])
                rest = link(left)
                for k in np.unique(sent[:, i]):
                    if p > k:
                        after[p - k][sent[:, i] == k] += rest[sent[:, i] == k]
            at = np.stack([T @ y for y in after])
            if at.sum() < 1e-16 * came:
                break
    return bad / came


def test_late_or_lost_at_a_link_with_little_space(seed=0, trials=4, count=2, rate=1):
    """The share of packets that are lost at the link or late, as deadline_study.py proves it. Returns whether the
    bound that holds whatever the packet's own scheduler does made a difference."""
    rng, worst, helped = np.random.default_rng(300 + seed), 1.0, False
    for _ in range(trials):
        room, most = int(rng.integers(1, 5)), 25
        own = scheduler(rng, rng.uniform(0.2, 0.4), int(rng.integers(2, 5)) if count == 2 else 2, 1)
        m = Module(own[0], own[2])
        true = late_or_lost(own, count, rate, room, most)
        link, here = Link([(m, count)], rate, 60), delay.switch(*own, most)
        on = delay.within(delay.links(m, count, [([], rate)], most, 60, given=link), room, rate)
        for newest in (0, 2):
            high = link.lost(room, newest) / (count * m.mean) * (1 + 1e-6) + delay.total(here, on)
            seen = true > 1e-10
            assert (high[seen] >= true[seen] * (1 - 1e-7)).all(), (room, newest, high[seen] / true[seen])
        worst = max(worst, max(high[w] / true[w] for w in range(most + 1) if true[w] > 1e-6))
        helped |= bool((delay.total(here, on) < 0.999 * delay.total(here, (on[0], np.ones(most + 1))))[seen].any())
    print(f"  largest ratio to the exact share, down to 1e-6: {worst:.2f}")
    return helped


def test_late_or_lost_with_three_switches(seed=0):
    """The link has space for a scheduler that sends all the time, so the bound for that case is not 1."""
    assert test_late_or_lost_at_a_link_with_little_space(seed, 3, count=3, rate=2)


def test_more_packets_in_a_step_than_the_queue_holds():
    """Three packets come one by one, then two more, and all five leave at once."""
    P = np.array([[.5, .5, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1], [1, 0, 0, 0, 0]])
    longer, exactly = delay.switch(P, np.array([0, 1, 2, 3, 0]), np.array([0, 0, 0, 0, 5]), 4)
    assert np.allclose(longer, [.6, .4, .2, 0, 0], atol=1e-7) and np.allclose(exactly, [.4, .2, .2, .2, 0], atol=1e-7)


def test_scheduler_that_almost_never_sends_is_refused():
    own = Module([[0.6 - 1e-10, 0.4, 1e-10], [0.5, 0.5, 0], [0.5, 0.5, 0]], [0, 0, 1])
    try:
        delay.links(own, 2, [([(Module([[0.7, 0.3]] * 2, [0, 1]), 2)], 1)], 3, held=20)
    except ValueError:
        return
    raise AssertionError("not refused")


def test_queue_that_loses_track_is_refused():
    try:
        delay.switch(np.array([[0.5, 0.5], [0.5, 0.5]]), np.array([0, 2]), np.array([0, 0]), 5)
    except ValueError:
        return
    raise AssertionError("not refused")


if __name__ == "__main__":
    tests = {k: v for k, v in globals().items() if k.startswith("test_")}
    if len(sys.argv) > 1:
        tests[sys.argv[1]](*map(int, sys.argv[2:]))
    else:
        for name, test in tests.items():
            print(name, flush=True)
            test()
