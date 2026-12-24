"""Tests of contracts (src/certsyn/contracts.py), against exact chains of whole small networks. Run all, or one:
python tests/test_contracts.py [NAME SEED]"""

import subprocess
import sys
import tempfile
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from certsyn import contracts  # noqa: E402
from certsyn.compose import Module  # noqa: E402
from certsyn.contracts import Contract, Interface, backlog, copies, interface, join, lost, output, waits  # noqa: E402
from certsyn.contracts import program as contract  # noqa: E402
from test_delay import exact as exact_waits, scheduler  # noqa: E402
from test_path import exact, program, solve  # noqa: E402

LOOSE = 1 - 1e-7                                                   # the exact chains stop short of the limit


def above(name, high, true, cap, least: float = 1e-10) -> float:
    """No bound is below the truth. Near its limit the listed queue is cut short."""
    seen = np.flatnonzero(true[:cap - 4] > least)
    assert (high[seen] >= true[seen] * LOOSE).all(), (name, high[seen], true[seen])
    return max((high[b] / true[b] for b in seen if b and 1e-6 < true[b] < 0.1), default=1.0)


def chances(P, sent, n: int, start) -> np.ndarray:
    """[k]: the chance of k or more packets in n steps from the law `start` of the state before them."""
    law = {(s, 0): p for s, p in enumerate(start) if p}
    for _ in range(n):
        new = {}
        for (s, k), p in law.items():
            for t in np.flatnonzero(P[s]):
                new[t, k + sent[t]] = new.get((t, k + sent[t]), 0.0) + p * P[s, t]
        law = new
    out = np.zeros(n * int(max(sent)) + 1)
    for (_, k), p in law.items():
        out[k] += p
    return out[::-1].cumsum()[::-1]


def cycle(rng, steps: int, states: int):
    """A random program with a period of `steps`: (P, sent, its state per step of the period)."""
    n = steps * states
    P = np.zeros((n, n))
    for s in range(n):
        to = np.arange(states) + ((s // states + 1) % steps) * states
        P[s, to] = rng.dirichlet(np.ones(states))
    return P, rng.integers(0, 2, n), np.arange(n) // states


def test_table_of_a_program(seed=0, trials=8):
    """Every chance of a window is in the table, for programs with and without a period."""
    rng = np.random.default_rng(seed)
    for i in range(trials):
        if i % 2:
            P, sent, part = cycle(rng, int(rng.integers(2, 4)), 2)
        else:
            (P, sent), part = program(rng, 3, 2, 0.8), np.zeros(3, int)
        if not sent.any():
            continue
        c, x = contract(P, sent, "a", 8, thetas=(0.3,)), np.full(len(sent), 1 / len(sent))
        for _ in range(4000):
            x = (x + x @ P) / 2
        logx, logm = c.moments[0.3]
        for z in range(part.max() + 1):
            start = np.where(part == z, x, 0.0)
            start /= start.sum()
            for n in range(1, 12):
                true = chances(P, sent, n, start)
                if n <= 8:
                    k = np.arange(len(true))
                    assert (c.tail[n - 1, k] >= true * LOOSE).all(), (i, z, n)
                    if not part.any():
                        assert np.allclose(c.tail[n - 1, k], true, rtol=1e-6, atol=1e-12)
                else:
                    mean = np.exp(0.3 * np.arange(len(true))) @ (true - np.append(true[1:], 0))
                    assert np.log(mean) <= logx + (n - 8) * logm + 1e-9, (i, z, n)


def test_join_is_the_rule_in_lean(seed=0):
    """`conv` in lean/Contracts.lean, written out."""
    rng = np.random.default_rng(seed)
    (a, b), H = (contract(*program(rng, 3, most, 0.4), name, 6) for name, most in (("a", 1), ("b", 2))), 6
    c = join(a, b)
    for n in range(H):
        T, S = (np.append(x.tail[n], np.zeros(40)) for x in (a, b))
        for k in range((n + 1) * c.most + 1):
            want = sum((T[i] - T[i + 1]) * S[k - i] for i in range(k)) + T[k] * S[0]
            assert np.isclose(c.tail[n, k], want, rtol=1e-9, atol=1e-280), (n, k)


def test_links_written_out(seed=0, trials=4, far=260):
    """The rules for links, with the exact chances of every window up to `far` steps: a contract with a shorter table
    gives no less than these sums. If it is long, it does not give much more."""
    rng = np.random.default_rng(seed)
    for i in range(trials):
        H, r, load = ((250, 1, 0.55), (6, 1, 0.9))[i % 2]         # few chances of 1, or many long windows
        P, sent = program(rng, 2, 2, load)
        while Module(P, sent).mean < load - 0.1 or max(sent) < 2:  # packets wait
            P, sent = program(rng, 2, 2, load)
        law = Module(P, sent).windows(far).sum(axis=1)
        t = law[:, ::-1].cumsum(axis=1)[:, ::-1]                   # [n - 1, k]
        t = np.pad(t, ((0, 0), (0, 200 + far)))
        c = contract(P, sent, "m", H)
        high, out, b, n = backlog(c, r, 120), output(c, r), np.arange(1, 121), np.arange(1, far + 1)
        want = np.array([t[n - 1, x + n * r].sum() for x in b])
        assert (high[1:] >= np.minimum(want, 1) * LOOSE).all(), (i, high[1:] / want)
        assert H < 100 or (high[1:20] <= want[:19] * 20).all(), (i, high[1:] / want)
        for row, steps in enumerate(contracts.grid(H)):
            k, m = np.arange(1, steps * r + 1), np.arange(far - steps + 1)
            want = np.array([t[steps + m - 1, x + m * r].sum() for x in k])
            assert (out.tail[row, k] >= np.minimum(want, 1) * LOOSE).all(), (i, steps)
        for theta, (x, y) in out.moments.items():
            if theta * r - y > 1e-6:
                grow = np.exp(np.minimum(theta * (np.arange(law.shape[1])[None] - (n * r)[:, None]), 600))
                mean = (law * grow).sum(axis=1)                    # E exp(theta * (packets - n r))
                for steps in range(H, min(H + 20, far)):
                    assert np.log(mean[steps - 1:].sum()) + theta * r * steps <= x + y * (steps - H) + 1e-6, (i, theta)


def test_long_windows_written_out(seed=0, trials=6):
    """The rules for links from the rows and the moments of a contract: every window counts once, and those beyond the
    table are a geometric series for the best theta."""
    rng = np.random.default_rng(seed)

    def beyond(c, r, start):
        """sum over j >= 1 of the bound on start + j r packets in H + j steps."""
        return min(np.exp(x - t * start - (t * r - m)) / (1 - np.exp(m - t * r))
                   for t, (x, m) in c.moments.items() if t * r - m > 1e-6)
    for i in range(trials):
        r = 1 + i % 2
        P, sent = program(rng, 2, r + 1, 0.7 * r)
        while Module(P, sent).mean > 0.9 * r or max(sent) <= r:
            P, sent = program(rng, 2, r + 1, 0.7 * r)
        c = contract(P, sent, "m", 6)
        T, high, out = np.pad(c.tail, ((0, 0), (0, 200))), backlog(c, r, 60), output(c, r)
        for b in range(1, 61):
            want = sum(T[n - 1, b + n * r] for n in range(1, 7)) + beyond(c, r, b + 6 * r)
            assert np.isclose(high[b], min(want, 1), rtol=1e-6), (i, b, high[b], want)
        for n in range(1, 7):
            for k in range(1, n * r + 1):
                want = sum(T[n + m - 1, k + m * r] for m in range(7 - n)) + beyond(c, r, k + (6 - n) * r)
                assert np.isclose(out.tail[n - 1, k], min(want, 1), rtol=1e-6), (i, n, k)
    # The geometric series is an upper bound also where it hardly converges.
    exact = lambda x, m, t, r, k: (lambda s: (Decimal(x) - s - Decimal(t) * k).exp() / (1 - (-s).exp()))(
        Decimal(t) * r - Decimal(m))
    for _ in range(300):
        t, r, k = float(rng.choice(contracts.THETAS)), int(rng.integers(1, 41)), int(rng.integers(5, 60))
        m = t * r - 10.0 ** rng.uniform(-8.9, -6)
        got = contracts._long(Contract(5, np.ones((5, 2)), {t: (3.0, m)}, frozenset()), r, np.array([k]))[0]
        assert not np.isfinite(got) or Decimal(got) >= exact(3.0, m, t, r, k), (t, r, m)


def test_common_source_written_out(seed=0):
    """The rule for streams with a common source, for the table and for the moments."""
    rng, H = np.random.default_rng(seed), 6
    a, b = (contract(*program(rng, 3, most, 0.4), "m", H) for most in (1, 2))
    c = join(a, b)
    for n in range(H):
        T, S = (np.append(x.tail[n], np.zeros(40)) for x in (a, b))
        for k in range(1, (n + 1) * c.most + 3):
            want = min(min(T[i] + S[k + 1 - i] for i in range(k + 2)), 1.0)
            assert np.isclose(c.tail[n, k] if k < c.tail.shape[1] else 0.0, want, rtol=1e-9), (n, k)
    # Twice the same coin per step. Hoelder's inequality is exact for u = v = 2 t, and no bound may be smaller.
    for thetas in (contracts.THETAS, (1.0, 2 * (1 - 0.9e-12), 2.0)):
        coin = contract(np.full((2, 2), 0.5), [0, 1], "m", H, thetas)
        twice, some = join(coin, coin).moments, 0
        for t, (x, m) in twice.items():
            true = np.log1p(np.expm1(2 * t) / 2)
            assert m >= true * (1 - 1e-15) and x >= H * true * (1 - 1e-15), (t, m - true)
            some += m <= true * 1.001
        assert some


def test_waits_written_out(seed=0, trials=4, most=20):
    """Other streams join at the second link, or at the first."""
    rng, small = np.random.default_rng(seed), 0
    for i in range(trials):
        d = contract(*program(rng, 2, 1 + i % 2, 0.08 + 0.3 * (i % 2)), "other", 60)
        c, count = contract(*program(rng, 3, 2 - i % 2, 0.08), "own", 60), 3 - 2 * (i % 2)
        late = np.sort(rng.random(most + 1))[::-1] * 0.01
        first = copies(c, count, "own")
        if i % 2:                                                  # packets of the group may wait for the others
            a, b = backlog(join(first, d), 2, 60), backlog(output(join(first, d), 2), 1, 60)
            path = [([d], 2), ([], 1)]
        else:
            a, b = backlog(first, 2, 60), backlog(join(output(first, 2), d), 1, 60)
            path = [([], 2), ([d], 1)]
        share = [[sum(q[w * r + j] for j in range(1, brought + 1)) / (count * 0.15) for w in range(most + 1)]
                 for q, r, brought in ((a, 2, count * c.most), (b, 1, 2))]
        high = waits(Interface(c, 0.15, np.zeros(1), late), count, "own", path)
        for w in range(most + 1):
            want = min(late[u] + share[0][v] + share[1][w - u - v] for u in range(w + 1) for v in range(w - u + 1))
            assert np.isclose(high[w], min(want, 1), rtol=1e-6), (w, high[w], want)
        small += high[-1] < 0.5
    assert small


def test_waits_with_a_common_source(seed=0, p=0.05):
    """One module sends a packet on both outputs with chance p, and the two streams share a link. If the packet of the
    other output goes first, every packet waits."""
    P, none = np.array([[1 - p, p]] * 2), np.zeros(2)
    own, other = interface(P, "m", [0, 0], [0, 1], none, 20, 100), contract(P, [0, 1], "m", 100)
    named = copies(other, 1, "switch")
    assert waits(own, 1, "switch", [([named], 1)])[0] == 1.0 > waits(own, 1, "another", [([named], 1)])[0]
    refused(lambda: waits(own, 1, "switch", [([other], 1)]))       # it does not say which module it is


def test_random_paths(seed=0, trials=10):
    """Two links in a row, and what a link with little space loses."""
    rng, worst = np.random.default_rng(seed), 1.0
    for _ in range(trials):
        most, rate = int(rng.integers(1, 3)), int(rng.integers(1, 3))
        count = int(rng.integers(rate // most + 1, 4))
        first = program(rng, int(rng.integers(2, 4)), most, rng.uniform(0.3, 0.6) * rate / count)
        extra = program(rng, 2, int(rng.integers(1, 3)), rng.uniform(0.1, 0.4))
        caps, next_rate = (24, 24), int(rng.integers(1, rate + 2))
        a, b = contract(*first, "a", 200), contract(*extra, "b", 200)
        into = copies(a, count, "first")
        true = exact([[first] * count, [extra]], [rate, next_rate], [1, -1], caps)
        if true[0][-1] > 1e-9 or true[1][-1] > 1e-9:
            continue                                               # too much traffic to list
        worst = max(worst, above("first", backlog(into, rate), true[0], 24))
        worst = max(worst, above("second", backlog(join(output(into, rate), b), next_rate), true[1], 24))
        for room in (1, 3):
            P, sent = sp.identity(1, format="csr"), np.zeros(1, int)
            for _ in range(count):
                P, sent = sp.kron(P, first[0], format="csr"), (sent[:, None] + first[1][None]).ravel()
            assert lost(into, rate, room) >= loss(P, sent, rate, room) * LOOSE, room
    print(f"  largest ratio to the exact chance, for chances from 0.1 to 1e-6: {worst:.2f}")
    assert worst < 60


def loss(P, sent, rate: int, room: int) -> float:
    """Packets lost per step at a link that keeps at most `room`, exactly."""
    P, n = P.tocsr(), len(sent)
    law, T = np.full((n, room + 1), 1 / n / (room + 1)), P.T.tocsr()
    held = np.arange(room + 1)[None] + sent[:, None] - rate
    to = np.clip(held, 0, room) + (room + 1) * np.arange(n)[:, None]
    for _ in range(4000):
        moved = T @ law
        law = np.bincount(to.ravel(), moved.ravel(), n * (room + 1)).reshape(n, -1)
    return float((T @ law * np.maximum(held - room, 0)).sum())


def test_two_first_links_and_three_in_a_row(seed=0, trials=5):
    rng, worst = np.random.default_rng(100 + seed), 1.0
    for _ in range(trials):
        ps = [program(rng, 2, int(rng.integers(1, 3)), rng.uniform(0.1, 0.2)) for _ in range(4)]
        c = [contract(*p, f"m{i}", 150) for i, p in enumerate(ps)]
        true = exact([ps[:2], ps[2:], []], [1, 1, 1], [2, 2, -1], (9, 9, 14))[2]
        both = join(output(join(*c[:2]), 1), output(join(*c[2:]), 1))
        worst = max(worst, above("two first links", backlog(both, 1), true, 14, 1e-7))
        true = exact([ps[:2], [ps[2]], [ps[3]]], [2, 2, 2], [1, 2, -1], (12, 10, 14))[2]
        end = join(output(join(output(join(*c[:2]), 2), c[2]), 2), c[3])
        worst = max(worst, above("three in a row", backlog(end, 2), true, 14, 1e-7))
    print(f"  largest ratio to the exact chance: {worst:.2f}")


def two_outputs(rng, states: int, load: float):
    """A module that sends on two outputs at once, more often than two modules would."""
    P, a = program(rng, states, 1, load)
    return P, np.column_stack([a, np.where(rng.random(states) < 0.8, a, 1 - a)])


def test_streams_that_meet_again(seed=0, trials=8):
    """Two outputs of the same modules pass a link each and meet again. The bounds hold, and those for
    independent streams do not."""
    rng, worst, wrong, seen_all = np.random.default_rng(seed), 1.0, 0, 0
    for i in range(trials):
        count = 1 + i % 2
        P, sent = two_outputs(rng, 3, 0.18 / count ** 2)
        outs = [contract(P, sent[:, j], "m", 150) for j in (0, 1)]
        streams = [output(copies(c, count, "switch"), 1) for c in outs]
        assert streams[0].sources == streams[1].sources == {f"switch[{k}].m" for k in range(count)}
        Q = np.kron(P, P) if count == 2 else P
        s = (sent[:, None] + sent[None]).reshape(-1, 2) if count == 2 else sent
        mean = np.linalg.matrix_power(Q, 4096)[0] @ s
        for end in (1, 2):
            into = np.column_stack([s, np.zeros(len(s), int)])
            if mean.max() > 0.7 or mean.sum() > 0.8 * end:
                continue
            true = solve(sp.csr_matrix(Q), into, [1, 1, end], [2, 2, -1], (16, 16, 24))[2]
            if true[-1] > 1e-6:
                continue
            high, seen_all = backlog(join(*streams), end), seen_all + 1
            worst = max(worst, above("meet again", high, true, 24, 1e-7))
            free = backlog(join(streams[0], streams[1].of("other")), end)
            seen = np.flatnonzero(true[:12] > 1e-7)
            wrong += bool((free[seen] < true[seen] * 0.999).any())
    # The simplest case: one packet on both outputs with chance 1/2
    coin = contract(np.full((2, 2), 0.5), [0, 1], "m", 3)
    assert join(coin, coin).tail[0, 2] >= 0.5 > join(coin, coin.of("other")).tail[0, 2]
    print(f"  largest ratio {worst:.1f}; bounds for independent streams below the truth in {wrong} of {seen_all} cases")
    assert seen_all and wrong


def test_programs_with_a_period(seed=0, trials=6):
    rng, worst = np.random.default_rng(seed), 1.0
    for _ in range(trials):
        ps = [cycle(rng, int(rng.integers(2, 4)), 2)[:2] for _ in range(3)]
        rate = max(1, int(np.ceil(sum(s.mean() for _, s in ps) + 0.3)))
        into = join(*(contract(*p, f"m{i}", 200) for i, p in enumerate(ps)))
        if rate >= 3:
            continue
        # The chain of the network has one class for every way the periods can be shifted. `solve` starts from
        # all of them alike, and every class alone must meet the bound as well.
        true = exact([ps], [rate], [-1], (20,))[0]
        if true[-1] < 1e-9:
            worst = max(worst, above("period", backlog(into, rate), true, 20))
    even = contract(np.array([[0, 1.0], [1, 0]]), [1, 0], "m", 40)
    assert backlog(copies(even, 4, "m"), 2)[2] >= 1 / 8 * LOOSE       # all four start in the same step
    assert backlog(copies(even, 4, "m"), 4)[1] == 0.0
    print(f"  largest ratio to the exact chance: {worst:.1f}")


def test_waits(seed=0, trials=2, count=2):
    """The share of packets that wait more than w steps, on a path of two links."""
    rng = np.random.default_rng(seed)
    for _ in range(trials):
        own, extra = scheduler(rng, 0.3, 4, 1), program(rng, 2, 1, 0.25)
        true = exact_waits(own, count, [], 1, [extra], 1, (10, 8), 14)[2]
        I = interface(own[0], "own", own[1], own[2], np.zeros(len(own[1])), 14, 150)
        high = waits(I, count, "own", [([], 1), ([contract(*extra, "extra", 150)], 1)])
        above("wait", high, np.asarray(true), 14, 1e-6)


def test_replacement(seed=0, trials=6):
    """One proof for an interface holds for the programs that have it."""
    rng = np.random.default_rng(seed)
    for _ in range(trials):
        ps = [program(rng, 3, 1, rng.uniform(0.15, 0.3)) for _ in range(3)]
        cs = [contract(*p, "m", 150) for p in ps]
        whole = (cs[0] | cs[1] | cs[2]).loosened()
        assert all(c <= whole for c in cs) and not whole <= cs[0]
        high = backlog(output(copies(whole, 2, "m"), 1), 1), backlog(copies(whole, 2, "m"), 1)
        true = exact([[ps[int(rng.integers(3))], ps[int(rng.integers(3))]]], [1], [-1], (24,))[0]
        above("replaced", high[1], true, 24)
        assert high[0][1] == 0.0                                   # the next link is as fast


def test_smaller_contracts_only():
    a = contract(np.full((2, 2), 0.5), [0, 1], "m", 20)
    more = contract(np.array([[0.4, 0.6], [0.4, 0.6]]), [0, 1], "m", 20)
    wide = contract(np.full((2, 2), 0.5), [0, 2], "m", 20)
    other = contract(np.full((2, 2), 0.5), [0, 1], "m", 21)
    assert a <= more and a <= wide and not more <= a and not wide <= a and not a <= other
    changed = Contract(a.horizon, a.tail * np.where(np.arange(a.tail.shape[1]) == 2, 1.01, 1.0), a.moments, a.sources)
    longer = Contract(a.horizon, a.tail, {t: (x, m + 1e-9) for t, (x, m) in a.moments.items()}, a.sources)
    assert a <= changed and a <= longer and not changed <= a and not longer <= a
    refused(lambda: join(a, other.of("n")))
    refused(lambda: a | other)
    long, short = (contract(np.full((2, 2), 0.5), [0, 1], "m", H) for H in (500, 495))
    assert long.tail.shape[0] == short.tail.shape[0]               # the tables alone do not show it
    assert not short <= long
    refused(lambda: long | short)
    # Every part of the moments counts, and a stream may not have further sources.
    t = min(a.moments)
    start = replace(a, moments=a.moments | {t: (a.moments[t][0] + 1e-6, a.moments[t][1])})
    fewer = replace(a, moments={u: v for u, v in a.moments.items() if u != t})
    assert a <= start and not start <= a and a <= fewer and not fewer <= a
    both = a.of("m", "shared")
    assert a <= both and not both <= a and both <= both | a and both <= a | both and (a | both).sources == both.sources
    # Names of copies cannot meet by accident.
    assert not copies(a, 12, "a").sources & copies(a, 2, "a1").sources


def refused(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError("not refused")


def test_interfaces(seed=0):
    """What an interface says about a program, its order, and interfaces for several programs."""
    rng = np.random.default_rng(seed)
    P, queue, sent = scheduler(rng, 0.3, 4, 1)[:3]
    P, sent, n = np.asarray(sp.csr_matrix(P).todense()), np.asarray(sent), len(sent)
    pi = np.linalg.lstsq(np.vstack([P.T - np.eye(n), np.ones(n)]), np.append(np.zeros(n), 1), rcond=None)[0]
    losses = rng.random((2, n)) * 0.01
    I = interface(P, "m", queue, sent, losses, 14, 60)
    assert pi @ sent * (1 - 1e-7) <= I.sent <= pi @ sent * (1 + 1e-12)
    assert (losses @ pi * (1 - 1e-12) <= I.lost).all() and (I.lost <= losses @ pi * (1 + 1e-7)).all()
    worse = [replace(I, sent=I.sent * 0.99), replace(I, lost=I.lost * [1.01, 1]), replace(I, lost=I.lost * [1, 1.01]),
             replace(I, waits=np.minimum(I.waits + 1e-6, 1)), replace(I, sends=I.sends.loosened()), I.loosened()]
    for i, J in enumerate(worse):
        assert I <= J and not J <= I, i
        for K in worse[:i]:
            whole = J | K
            assert J <= whole and K <= whole and whole <= K | J and (J <= K or not whole <= K), i
    assert I <= I and not I <= replace(I, lost=I.lost[:1])
    refused(lambda: I | replace(I, lost=I.lost[:1]))
    # A module that hardly ever sends
    rare = interface(np.array([[0.999, 0.001]] * 2), "m", [0, 0], [0, 1], [0, 0], 20, 60)
    loose = rare.loosened()
    assert 0 < loose.sent < rare.sent and rare <= loose
    assert (waits(loose, 4, "m", [([], 1)]) >= waits(rare, 4, "m", [([], 1)])).all()
    refused(lambda: waits(replace(rare, sent=0.0), 4, "m", [([], 1)]))


def test_lean():
    """The rules are proved, with the usual axioms only."""
    lean = Path.home() / ".elan" / "bin" / "lean"
    with tempfile.TemporaryDirectory() as d:
        for name in ("Observation", "Network", "Contracts"):
            r = subprocess.run([str(lean), "-o", f"{d}/{name}.olean", f"{name}.lean"], cwd=ROOT / "lean",
                               env={"LEAN_PATH": d, "HOME": str(Path.home()), "PATH": "/usr/bin:/bin"},
                               capture_output=True, text=True)
            assert r.returncode == 0 and "sorry" not in r.stdout, r.stdout[:2000]
    uses = [x.split("axioms: ")[1] for x in r.stdout.splitlines() if "axioms: " in x]
    assert len(uses) == 3 and set(uses) == {"[propext, Classical.choice, Quot.sound]"}, r.stdout


if __name__ == "__main__":
    tests = {k: v for k, v in globals().items() if k.startswith("test_")}
    if len(sys.argv) > 1:
        tests[sys.argv[1]](*map(int, sys.argv[2:]))
    else:
        for name, test in tests.items():
            print(name, flush=True)
            test()
        print("all tests passed")
