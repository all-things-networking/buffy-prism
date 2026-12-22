"""Tests of proofs for networks (src/certsyn/compose.py). Run with BUFFYC set:
python tests/test_compose.py"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "certsyn")]

from certsyn.analysis import stationary  # noqa: E402
from certsyn.compose import Link, Module, least, least_lost  # noqa: E402
from certsyn.model import build  # noqa: E402
from loss_check import arrivals, between  # noqa: E402

MODEL = ROOT / "experiments" / "certsyn" / "models" / "edge.buffy"


def edge(condition: str, size: int, calm: bool = False) -> tuple[Module, object]:
    text = MODEL.read_text().replace("??SEE", condition).replace("B = 40", f"B = {size}")
    if calm:
        text = text.replace("bernoulli(0.8) : bernoulli(0.2)", "bernoulli(0.6) : bernoulli(0.1)")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "edge.buffy"
        p.write_text(text)
        k = build(p)
    return Module(k.P, k.var("edge_sent")), k


def tails(modules, rate, cap):
    """P(q >= b) for every b, from the product chain with a link queue of `cap` packets."""
    P, d = sp.identity(1, format="csr"), np.zeros(1, int)
    for m in modules:
        P, d = sp.kron(P, m.P, format="csr"), (d[:, None] + m.sent).ravel()
    x, T = np.zeros((cap + 1, len(d))), P.T.tocsr()
    x[0] = 1 / len(d)
    to = [np.clip(np.arange(cap + 1) + D - rate, 0, cap) for D in range(d.max() + 1)]
    for _ in range(20_000):
        y, new = (T @ x.T).T, np.zeros_like(x)
        for D, t in enumerate(to):
            np.add.at(new, t, y * (d == D))
        done, x = np.abs(new - x).sum() < 1e-13, new
        if done:
            break
    return x.sum(axis=1)[::-1].cumsum()[::-1]


def test_stationary_distribution_is_bounded_entry_by_entry():
    for condition in ("true", "backlog-p(ib0) >= 6 || backlog-p(ib1) < 6"):
        m, k = edge(condition, 40)
        x = np.bincount(m.part, stationary(k.P)[0])
        big = x > 1e-10
        print(f"  {k.n} states, {m.n} after merging")
        assert (m.pi[big] >= x[big] * (1 - 1e-6)).all() and m.pi.sum() < 1 + 1e-6


def test_windows_by_enumeration():
    m, _ = edge("backlog-p(ib1) == 0", 1)
    P, f = m.P.toarray(), m.windows(4)
    want = {}
    paths = {(s,): m.pi[s] for s in range(m.n)}
    for n in range(4):
        for path, p in paths.items():
            sent = [m.sent[s] for s in path]
            key = n, sent[0], sum(sent)
            want[key] = want.get(key, 0) + p
        paths = {(*path, s): p * P[path[-1], s] for path, p in paths.items()
                 for s in np.flatnonzero(P[path[-1]])}
    for (n, j, k), p in want.items():
        assert abs(f[n, j, k] - p) < 1e-12
    assert abs(f.sum() - sum(want.values())) < 1e-10


def test_bounds_hold_on_the_product_chain():
    first, _ = edge("true", 2)
    last, _ = edge("backlog-p(ib1) == 0", 2)
    source = Module(np.array([[0.7, 0.3], [0.2, 0.8]]), [0, 1])
    double = Module(np.array([[0.9, 0.1], [0.8, 0.2]]), [0, 2])
    for modules, rate in (([first] * 3, 2), ([first, last, source], 2), ([double, last], 1)):
        groups = [(m, modules.count(m)) for m in dict.fromkeys(modules)]
        exact = tails(modules, rate, 400 if rate == 1 else 80)
        for horizon in (15, 250):
            link = Link(groups, rate, most=40, horizon=horizon)
            print(f"  rate {rate}, windows up to {horizon}: " + ", ".join(
                f"b {b}: {link.low[b] / exact[b]:.2f} to {link.high[b] / exact[b]:.2f}"
                for b in (1, 4, 16, 32)) + f" times the exact {exact[1]:.1e} to {exact[32]:.1e}")
            assert (link.low[1:33] <= exact[1:33] * (1 + 1e-6)).all()
            assert (link.high[1:33] >= exact[1:33] * (1 - 1e-6)).all()
        assert (link.high[1:33] < 2 * exact[1:33]).all()


def test_whole_network_in_buffy():
    """Buffy compiles two programs and the link as one chain. A packet enters the link's buffers
    at the end of a step, so they hold q and the last step's arrivals."""
    k = build(MODEL.parent / "edge_network.buffy")
    x, held = stationary(k.P)[0], k.var("l_in0") + k.var("l_in1")
    m, _ = edge("true", 1)
    link = Link([(m, 2)], 1, most=20)
    exact = tails([m, m], 1, 80)
    for b in (1, 2, 4, 8, 12):
        net = x[held >= b + 1].sum()
        assert abs(net - exact[b]) < 1e-9 and link.low[b] < net < link.high[b] < 1.6 * net


def test_program_with_a_register():
    """A scheduler that counts its sends in a row, in small, against the exact product chain."""
    text = (MODEL.parent / "edge_pace.buffy").read_text().replace("const B = 40;", "const B = 6;")
    text = text.replace("const R = 1;", "const R = 2;").replace(
        "(??SEND)", "(backlog-p(ib0) >= 2 * reg + 1)").replace(
        "??REMEMBER", "reg = sent == 1 ? (reg < R ? reg + 1 : R) : 0;")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "pace.buffy"
        path.write_text(text)
        k = build(path)
    m = Module(k.P, k.var("edge_sent"))
    exact, link = tails([m, m], 1, 60), Link([(m, 2)], 1, most=20)
    print(f"  {k.n} states, {m.n} after merging, " + ", ".join(
        f"b {b}: {link.low[b] / exact[b]:.2f} to {link.high[b] / exact[b]:.2f}" for b in (1, 4, 12))
        + " times the exact chance")
    assert m.n < k.n / 2
    assert (link.low[1:15] <= exact[1:15]).all() and (link.high[1:15] >= exact[1:15]).all()
    assert (link.high[1:15] < 2 * exact[1:15]).all()


def test_no_program_needs_less_than_the_lower_bound():
    """`least` against the binomial tail, and against the buffers that programs are proved to need."""
    from math import comb
    p, n, rate = 0.5 * (1 - 1e-5), 16, 10
    tail = [sum(comb(n, m) * p ** m * (1 - p) ** (n - m) for m in range(rate + b, n + 1))
            for b in range(1, n - rate + 2)]
    b = least([p] * n, rate, 1e-6)
    assert b == 7 and tail[b - 2] > 1e-6 >= tail[b - 1]
    for condition in ("true", "backlog-p(ib0) >= 6 || backlog-p(ib1) < 6"):
        m, _ = edge(condition, 40)
        sends = float(m.pi @ (m.sent > 0)) * (1 - 1e-6)
        for n, rate in ((4, 3), (8, 5), (8, 6)):
            link = Link([(m, n)], rate, most=60)
            low = least([sends] * n, rate, 1e-4)
            print(f"  {n} switches, rate {rate}: every program at least {low}, this one at least "
                  f"{link.needed(1e-4)}, enough {link.buffer(1e-4)}")
            assert low <= link.buffer(1e-4)


def refused(kind, make) -> bool:
    try:
        make()
    except kind as e:
        print(f"  refused: {e}")
        return True
    return False


def test_programs_with_a_clock_are_refused():
    """Programs that share a clock are not independent in the long run: four that send in the same
    steps overload a link that they would hardly fill at independent times."""
    P = np.array([[0, 0, 1], [0, 0, 1], [0.6, 0.4, 0]])
    assert refused(ValueError, lambda: Module(P, [1, 0, 0]))
    assert Module(0.999 * P + 0.001 * np.eye(3), [1, 0, 0]).n == 3
    clocked = Module(P, [1, 0, 0], [1, 1, 0])
    assert refused(ValueError, lambda: Link([(clocked, 2)], 2))
    both = [Link([(clocked, 2, 0), (clocked, 2, z)], 3, most=5) for z in (0, 1)]
    assert abs(both[0].high[1] - 0.6 ** 4 / 2) < 1e-6 and both[1].high[1] < 1e-6


def test_losses_at_the_link():
    """Links with little space against the exact chain of two switches and the link."""
    for condition in ("true", "backlog-p(ib0) >= 2 || backlog-p(ib1) < 2"):
        m, _ = edge(condition, 3, calm=True)
        link = Link([(m, 2)], 1, most=20)
        P, sent = sp.kron(m.P, m.P, format="csr").T.tocsr(), (m.sent[:, None] + m.sent).ravel()
        alone = float(m.sent @ stationary(m.P)[0])
        for room in (0, 2, 5, 10):
            x = np.full((room + 1, len(sent)), 1 / (room + 1) / len(sent))
            for _ in range(1000):
                y, x = (P @ x.T).T, np.zeros_like(x)
                for D in range(3):
                    np.add.at(x, np.clip(np.arange(room + 1) + D - 1, 0, room), y * (sent == D))
            exact = float(y[room][sent == 2].sum())       # full, and two packets for one place
            print(f"  room for {room}: {exact:.3e} lost per step, proved {link.lost(room):.3e}, with one "
                  f"or two newest steps {link.lost(room, 1):.3e}, {link.lost(room, 2):.3e}")
            low = least_lost([alone] * 2, 1, room)
            assert low <= exact <= link.lost(room) < 8 * exact
            assert room or low > 0.999999 * exact       # without room, the bound is exact
            sharp = [link.lost(room, newest) for newest in (1, 2)]
            assert exact <= sharp[1] <= sharp[0] * (1 + 1e-9) < 0.8 * link.lost(room)
            assert sharp[1] < (1.4 if room else 1 + 1e-6) * exact
            for w in (4, 9):                            # the bracket of loss_check.py
                least_, most = between(arrivals(m, 2, w), 1, room)
                assert least_ * (1 - 1e-8) <= exact <= most * (1 + 1e-8)    # pi is rounded up


def test_sharper_losses_on_random_networks():
    """`Link.lost` with conditions on the newest steps, for programs that send up to two packets and
    for several limits on the transform and on the windows, against the exact chain."""
    rng, seen = np.random.default_rng(11), 0
    while seen < 150:
        n, count = int(rng.integers(2, 5)), int(rng.integers(2, 4))
        P, sent = rng.dirichlet(np.ones(n) * 0.5, n), rng.integers(0, 3, n)
        rate = int(rng.integers(1, 2 * count))
        m = Module(P, sent)
        if float(m.pi @ m.sent) * count >= 0.9 * rate or sent.max() * count <= rate:
            continue
        Q, d = sp.identity(1, format="csr"), np.zeros(1, int)
        for _ in range(count):
            Q, d = sp.kron(Q, m.P, format="csr"), (d[:, None] + m.sent).ravel()
        link, T = Link([(m, count)], rate, most=20, horizon=int(rng.integers(3, 40))), Q.T.toarray()
        for room in (0, 1, 2, 5):
            x = np.zeros((room + 1, len(d)))
            x[0] = 1 / len(d)
            to = np.clip(np.arange(room + 1)[:, None] + d - rate, 0, room)
            over = np.maximum(np.arange(room + 1)[:, None] + d - rate - room, 0)
            for _ in range(3000):
                y = x @ T.T
                x, old = np.zeros_like(x), x
                np.add.at(x, (to, np.broadcast_to(np.arange(len(d)), to.shape)), y)
                if abs(x - old).sum() < 1e-14:
                    break
            exact = float((y * over).sum())
            for newest in (1, 2):
                most = link.lost(room, newest, 2 ** int(rng.integers(8, 16)), int(rng.integers(2, 40)))
                assert exact * (1 - 1e-9) - 1e-13 <= most <= link.lost(room) * (1 + 1e-9)
                assert room or most <= exact * (1 + 1e-6) + 1e-12
            seen += 1


def test_bursts_that_overflow_in_two_steps():
    """A program with a clock sends 340 packets in each of 6 slots and 360 in each of the next 6. For
    large tilts, two steps are out of the range of the numbers."""
    m = Module(np.roll(np.eye(12), 1, axis=1), np.repeat([340, 360], 6), np.arange(12))
    q, held = np.zeros(4, int), []                          # room for 45, 50 and 200 packets, and no limit
    room, lost = np.array([45, 50, 200, 10**6]), np.zeros(4)
    for t in range(240):
        q = np.maximum(q + (340 if t % 12 < 6 else 360) - 351, 0)
        lost += np.maximum(q - room, 0) * (t >= 120) / 120
        q = np.minimum(q, room)
        held += [q[3]] * (t >= 120)
    for horizon in (2, 5):
        link = Link([(m, 1, 0)], 351, most=60, horizon=horizon)
        assert all(link.high[b] >= np.mean(np.array(held) >= b) for b in range(61))
        for K, true in zip(room[:2], lost):
            assert min(link.lost(K), link.lost(K, 2)) >= true > 0


def test_many_tiny_probabilities():
    """3,000 moves of probability 5e-17 are lost in a sum with a large one, one at a time."""
    tiny, k = 5e-17, 3000
    P = sp.lil_matrix((k + 2, k + 2))
    P[:, 0], P[0, 1] = 1.0, 0.0
    big = 1 - k * tiny
    P[0, 0], P[0, 1], P[0, 2:] = big / 2, big / 2, tiny
    m = Module(P.tocsr(), np.r_[0, np.ones(k + 1, int)])
    assert m.slip > k * np.finfo(float).eps
    assert m.pi[m.sent == 1].sum() >= (big / 2 + k * tiny) / (1 + big / 2 + k * tiny)


def test_losing_packets_at_the_switches_does_not_help():
    """The bound on the loss of the whole network is smallest if the switches lose nothing."""
    rng = np.random.default_rng(2)
    for n, rate, room in ((8, 5, 2), (16, 10, 4), (16, 10, 5), (32, 20, 5), (32, 20, 6)):
        least_ = least_lost([0.5] * n, rate, room) / (n / 2)
        for size in (1e-5, 1e-3, 1e-1, 1):
            x = rng.random(n) * (rng.random(n) < rng.random()) * size
            assert x.mean() + least_lost(0.5 * (1 - x), rate, room) / (n / 2) >= least_


def test_programs_with_two_futures_are_refused():
    """A program that ends in one of two sets of states has no single long-run rate."""
    rng = np.random.default_rng(5)
    for _ in range(100):
        a, b = rng.integers(1, 4, 2)
        P = np.zeros((a + b + 1, a + b + 1))
        P[:a, :a], P[a:-1, a:-1] = rng.dirichlet(np.ones(a), a), rng.dirichlet(np.ones(b), b)
        P[-1] = rng.dirichlet(np.ones(a + b + 1))
        sent = np.r_[np.zeros(a, int), np.ones(b, int), 0]
        assert refused(ValueError, lambda: Module(P, sent))


def test_extreme_programs():
    always = Module([[1.0]], [1])
    link = Link([(always, 3)], 4, most=5)
    assert link.high[1] < 1e-9 and always.n == 1
    m = Module(*cycle(200, 100, 20))                   # exp(10 * 100) is out of range
    assert refused(OverflowError, lambda: m.growth(1.0))
    assert Link([(m, 1)], 18, most=5, horizon=10).high[1] >= 100 / 200.5


def test_programs_that_share_a_clock():
    """Two programs that may send in one of three slots, or when their queue is long, against the
    exact product chain from the same slots."""
    text = (MODEL.parent / "edge_pace.buffy").read_text().replace("const B = 40;", "const B = 4;")
    text = text.replace("const R = 1;", "const R = 2;").replace(
        "(??SEND)", "(reg != 1 || backlog-p(ib0) >= 3)").replace(
        "??REMEMBER", "reg = reg < R ? reg + 1 : 0;").replace(
        "bernoulli(0.8) : bernoulli(0.2)", "bernoulli(0.6) : bernoulli(0.1)")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "clock.buffy"
        path.write_text(text)
        k = build(path)
    assert refused(ValueError, lambda: Module(k.P, k.var("edge_sent")))
    m = Module(k.P, k.var("edge_sent"), k.var("edge_reg"))
    P, sent = sp.kron(m.P, m.P, format="csr").T.tocsr(), (m.sent[:, None] + m.sent).ravel()
    for ahead in (0, 1, 2):
        x = np.zeros((61, len(sent)))
        x[0] = ((m.clock[:, None] == 0) & (m.clock == ahead)).ravel()
        x /= x.sum()
        mean = np.zeros(61)
        for step in range(1500):
            y, x = (P @ x.T).T, np.zeros_like(x)
            for D in range(3):
                np.add.at(x, np.clip(np.arange(61) + D - 1, 0, 60), y * (sent == D))
            mean += x.sum(axis=1) * (step >= 1497) / 3
        exact = mean[::-1].cumsum()[::-1]
        link = Link([(m, 1, 0), (m, 1, ahead)], 1, most=20)
        print(f"  {ahead} ahead: " + ", ".join(
            f"b {b}: {exact[b]:.2e} within {link.low[b]:.2e} to {link.high[b]:.2e}" for b in (1, 4)))
        assert (link.low[1:15] <= exact[1:15] * (1 + 1e-6)).all()
        assert (link.high[1:15] >= exact[1:15] * (1 - 1e-6)).all()
        assert (link.high[1:15] < 3 * exact[1:15]).all()


def cycle(length: int, busy: int, packets: int) -> tuple[np.ndarray, np.ndarray]:
    """Send `packets` in each of `busy` steps of a cycle, which sometimes takes one step more."""
    P, sent = np.zeros((length + 1, length + 1)), np.zeros(length + 1, int)
    P[np.arange(length - 1), np.arange(1, length)] = 1
    P[length - 1, [0, length]] = 0.5
    P[length, 0] = 1
    sent[:busy] = packets
    return P, sent


def test_short_horizons_and_long_bursts():
    m = Module(*cycle(60, 10, 12))
    q = np.append(4 * np.arange(1, 11), [32, 24, 16, 8])      # the queue empties in every cycle
    exact = np.array([1.0] + [(q >= b).sum() / 60.5 for b in range(1, 61)])
    for horizon in (1, 5, 10, 80):
        link = Link([(m, 1)], 8, most=60, horizon=horizon)
        assert (link.high[1:41] >= exact[1:41] * (1 - 1e-9)).all()
        assert (link.low[1:41] <= exact[1:41] * (1 + 1e-9)).all()


def test_rare_packets():
    """Large tilts and windows stay within the range of the numbers."""
    m = Module([[0.999, 0.001], [0.999, 0.001]], [0, 10])
    link, exact = Link([(m, 1)], 5, most=20), tails([m], 5, 400)
    assert (link.low[1:] <= exact[1:21] * (1 + 1e-9)).all()
    assert (link.high[1:] >= exact[1:21] * (1 - 1e-9)).all() and link.buffer(0.5) == 1
    # A state that differs from another one only by a tiny chance of a burst is not merged with it.
    m = Module([[0.5, 0.5, 0], [0.5, 0.5 - 5e-14, 5e-14], [0.5, 0.5, 0]], [0, 0, 2])
    assert m.n == 3 and Link([(m, 1)], 1, most=5, horizon=60).high[1] >= 2.5e-14


def test_queue_recursion_by_simulation():
    """Three copies of the program and the link, by hand, against the bound."""
    rng, runs, steps = np.random.default_rng(0), 4000, 3000
    q, on, link, over = np.zeros((2, runs, 3), int), np.zeros((runs, 3), bool), np.zeros(runs, int), 0
    for t in range(steps):
        on = rng.random(on.shape) < np.where(on, 0.8, 0.2)
        r = rng.random(on.shape)
        q[0] += np.where(on, (r < 0.6).astype(int) + (r < 0.3), r < 0.1)
        q[1] += rng.random(on.shape) < 0.35
        q = np.minimum(q, 40)
        sent = q[0] > 0
        q[0] -= sent
        q[1] -= ~sent & (q[1] > 0)
        link = np.maximum(link + sent.sum(axis=1) - 2, 0)
        if t >= 500:
            over += np.array([(link >= b).sum() for b in (5, 10, 15)])
    link = Link([(edge("true", 40)[0], 3)], 2, most=20)
    for b, x in zip((5, 10, 15), over / runs / (steps - 500)):
        print(f"  b {b}: simulated {x:.3e}, proved {link.low[b]:.3e} to {link.high[b]:.3e}")
        assert link.low[b] < x < link.high[b] < 1.5 * x


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name, flush=True)
