"""Tests of proofs for links along paths (`Upstream` in src/certsyn/compose.py). With no arguments:
python tests/test_path.py    One test, with a seed for the random ones: python tests/test_path.py NAME SEED"""

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from certsyn.compose import Link, Module, Upstream  # noqa: E402


def exact(groups, rates, to, caps):
    """The long-run law of what every link holds, from the chain of the whole network. `groups[l]` are
    the programs (P, sent) that feed link l, and `to[l]` is the link it feeds, a later one, or -1."""
    P, sent = sp.identity(1, format="csr"), np.zeros((1, len(rates)), int)
    for l, group in enumerate(groups):
        for Q, d in group:
            add = np.zeros((len(d), len(rates)), int)
            add[:, l] = d
            P, sent = sp.kron(P, Q, format="csr"), (sent[:, None] + add[None]).reshape(-1, len(rates))
    return solve(P, sent, rates, to, caps)


def solve(P, sent, rates, to, caps):
    """The same for one chain, which sends sent[s, l] packets to link l in the step that leads to state s."""
    grid = np.indices([c + 1 for c in caps]).reshape(len(caps), -1)
    n, G, E = len(sent), grid.shape[1], P.tocoo()
    rows, cols, values = [], [], []
    for target in range(n):                                        # all moves of the programs into `target`
        into = sent[target][:, None] + np.zeros_like(grid)
        new = np.zeros_like(grid)
        for l, r in enumerate(rates):
            y = grid[l] + into[l]
            out = np.minimum(y, r)
            new[l] = np.minimum(y - out, caps[l])
            if to[l] >= 0:
                into[to[l]] += out
        place = np.ravel_multi_index(new, [c + 1 for c in caps])
        for e in np.flatnonzero(E.col == target):
            rows.append(E.row[e] * G + np.arange(G)), cols.append(target * G + place)
            values.append(np.full(G, E.data[e]))
    T = sp.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), (n * G,) * 2).T.tocsr()
    x = np.zeros(n * G)
    x[::G] = 1 / n
    for i in range(20_000):
        y = T @ x
        if i % 50 == 0 and abs(y - x).sum() < 1e-13:
            break
        x = y
    law = x.reshape(n, *[c + 1 for c in caps])
    laws = [law.sum(axis=tuple(i for i in range(law.ndim) if i != l + 1)) for l in range(len(caps))]
    return [v[::-1].cumsum()[::-1] for v in laws]


def program(rng, states: int, most: int, load: float):
    """A random program that sends about `load` packets per step."""
    P = rng.random((states, states)) ** 3 + 0.02
    P = 0.5 * P / P.sum(axis=1, keepdims=True) + 0.5 * np.eye(states)
    sent = rng.integers(1, most + 1, states)
    sent[0] = 0
    P[:, 0] += 0.02
    for _ in range(200):
        P /= P.sum(axis=1, keepdims=True)
        pi = np.linalg.matrix_power(P, 4000)[0]
        if pi @ sent <= load:
            break
        P[:, 0] *= 1.1
    return P, sent


def compare(name, high, true, cap) -> float:
    """No bound is below the truth. Near its limit the listed queue is cut short."""
    seen = np.flatnonzero(true[:cap - 4] > 1e-10)
    assert (high[seen] >= true[seen] * (1 - 1e-7)).all(), (name, high[seen], true[seen])
    rare = [b for b in seen if b and 1e-6 < true[b] < 0.1]
    return max((high[b] / true[b] for b in rare), default=1.0)


def test_random_paths(seed=0, trials=12):
    rng, worst = np.random.default_rng(seed), {0: 1.0, 1: 1.0, 2: 1.0}
    for _ in range(trials):
        most, rate = int(rng.integers(1, 3)), int(rng.integers(1, 3))
        count = int(rng.integers(rate // most + 1, 4))
        first = program(rng, int(rng.integers(2, 4)), most, rng.uniform(0.3, 0.6) * rate / count)
        extra = program(rng, 2, int(rng.integers(1, 3)), rng.uniform(0.1, 0.4))
        caps, next_rate = (24, 24), int(rng.integers(1, rate + 2))
        a, b = Module(*first), Module(*extra)
        if not (count * a.mean < 0.65 * rate and count * a.mean + b.mean < 0.65 * next_rate):
            continue
        true = exact([[first] * count, [extra]], [rate, next_rate], [1, -1], caps)[1]
        for newest in worst:
            link = Link([(Upstream([(a, count)], rate, newest), 1), (b, 1)], next_rate, 40, horizon=240 if newest == 1 else 60)
            worst[newest] = max(worst[newest], compare("path", link.high, true, caps[1]))
    print(f"  largest ratio to the exact chance, for chances from 0.1 to 1e-6: {worst[1]:.2f}")
    assert worst[1] < 15


def test_different_programs_and_two_first_links(seed=0, trials=6):
    rng, worst = np.random.default_rng(100 + seed), 1.0
    for _ in range(trials):
        ps = [program(rng, 2, int(rng.integers(1, 3)), rng.uniform(0.15, 0.3)) for _ in range(4)]
        m = [Module(*p) for p in ps]
        true = exact([ps[:2], ps[2:], []], [1, 1, 1], [2, 2, -1], (9, 9, 14))[2]
        if sum(a.mean for a in m) > 0.7:
            continue
        ups = [Upstream([(m[0], 1), (m[1], 1)], 1), Upstream([(m[2], 1), (m[3], 1)], 1)]
        link = Link([(u, 1) for u in ups], 1, 40, horizon=200)
        worst = max(worst, compare("two first links", link.high, true, 14))
    print(f"  largest ratio to the exact chance: {worst:.2f}")


def test_three_links_in_a_row(seed=0, trials=6):
    rng, worst = np.random.default_rng(200 + seed), 1.0
    for _ in range(trials):
        a, b, c = (program(rng, 2, most, load) for most, load in ((2, 0.4), (1, 0.25), (1, 0.2)))
        A, B, C = Module(*a), Module(*b), Module(*c)
        if 2 * A.mean + B.mean + C.mean > 1.6 or 2 * A.mean > 0.9:
            continue
        true = exact([[a, a], [b], [c]], [2, 2, 2], [1, 2, -1], (12, 10, 14))[2]
        second = Upstream([(Upstream([(A, 2)], 2), 1), (B, 1)], 2)
        link = Link([(second, 1), (C, 1)], 2, 40, horizon=100)
        worst = max(worst, compare("three links", link.high, true, 14))
    print(f"  largest ratio to the exact chance: {worst:.2f}")


def test_a_first_link_without_a_queue():
    """If the first link can never be full, the path is the same as a direct connection."""
    m = Module(np.array([[0.9, 0.1], [0.5, 0.5]]), np.array([0, 1]))
    path, direct = (Link([f], 1, 30, horizon=300) for f in ((Upstream([(m, 3)], 3), 1), (m, 3)))
    seen = direct.high > 1e-6
    assert seen.sum() > 5 and (abs(path.high[seen] / direct.high[seen] - 1) < 1e-3).all()


def long_windows(P, sent, count, horizon, cap=25):
    """What a link of rate 1 sends in up to `horizon` steps, from a chain that counts it, and the contract."""
    contract = Upstream([(Module(P, sent), count)], 1).windows(horizon)
    Q, d = np.ones((1, 1)), np.zeros(1, int)
    for _ in range(count):
        Q, d = np.kron(Q, P), np.add.outer(d, sent).ravel()

    def step(v):                                                   # [state, held, ...]: without and with a packet sent
        y, idle, busy = np.tensordot(Q.T, v, 1), np.zeros_like(v), np.zeros_like(v)
        for i, new in enumerate(d):
            for q in range(cap + 1):
                if q + new:
                    busy[i, min(q + new - 1, cap)] += y[i, q]
                else:
                    idle[i, 0] += y[i, q]
        return idle, busy

    v = np.zeros((len(d), cap + 1))
    v[:, 0] = np.linalg.matrix_power(Q, 30_000)[0]
    for _ in range(4000):
        v = sum(step(v))
    v = v[..., None] * np.eye(1, horizon + 2)[0]
    for n in range(1, horizon + 1):
        v, busy = step(v)
        v[..., 1:] += busy[..., :-1]
        true = v.sum(axis=(0, 1))[::-1].cumsum()[::-1][:n + 1]
        high = contract[n - 1][:, :n + 1].sum(axis=0)[::-1].cumsum()[::-1]
        seen = true > 1e-12
        assert (high[seen] >= true[seen] * (1 - 1e-7)).all(), n


def test_long_windows_of_paced_senders():
    """Senders that never send in two steps in a row."""
    long_windows(np.array([[0.97, 0.03, 0], [0.05, 0.095, 0.855], [0.05, 0.95, 0]]), np.array([0, 0, 1]), 3, 300)


def test_long_windows_of_rare_senders():
    long_windows(np.array([[0.98, 0.02], [0.98, 0.02]]), np.array([0, 1]), 2, 500, 10)


def test_overload_and_clocks_are_refused():
    p, ticks = Module([[0.1, 0.9], [0.1, 0.9]], [0, 1]), Module([[0, 1], [1, 0]], [0, 1], [0, 1])
    rare = Upstream([(Module([[0.9, 0.1], [0.9, 0.1]], [0, 1]), 2)], 1)
    for make in (lambda: Upstream([(p, 2)], 1), lambda: Upstream([(ticks, 1)], 1),
                 lambda: Link([(ticks, 1, 0), (rare, 1)], 1)):
        try:
            make()
        except ValueError:
            continue
        raise AssertionError("not refused")


if __name__ == "__main__":
    tests = {k: v for k, v in globals().items() if k.startswith("test_")}
    if len(sys.argv) > 1:
        tests[sys.argv[1]](*map(int, sys.argv[2:]))
    else:
        for name, test in tests.items():
            print(name, flush=True)
            test()
        print("all tests passed")
