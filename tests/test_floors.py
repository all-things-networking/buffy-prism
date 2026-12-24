"""Lower bounds for networks against exact answers. The modules are random chains, and the whole network is
solved as one chain that shares no code with floors.py.

    PYTHONPATH=src python tests/test_floors.py [NAME ...]"""

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src")]

from certsyn.floors import Link, Module, Network, constrained, read  # noqa: E402


def stationary(P):
    """The long-run average from state 0, for any finite chain."""
    n = len(P)
    lazy = (P + np.eye(n)) / 2                      # the same averages, without a period
    x = np.zeros(n)
    x[0] = 1
    A = np.linalg.matrix_power(lazy, 1 << 20)
    x = x @ A
    return x / x.sum()


def random_module(rng, outputs, periodic, most=1):
    """A chain and what it sends on every output in each state."""
    n = int(rng.integers(2, 4))
    P = np.roll(np.eye(n), 1, axis=1) if periodic else rng.dirichlet(np.full(n, .5), size=n) * .98 + .02 / n
    return P, rng.integers(0, most + 1, size=(n, outputs))


def exact(modules, links, starts):
    """Packets lost per step at every link, and P(it holds >= b), for links = [(rate, room, inputs)], where an
    input is (module, output) or a link's index. All modules start `starts` steps apart."""
    init = tuple(int(np.argmax(np.linalg.matrix_power(P, s)[0])) if (P.max(1) == 1).all() else 0
                 for (P, _), s in zip(modules, starts)) + (0,) * len(links)
    index, rows, lost, todo = {init: 0}, [], [], [init]
    while todo:
        s = todo.pop(0)
        ms, qs = s[:len(modules)], s[len(modules):]
        out, q2, l2 = [], [], []
        for (rate, room, takes), q in zip(links, qs):
            a = sum(out[t] if isinstance(t, int) else int(modules[t[0]][1][ms[t[0]]][t[1]]) for t in takes)
            go = min(rate, q + a)
            rest = q + a - go
            out.append(go)
            q2.append(min(rest, room))
            l2.append(rest - min(rest, room))
        row = {}
        for nxt in itertools.product(*(np.flatnonzero(P[m]) for (P, _), m in zip(modules, ms))):
            p = float(np.prod([modules[i][0][ms[i], j] for i, j in enumerate(nxt)]))
            t = tuple(int(j) for j in nxt) + tuple(q2)
            if t not in index:
                index[t] = len(index)
                todo.append(t)
            row[index[t]] = row.get(index[t], 0) + p
        rows.append(row)
        lost.append(l2)
    P = np.zeros((len(rows),) * 2)
    for i, r in enumerate(rows):
        for j, p in r.items():
            P[i, j] = p
    x = stationary(P)
    states = np.array(list(index))
    return x @ np.array(lost, float), [x @ (states[:, len(modules) + l][:, None] >= np.arange(20))
                                       for l in range(len(links))]


def random_network(rng):
    """Modules with one or two outputs, and links in a random tree. Two outputs of a module never meet."""
    n, periodic = int(rng.integers(2, 4)), rng.random() < .4
    outputs = [1 + int(rng.random() < .3) for _ in range(n)]
    most = 1 if rng.random() < .8 else 2
    mods = [random_module(rng, o, periodic, most) for o in outputs]
    ends, links = [((i, j), {i}) for i, o in enumerate(outputs) for j in range(o)], []
    for _ in range(int(rng.integers(1, 4))):
        rng.shuffle(ends)
        take, seen, rest = [], set(), []
        for e, src in ends:
            if not seen & src and (not take or rng.random() < .7):
                take.append(e)
                seen |= src
            else:
                rest.append((e, src))
        links.append((int(rng.integers(0, 3)), int(rng.integers(0, 3)), take))
        ends = rest + [(len(links) - 1, seen)]
    return mods, links, periodic, most


def test_against_exact_answers():
    rng, close, many = np.random.default_rng(5), 0, 0
    for case in range(500):
        mods, links, periodic, most = random_network(rng)
        send = [stationary(P) @ s for P, s in mods]
        lose = rng.random(len(mods)) * .3                       # what each module loses, and its floor
        floor = lose * rng.choice([0, .5, 1], size=len(mods))
        starts = list(itertools.product(*(range(len(P)) for P, _ in mods))) if periodic else [(0,) * len(mods)]
        got = [exact(mods, links, s) for s in starts]
        total = np.mean([g[0].sum() for g in got]) + lose.sum()
        parts = []
        for i, x in enumerate(send):
            split = rng.dirichlet(np.ones(len(x))) * lose[i]    # to which output the lost packets belonged
            parts.append(Module(f"m{i}", {f"o{j}": min(float(v + split[j]), float(most)) for j, v in enumerate(x)},
                                floor[i], most=most))
        name = [f"l{i}" for i in range(len(links))]
        net = Network(parts, [Link(name[i], r, tuple(name[t] if isinstance(t, int) else f"m{t[0]}.o{t[1]}"
                                                     for t in takes), room) for i, (r, room, takes) in enumerate(links)])
        assert not net.problems, net.problems
        assert net.loss() <= total + 1e-9, (case, net.loss(), total)
        close += net.loss() > .9 * total
        many += total > lose.sum() + 1e-6
        for l, n in enumerate(name):
            for b in range(1, links[l][1] + 1):
                p = np.mean([g[1][l][b] for g in got])
                assert net.holds(n, b, total) <= p + 1e-9, (case, n, b)
    assert close > 40 and many > 300, (close, many)


def test_a_bound_that_is_reached():
    """Links with no memory lose exactly what Phi says, so the bound is the true loss."""
    rng = np.random.default_rng(6)
    for _ in range(60):
        mods = [random_module(rng, 1, False) for _ in range(3)]
        x = [float(stationary(P) @ s[:, 0]) for P, s in mods]
        links = [(1, 0, [(0, 0), (1, 0)]), (1, 0, [0, (2, 0)])]
        lost, _ = exact(mods, links, (0, 0, 0))
        net = Network([Module(f"m{i}", {"o": v}) for i, v in enumerate(x)],
                      [Link("a", 1, ("m0.o", "m1.o"), 0), Link("b", 1, ("a", "m2.o"), 0)])
        assert abs(net.loss() - lost.sum()) < 1e-6


def test_copies_and_rounding():
    """Copies count like modules of their own, and a bound that is reached is rounded down."""
    link = lambda *takes: [Link("l", 1, takes, 1)]                                # noqa: E731
    one = Network([Module("m", {"o": .5, "p": .2}, .1, count=3)], link("m.o"))
    three = Network([Module(f"m{i}", {"o": .5, "p": .2}, .1) for i in range(3)], link("m0.o", "m1.o", "m2.o"))
    assert abs(one.modules_lose() - .3) < 1e-12 and abs(one.offered() - 2.1) < 1e-12
    assert abs(one.loss() - (.3 + .4 ** 3)) < 1e-8 and abs(one.loss() - three.loss()) < 1e-12
    assert abs(one.offered() - three.offered()) < 1e-12
    coins = Network([Module("m", {"o": .5}, count=2)], [Link("l", 1, ("m.o",), 0)])
    assert .25 * (1 - 1e-8) < coins.loss() < .25
    roomy = Network([Module("m", {"o": .5}, count=2)], [Link("l", 1, ("m.o",), 1)])
    assert .25 * (1 - 1e-8) < roomy.holds("l", 1) < .25


def test_shared_starts_can_beat_the_bound():
    """Two programs that count steps and start one step apart take turns. The average over the starts
    keeps the bound, and a network that says they share a clock is refused."""
    turn = np.array([[0., 1.], [1., 0.]]), np.array([[1], [0]])
    links = [(1, 0, [(0, 0), (1, 0)])]
    lost = [exact([turn, turn], links, (0, s))[0].sum() for s in (0, 1)]
    net = Network([Module("m", {"o": .5}, count=2)], [Link("l", 1, ("m.o",), 0)])
    assert lost[1] == 0 < net.loss() <= np.mean(lost) + 1e-12
    clocked = Network([Module("m", {"o": .5}, count=2, clock="c")], [Link("l", 1, ("m.o",), 0)])
    assert clocked.problems


def test_problems():
    two = Module("m", {"x": .5, "y": .5})
    def bad(modules, links, word):
        found = Network(modules, links).problems
        assert found and word in found[0], found
    bad([two], [Link("l", 1, ("m.x", "m.y"))], "both depend on m")
    bad([two], [Link("a", 1, ("m.x",)), Link("b", 1, ("m.y",)), Link("c", 1, ("a", "b"))], "both depend on m")
    bad([Module("m", {"x": .5}, clock="t"), Module("n", {"x": .5}, clock="t")], [Link("l", 1, ("m.x", "n.x"))],
        "both depend on the clock t")
    bad([], [Link("a", 1, ("b",)), Link("b", 1, ("a",))], "loop")
    bad([two], [Link("a", 1, ("m.x",)), Link("b", 1, ("m.x",))], "goes to a and to b")
    bad([two], [Link("a", 1, ("m.z",))], "does not exist")
    for m in (Module("m", {"x": 1.5}), Module("m", {"x": .5}, .9), Module("m", {"x": .5}, -.1),
              Module("m", {"x": .5}, float("nan")), Module("m", {"x": .5}, count=-1)):
        bad([m], [], "cannot be")
    assert not Network([two], [Link("a", 1, ("m.x",)), Link("b", 1, ("m.y",))]).problems


def test_least_rooms_and_reading():
    net = read({"module": {"s": {"offered": {"up": .5}, "count": 8}},
                "link": {"a": {"rate": 5, "takes": ["s.up"], "room": 3}}})
    assert net.least_rooms(4e-5) == {"a": 3} and net.loss() == 0
    assert net.loss({"a": 2}) > 4e-5
    assert abs(net.holds("a", 3) - .5 ** 8) < 1e-9 and net.holds("a", 4) == 0
    assert net.holds("a", 3, 1e-3) == .5 ** 8 * (1 - 1e-9) - 1e-3
    assert abs(constrained(.25 * .2 + .75 * .1, .25, .1) - .2) < 1e-12
    small = read({"module": {"s": {"offered": {"up": .5}, "count": 8}}, "link": {"a": {"rate": 5, "takes": ["s.up"], "room": 2}}})
    assert small.holds("a", 2) > 0 == small.holds("a", 3)             # it has no room for three
    try:
        read({"link": {"a": {"rate": 5, "takes": [], "rooms": 3}}})
    except ValueError as e:
        assert "rooms" in str(e)
        return
    raise AssertionError("a misspelt entry")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (len(sys.argv) < 2 or name in sys.argv[1:]):
            fn()
            print("ok", name)
