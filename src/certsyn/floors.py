"""Lower bounds for whole networks, from one lower bound per module.

Modules send packets to links, and links can feed other links. A `Module` stands for every program of
one type: its floor is a proved lower bound on the packets that such a program loses per step, and `offered`
is what its traffic brings for each output. No other fact about the program is used.

A link holds q packets, gets A in a step, sends min(rate, q + A) of them and keeps at most `room` of the
rest. Whatever q is, it loses at least (A - rate - room)+ and sends at least min(rate, A). So in every
step, the links of a network lose at least

    Phi(d) = what they would lose if they had been empty, when the modules send d,

and one more packet in d raises Phi by at least 0 and at most 1. A module that sends at most one packet
per step on an output, with x packets offered and l lost per step, sends one in a share x - l of the steps.
If it loses less, it sends more, and the network loses at most as much more. The least total is therefore
reached at the floors f:

    loss of the network per step  >=  sum f  +  E Phi(independent coins with chances x - f).

The coins are independent because the modules share nothing and have no common clock: the bound is an
average over the steps at which the modules started, or holds for every start if their chains have
no period. lean/Network.lean proves the statement about the average for modules that send at most one packet
per step on an output. The other cases are proved on paper (soundness.md in the proposal).

A network is well formed if every link gets independent inputs. `problems` finds two outputs of one
module, or two modules with a common clock, that meet at a link or further on, and loops. It cannot find
sources that two modules share without saying so.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np

SAFE = 1 - 1e-9                            # more than covers the rounding of the sums below


@dataclass(frozen=True)
class Module:
    name: str
    offered: dict                          # output -> packets offered per step, for every output
    floor: float = 0.0                     # packets lost per step, at least
    count: int = 1                         # copies with their own traffic, coins and start
    most: int = 1                          # packets per step on one output
    clock: str | None = None               # modules with the same clock are not independent


@dataclass(frozen=True)
class Link:
    name: str
    rate: int
    takes: tuple                           # "module.output" or the name of a link
    room: int | None = None                # packets it keeps after sending, None for no limit


@dataclass
class Network:
    modules: list
    links: list
    problems: list = field(init=False)

    def __post_init__(self):
        self.of = {m.name: m for m in self.modules}
        self.by = {l.name: l for l in self.links}
        self.problems = []
        if len(self.of) + len(self.by) < len(self.modules) + len(self.links) or self.of.keys() & self.by:
            self.problems.append("two parts have the same name")
        taken: dict[str, str] = {}
        for l in self.links:
            if l.rate < 0 or (l.room or 0) < 0:
                self.problems.append(f"{l.name} has a negative rate or room")
            for t in l.takes:
                m, _, o = t.partition(".")
                if t not in self.by and (m not in self.of or o not in self.of[m].offered):
                    self.problems.append(f"{l.name} takes {t}, which does not exist")
                if t in taken:
                    self.problems.append(f"{t} goes to {taken[t]} and to {l.name}")
                taken[t] = l.name
        for m in self.modules:
            if not 0 <= m.floor <= sum(m.offered.values()) + 1e-9 or m.count < 0 or \
                    any(not 0 <= x <= m.most for x in m.offered.values()):
                self.problems.append(f"{m.name} has a floor, a count or an offered rate that cannot be")
        if not self.problems:
            self.order = self._order()
        if not self.problems:
            self._independent()

    def _order(self) -> list:
        done, order = set(), []
        while len(order) < len(self.links):
            ready = [l for l in self.links if l.name not in done
                     and all(t not in self.by or t in done for t in l.takes)]
            if not ready:
                self.problems.append("links feed each other in a loop: "
                                     + ", ".join(sorted(set(self.by) - done)))
                return []
            order += ready
            done |= {l.name for l in ready}
        return order

    def _independent(self):
        """The sources of the packets at a link. Copies of a module that share a clock are not independent."""
        behind: dict[str, dict] = {}
        for l in self.order:
            mine: dict[str, str] = {}
            for t in l.takes:
                m = self.of.get(t.partition(".")[0])
                source = behind[t] if t in self.by else {f"the clock {m.clock}" if m.clock else m.name: t}
                if t not in self.by and m.clock and m.count > 1:
                    self.problems.append(f"the copies of {m.name} share the clock {m.clock} and meet at {l.name}")
                for s, via in source.items():
                    if s in mine:
                        self.problems.append(f"{mine[s]} and {via} both depend on {s} and meet at {l.name}")
                    mine[s] = via
            behind[l.name] = mine

    def arrivals(self) -> dict[str, np.ndarray]:
        """For every link, the law of the packets that come in one step if all links are empty and every
        module only loses its floor."""
        if self.problems:
            raise ValueError("; ".join(self.problems))
        out, sent = {}, {}
        for l in self.order:
            law = np.ones(1)
            for t in l.takes:
                if t in self.by:
                    law = np.convolve(law, sent[t])
                    continue
                name, _, o = t.partition(".")
                m = self.of[name]
                p = max(m.offered[o] - m.floor, 0.0) / m.most
                for _ in range(m.count):
                    law = np.convolve(law, [1 - p, p])
            out[l.name] = law
            sent[l.name] = np.zeros(min(l.rate, len(law) - 1) + 1)
            np.add.at(sent[l.name], np.minimum(np.arange(len(law)), l.rate), law)
        return out

    def modules_lose(self) -> float:
        return sum(m.floor * m.count for m in self.modules)

    def offered(self) -> float:
        return sum(x * m.count for m in self.modules for x in m.offered.values())

    def loss(self, rooms: dict | None = None) -> float:
        """Packets lost per step in the whole network, at least. `rooms` replaces the room of some links."""
        total = self.modules_lose()
        for name, law in self.arrivals().items():
            room = (rooms or {}).get(name, self.by[name].room)
            if room is not None:
                total += float(law @ np.maximum(np.arange(len(law)) - self.by[name].rate - room, 0))
        return total * SAFE

    def holds(self, link: str, b: int, lost: float | None = None) -> float:
        """The share of steps after which the link holds at least b > 0 packets, at least, if the
        network loses at most `lost` packets per step (default: only the floors)."""
        law, room = self.arrivals()[link], self.by[link].room
        if room is not None and room < b:
            return 0.0
        excess = 0.0 if lost is None else max(lost - self.modules_lose(), 0.0)
        return max(float(law[self.by[link].rate + b:].sum()) * SAFE - excess, 0.0)

    def least_rooms(self, limit: float) -> dict[str, int | None]:
        """For every link, the least room with which the network can lose at most `limit` packets per
        step, even if all other links never lose a packet. None if the modules alone lose more."""
        if self.loss({l: None for l in self.by}) > limit:
            return dict.fromkeys(self.by)
        out = {}
        for l in self.by:
            room = 0
            while self.loss({k: room if k == l else None for k in self.by}) > limit:
                room += 1
            out[l] = room
        return out


def constrained(value: float, weight: float, other: float) -> float:
    """If weight * a + (1 - weight) * b >= value for every program, and b may be at most `other`, a is
    at least this."""
    return max((value - (1 - weight) * other) / weight, 0.0)


def read(d: dict) -> Network:
    """A network from a table with the parts `module` and `link`, as in experiments/certsyn/xbar_network.toml."""
    for part, cls in (("module", Module), ("link", Link)):
        for n, x in d.get(part, {}).items():
            if odd := x.keys() - ({f.name for f in fields(cls)} - {"name"}):
                raise ValueError(f"{part} {n} has unknown entries: {', '.join(sorted(odd))}")
    return Network([Module(n, **m) for n, m in d.get("module", {}).items()],
                   [Link(n, **(l | {"takes": tuple(l["takes"])})) for n, l in d.get("link", {}).items()])
