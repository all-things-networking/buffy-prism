"""Types for what a decision sees, how old that is, and when it is ready.

The rules are those of observation-types.md in the proposal. Every value of a Buffy method gets

  - a view: for every queue and label, how many steps old the newest observation is that the value
    may depend on. Views are the grades of a graded type system. Combining two values takes the
    smaller age, and reading a register, which was written in an earlier step, adds one step.
  - a stage: after how many pipeline stages it is ready.

A label is the length of a queue (`LENGTH`) or the bit "at least k packets" (the number k). The
length gives every bit. A view that leaves a label out does not see it.

`infer` finds the best types of a method, and `check` compares them with a declared type and with the
hardware. `answer` finds the view of the code in a gap of a sketch, and `blind` whether the
sketch looks at the queues itself. A `Floor` is a proved lower bound on the loss of every program
with a view and a delay. `reject` finds one that rules a type out, also for weaker views.

The method is read by the parser of pipeline.py. Nothing else is shared with the layout pass, so the
two can check each other.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from .pipeline import COMPARE, Hardware, Reader, Unsupported

LENGTH = 0
NEVER = math.inf
View = dict                                # (queue, label) -> age


# --- views ----------------------------------------------------------------------------------

def age(w: View, queue: str, label: int) -> float:
    return min(w.get((queue, label), NEVER), w.get((queue, LENGTH), NEVER))


def join(*views: View) -> View:
    """What a value sees that is computed from values with these views."""
    out: View = {}
    for w in views:
        for k, a in w.items():
            out[k] = min(a, out.get(k, NEVER))
    return {(q, l): a for (q, l), a in out.items() if l == LENGTH or a < out.get((q, LENGTH), NEVER)}


def later(w: View, steps: int) -> View:
    return {k: a + steps for k, a in w.items()}


def weaker(w: View, than: View) -> bool:
    """Whether everything that `w` allows is allowed by `than`."""
    return all(age(than, q, l) <= a for (q, l), a in w.items())


def view(queues, **ages) -> View:
    """view(["x", "y"], length=1, nonempty=0, atleast3=0): the same ages for every queue."""
    names = {"length": LENGTH, "nonempty": 1}
    return join({(q, names[n] if n in names else int(re.fullmatch(r"atleast(\d+)", n)[1])): a
                 for q in queues for n, a in ages.items()})


def show(w: View) -> str:
    if not w:
        return "nothing"
    kinds: dict = {}
    for (q, l), a in sorted(w.items()):
        name = "length" if l == LENGTH else "nonempty" if l == 1 else f"at least {l}"
        kinds.setdefault((name, a), []).append(q)
    return ", ".join(f"{n} of {' '.join(qs)} @{a}" for (n, a), qs in kinds.items())


# --- inference ------------------------------------------------------------------------------

@dataclass
class Types:
    """The best types of a method's values."""
    reader: Reader
    view: dict[int, View]                  # node -> view
    written: dict[str, View]               # register -> view of what is written
    ready: dict[int, int]                  # node -> stage
    groups: list[tuple[str, ...]]          # registers that are updated together
    chain: dict[tuple, int]                # group -> operations chained in its update
    ports: int                             # queue lengths read per step
    sends: list[tuple[int, int]]           # per guarded move: decision node, steps it is held

    @property
    def stages(self) -> int:
        return max(self.ready.values(), default=0)

    @property
    def delays(self) -> set[int]:
        return {d for _, d in self.sends}

    def acting(self) -> View:
        """What the sends depend on, at the moment they are carried out."""
        return join(*(later(self.view[i], d) for i, d in self.sends))


def _edge(o: str, k) -> set[int]:
    """The bits "at least .." that settle a comparison of a length with the constant k."""
    return {">=": {k}, "<": {k}, ">": {k + 1}, "<=": {k + 1}, "==": {k, k + 1}, "!=": {k, k + 1}}[o]


def _choice(g, i: int) -> tuple[list[str], list[int]] | None:
    """If the node picks one of several queue lengths: the queues, and what the choice uses."""
    n = g.nodes[i]
    if n[0] == "len":
        return [n[1]], []
    if n[0] == "select":
        a, b = _choice(g, n[2]), _choice(g, n[3])
        if a and b:
            return a[0] + b[0], [n[1], *a[1], *b[1]]
    return None


def views(g, order, nxt: dict[str, int]) -> tuple[dict[int, View], dict[str, View]]:
    """The least view of every node. Registers may depend on each other, so this iterates. Ages only
    fall, and each is the number of registers on a path, so it ends."""
    written: dict[str, View] = {r: {} for r in nxt}
    while True:
        out: dict[int, View] = {}
        for i in order:
            n = g.nodes[i]
            if n[0] in ("const", "draw"):
                out[i] = {}
            elif n[0] == "flag":
                out[i] = {(n[1], 1): 0}
            elif n[0] == "len":
                out[i] = {(n[1], LENGTH): 0}
            elif n[0] == "reg":
                out[i] = later(written.get(n[1], {}), 1)
            else:
                k = g.value(n[2]) if n[0] in COMPARE else None
                pick = _choice(g, n[1]) if k is not None else None
                if pick:                   # only a bit of the length is used
                    out[i] = join({(q, b): 0 for q in pick[0] for b in _edge(n[0], k) if b > 0},
                                  *(out[c] for c in pick[1]))
                else:
                    out[i] = join(*(out[a] for a in g.args(i)))
        new = {r: out[v] for r, v in nxt.items()}
        if new == written:
            return out, written
        written = new


def _together(g, nxt: dict[str, int]) -> list[tuple[str, ...]]:
    """The registers that need each other's old values, as sets."""
    uses = {r: {g.nodes[i][1] for i in g.below([v]) if g.nodes[i][0] == "reg"} & set(nxt)
            for r, v in nxt.items()}

    def reach(r):
        seen, todo = set(), [r]
        while todo:
            for s in uses[todo.pop()] - seen:
                seen.add(s)
                todo.append(s)
        return seen
    far = {r: reach(r) for r in nxt}
    return sorted({tuple(s for s in nxt if s == r or s in far[r] and r in far[s]) for r in nxt})


def _stages(g, order, nxt: dict[str, int], addressed: bool):
    """The first stage after which every node is ready, the operations chained in every register
    update, and the ports of the length memory. None if something needs itself."""
    groups = _together(g, nxt)
    home = {r: c for c in groups for r in c}
    inner: dict[int, tuple] = {}           # nodes between the reads and the writes of a group
    for c in groups:
        after = set()
        for i in g.below([nxt[r] for r in c]):
            n = g.nodes[i]
            if n[0] == "reg" and n[1] in c or any(a in after for a in g.args(i)):
                after.add(i)
                if n[0] != "reg" and inner.setdefault(i, c) != c:
                    return None
    users: dict[int, list[int]] = {}
    for i in order:
        for k, a in enumerate(g.args(i)):
            users.setdefault(a, []).append((i, k))
    port = {}                              # node -> the choice whose port reads it
    if addressed:
        picks = {i for i in order if g.nodes[i][0] == "select" and _choice(g, i)}
        for i in reversed(order):          # a choice comes before its parts
            if (i in picks or g.nodes[i][0] == "len") and users.get(i) and \
                    all(u in picks and k > 0 for u, k in users[i]):
                tops = {port.get(u, u) for u, _ in users[i]}
                if len(tops) == 1:
                    port[i] = tops.pop()
        port |= {i: i for i in picks if i not in port and i in port.values()}
    reads = {port.get(i, i) for i in order if g.nodes[i][0] == "len"}
    open_, ready, chain = set(), {}, {}

    def group(c):
        if c not in chain:
            if c in open_:
                raise RecursionError
            open_.add(c)
            inside = [i for i, d in inner.items() if d == c]
            own = {g.raw("reg", r) for r in c} | set(inside)
            needs = {a for i in inside for a in g.args(i)} | {nxt[r] for r in c}
            s = 1 + max((stage(a) for a in needs - own), default=0)
            depth: dict[int, int] = {}
            for i in order:
                if i in own and g.nodes[i][0] != "reg":
                    depth[i] = (g.nodes[i][0] not in ("not", "num")) + \
                        max((depth.get(a, 0) for a in g.args(i)), default=0)
            chain[c] = s, max(depth.values(), default=0)
        return chain[c][0]

    memory: list[int] = []

    def fetch():
        """The stage of the length memory: after every address is known."""
        if not memory:
            if "memory" in open_:
                raise RecursionError
            open_.add("memory")
            where = [c for p in reads for c in (_choice(g, p)[1] if p in port else [])]
            memory.append(1 + max((stage(c) for c in where), default=0))
        return memory[0]

    def stage(i):
        if i not in ready:
            n = g.nodes[i]
            if n[0] == "reg":
                ready[i] = group(home[n[1]])
            elif i in inner:
                ready[i] = group(inner[i])
            elif n[0] == "len" or i in port:
                ready[i] = fetch()
            elif n[0] in ("const", "draw", "flag"):
                ready[i] = 0
            else:
                ready[i] = max(stage(a) for a in g.args(i)) + (n[0] not in ("not", "num"))
        return ready[i]

    try:
        for i in order:
            stage(i)
        for c in groups:
            group(c)
    except RecursionError:
        return None
    return ready, {c: d for c, (_, d) in chain.items()}, groups, len(reads)


def _held(g, guard: int, nxt: dict[str, int], uses: dict[int, set]) -> tuple[int, int]:
    """The decision behind a guard, and the steps it was held in registers that only pass it on."""
    steps, i = 0, guard
    while True:
        while g.nodes[i][0] in ("not", "num"):
            i = g.nodes[i][1]
        n = g.nodes[i]
        if n[0] != "reg" or n[1] not in nxt or uses[i]:
            return i, steps
        v = nxt[n[1]]
        if n[1] in {g.nodes[j][1] for j in g.below([v]) if g.nodes[j][0] == "reg"}:
            return i, steps
        steps, i = steps + 1, v


def infer(text: str, name: str, addressed: bool = True, reader: Reader | None = None) -> Types:
    rd = reader or Reader(text, name)
    g = rd.g
    nxt = {r: rd.env[r] for r in rd.registers}
    guards = [c for c, *_ in rd.moves if g.value(c) is None]
    live: set[str] = set()                 # registers that a send depends on
    todo = list(guards)
    while todo:
        for i in g.below([todo.pop()]):
            n = g.nodes[i]
            if n[0] == "reg" and n[1] not in live:
                live.add(n[1])
                todo.append(nxt[n[1]])
    nxt = {r: v for r, v in nxt.items() if r in live}
    order = g.below([*guards, *nxt.values()])

    plain = set()                          # copies: they do not count as a use of the register
    for r, v in nxt.items():
        while g.nodes[v][0] in ("not", "num"):
            plain.add(v)
            v = g.nodes[v][1]
    for c in guards:
        while g.nodes[c][0] in ("not", "num"):
            plain.add(c)
            c = g.nodes[c][1]
    uses: dict[int, set] = {i: set() for i in order}
    for i in order:
        for a in g.args(i):
            if i not in plain:
                uses[a].add(i)
    sends = [_held(g, c, nxt, uses) for c in guards]
    held = set()                           # the registers that hold a decision on its way
    for c, (_, d) in zip(guards, sends):
        i = c
        for _ in range(d):
            while g.nodes[i][0] in ("not", "num"):
                i = g.nodes[i][1]
            held.add(g.nodes[i][1])
            i = nxt[g.nodes[i][1]]
    seen, written = views(g, order, nxt)
    keep = {r: v for r, v in nxt.items() if r not in held}
    inside = g.below([*(i for i, _ in sends), *keep.values()])
    found = _stages(g, inside, keep, addressed)
    if found is None:
        raise Unsupported("a register or the length memory is needed before it is ready")
    ready, chain, groups, ports = found
    return Types(rd, seen, written, ready, groups, chain, ports, sends)


# --- checking a declared type ---------------------------------------------------------------

def check(text: str, name: str, hw: Hardware, delay: int = 0, sees: View | None = None) -> list[str]:
    """Why the method does not have the declared type on this hardware (empty if it does). `sees` is
    the view at the moment when the sends are carried out."""
    best = None
    for addressed in (True, False):
        try:
            t = infer(text, name, addressed)
        except Unsupported as e:
            bad = [str(e)]
        else:
            bad = _against(t, hw, delay, sees)
        if best is None or len(bad) < len(best):
            best = bad
    return best


def _against(t: Types, hw: Hardware, delay: int, sees: View | None) -> list[str]:
    bad = []
    if hw.per_stage < 99:
        raise Unsupported("a limit on the operations per stage")
    if t.stages > hw.stages:
        bad.append(f"{t.stages} stages, the pipeline has {hw.stages}")
    if t.ports > hw.reads:
        bad.append(f"{t.ports} queue lengths read per step, the memory has {hw.reads} ports")
    for c in t.groups:
        if len(c) > hw.registers:
            bad.append(f"registers {', '.join(c)} have to be updated together")
        if t.chain[c] > hw.depth:
            bad.append(f"the update of {', '.join(c)} chains {t.chain[c]} operations")
    if sum(map(len, t.groups)) > hw.memory:
        bad.append(f"{sum(map(len, t.groups))} registers")
    for i, d in t.sends:
        if d != delay:
            bad.append(f"a decision is carried out {d} steps late, declared {delay}")
        if t.ready[i] > (delay + 1) * hw.pace:
            bad.append(f"a decision is ready after stage {t.ready[i]}, with a delay of {delay} it has to be"
                       f" ready after stage {(delay + 1) * hw.pace}")
    if sees is not None and not weaker(t.acting(), sees):
        bad.append(f"the sends see {show(t.acting())}, declared {show(sees)}")
    return list(dict.fromkeys(bad))


def least_delay(t: Types, hw: Hardware) -> int:
    """The smallest delay for which every decision is ready in time."""
    last = max((t.ready[i] for i, _ in t.sends), default=0)
    return max(0, -(-last // hw.pace) - 1)


def export(t: Types, sees: View) -> str:
    """The method and its types as numbers, for the verified checker in lean/Observation.lean."""
    g = t.reader.g
    regs = [r for c in t.groups for r in c]
    names = sorted({g.nodes[i][1] for i in t.view if g.nodes[i][0] in ("len", "flag")} | {q for q, _ in sees})
    ops = {"+": 0, "-": 1, "*": 2, "min": 3, "max": 4, "<": 5, "<=": 6, "==": 7, "&&": 8}
    done: dict[int, str] = {}

    def no(e: str) -> str:
        return f"5 1 0 1 {e}"

    def bit(i: int, o: str, k: int) -> str:
        """The comparison of a length, or of a choice between lengths, with a constant."""
        n = g.nodes[i]
        if n[0] == "select":
            return f"6 {exp(n[1])} {bit(n[2], o, k)} {bit(n[3], o, k)}"

        def least(j):
            return f"3 {names.index(n[1])} {j}" if j > 0 else "0 1"
        return {">=": lambda: least(k), ">": lambda: least(k + 1), "<": lambda: no(least(k)),
                "<=": lambda: no(least(k + 1)), "==": lambda: f"5 8 {least(k)} {no(least(k + 1))}",
                "!=": lambda: no(f"5 8 {least(k)} {no(least(k + 1))}")}[o]()

    def exp(i: int) -> str:
        if i in done:
            return done[i]
        n = g.nodes[i]
        a = n[1:] if n[0] not in ("const", "reg", "flag", "len", "draw") else ()
        k = g.value(n[2]) if n[0] in COMPARE else None
        if n[0] == "const":
            e = f"0 {int(n[1])}"
        elif n[0] == "draw":
            e = f"1 {n[1]}"
        elif n[0] == "len":
            e = f"2 {names.index(n[1])}"
        elif n[0] == "flag":
            e = f"3 {names.index(n[1])} 1"
        elif n[0] == "reg":
            e = f"4 {regs.index(n[1])}"
        elif n[0] == "num":
            e = exp(a[0])
        elif n[0] == "not":
            e = no(exp(a[0]))
        elif n[0] == "select":
            e = f"6 {exp(a[0])} {exp(a[1])} {exp(a[2])}"
        elif isinstance(k, int) and _choice(g, n[1]):
            e = bit(n[1], n[0], k)
        elif n[0] == "||":
            e = no(f"5 8 {no(exp(a[0]))} {no(exp(a[1]))}")
        elif n[0] in (">", ">=", "!="):
            e = no(f"5 {ops[{'>': '<=', '>=': '<', '!=': '=='}[n[0]]]} {exp(a[0])} {exp(a[1])}")
        else:
            e = f"5 {ops[n[0]]} {exp(a[0])} {exp(a[1])}"
        done[i] = e
        if len(e) > 10**6:
            raise Unsupported("the method is too large to write as one expression per register")
        return e

    def entries(w: View) -> str:
        return " ".join([str(len(w)), *(f"{names.index(q)} {l} {a}" for (q, l), a in sorted(w.items()))])
    nxt = {r: t.reader.env[r] for r in regs}
    out = [str(len(regs)), *(f"{exp(nxt[r])}\n{entries(t.written[r])}" for r in regs), str(len(t.sends)),
           *(f"{d} {exp(i)}" for i, d in t.sends), entries(sees)]
    return "\n".join(out) + "\n"


# --- sketches -------------------------------------------------------------------------------

class Marked(Reader):
    """Reads a program in which `gap_NAME(code)` stands for the code of a gap."""

    def __init__(self, *a, **k):
        self.gaps: dict[str, list[int]] = {}
        super().__init__(*a, **k)

    def atom(self) -> int:
        t = self.peek()
        if t.startswith("gap_"):
            self.take()
            self.take("(")
            i = self.expr()
            self.take(")")
            self.gaps.setdefault(t[4:], []).append(i)
            return i
        return super().atom()


def answer(sketch: str, code: dict[str, str], gap: str, name: str, holes=()) -> View:
    """The view of the code in a gap, in the program that `code` completes, when it is evaluated."""
    text = re.sub(rf"\?\?{gap}\b", lambda m: f"gap_{gap}({code[gap]})", sketch)
    for g, c in code.items():
        text = re.sub(rf"\?\?{g}\b", lambda m, c=c: c, text)
    rd = Marked(text, name, holes)
    g, nxt = rd.g, {r: rd.env[r] for r in rd.registers}
    order = g.below([*rd.gaps[gap], *nxt.values()])
    seen, _ = views(g, order, nxt)
    return join(*(seen[i] for i in rd.gaps[gap]))


def blind(sketch: str, code: dict[str, str], hole: str, name: str) -> bool:
    """Whether a sketch looks at the queues only through its gap. `code` completes it with a coin of
    probability `hole` as the answer, which sees nothing. Then every send and every register that
    matters must see nothing as well."""
    text = sketch
    for g, c in code.items():
        text = re.sub(rf"\?\?{g}\b", lambda m, c=c: c, text)
    t = infer(text, name, reader=Reader(text, name, (hole,)))
    return not t.acting() and not any(t.written.values())


# --- floors ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class Floor:
    """Every program for the sketch whose decisions act `delay` steps late and then see no more than
    `sees` loses at least `value`. `sketch` names the sketch together with its traffic. A decision
    that acts late cannot see anything newer than its delay, and `sees` has to say so: a program with
    a shorter delay could see more."""
    sketch: str
    delay: int
    sees: tuple                            # sorted items of a view
    value: float
    proof: str = ""

    @staticmethod
    def of(sketch: str, delay: int, sees: View, value: float, proof: str = "") -> "Floor":
        if any(a < delay for a in sees.values()):
            raise ValueError(f"a decision that acts {delay} steps late cannot see {show(sees)}")
        return Floor(sketch, delay, tuple(sorted(sees.items())), value, proof)

    def covers(self, sketch: str, delay: int, sees: View, is_blind: bool) -> bool:
        """The rule Carry over."""
        return (sketch == self.sketch and weaker(sees, dict(self.sees))
                and (delay == self.delay or is_blind))


def reject(floors, sketch: str, delay: int, sees: View, limit: float, is_blind: bool) -> Floor | None:
    """The highest floor that proves that no program of this type keeps the loss limit."""
    fit = [f for f in floors if f.covers(sketch, delay, sees, is_blind) and f.value > limit]
    return max(fit, key=lambda f: f.value, default=None)
