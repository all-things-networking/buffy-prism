"""Fit a Buffy method into a switch pipeline.

The hardware model follows the Banzai machine of Domino (Sivaraman et al., SIGCOMM 2016). One
pass through a pipeline of stages makes the decision for one time step:

  - A stage holds operations on two or three values (+, -, *, comparison, and, or, select).
    An operation uses results of earlier stages only.
  - A register lives in one stage and is read and written there, once per step. Registers whose
    updates depend on each other share that stage. The operations between their reads and their
    writes also happen there; `depth` limits how many of them may be chained, and `registers`
    how many registers may share a stage's update in this way. `memory` limits the registers
    of the whole program.
  - The queue lengths are a memory in one stage with `reads` ports: at most that many lengths
    are read per step. A bit computed earlier can choose which length a port reads. Whether a
    queue is empty is a flag, available from the start.
  - `pace` stages take as long as one time step (one packet time). A new pass starts in every
    step. A pass with more stages than that ends in a later step, so its decision is carried
    out `delay` steps after it saw the queues. Registers are in one stage, so every pass sees
    the updates of the passes before it, and the delay changes only when packets are sent.

`layout` turns a method's body into straight-line code: branches become selects, as in Domino.
If a one-bit register is needed early and written late, the code that depends on it is computed
for both of its values and the register's stage selects the right one (`copies`). `check` tests
a layout against the hardware without using how it was found. `emit` writes the layout back as
a Buffy method, one block per stage. Compiling that method and comparing chains (`same_chain`)
shows that the rewritten program behaves as the original.

Negating a bit and using a bit as a number cost nothing. There is no algebraic rewriting and
the scheduler is greedy, so a program that is rejected might still fit.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .model import Kernel


class Unsupported(ValueError):
    """The method uses a construct this analysis does not cover."""


@dataclass(frozen=True)
class Hardware:
    stages: int = 99
    reads: int = 99                    # queue lengths read per step
    per_stage: int = 99                # operations per stage outside the register updates
    registers: int = 2                 # registers updated together
    depth: int = 3                     # operations chained inside a register update
    memory: int = 99                   # registers in total
    pace: int = 99                     # stages that take as long as one time step


# --- expressions as a shared graph ----------------------------------------------------------

BOOL_OPS = {"&&", "||", "<", "<=", ">", ">=", "==", "!="}
COMPARE = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b,
           ">=": lambda a, b: a >= b, "==": lambda a, b: a == b, "!=": lambda a, b: a != b}
ARITH = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b,
         "min": min, "max": max}
FLIP = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "==": "==", "!=": "!="}
FREE = {"const", "reg", "flag", "len", "not", "num"}     # no operation of their own


class Graph:
    """Hash-consed nodes (op, *arguments). Inputs: ("const", v), ("reg", name),
    ("flag", queue) for a non-empty queue, ("len", queue), ("draw", index, probability).
    ("num", b) is a bit used as a number."""

    def __init__(self, bits: set[str]):
        self.nodes: list[tuple] = []
        self.index: dict[tuple, int] = {}
        self.bits = bits               # registers that hold 0 or 1

    def raw(self, *n) -> int:
        if n not in self.index:
            self.index[n] = len(self.nodes)
            self.nodes.append(n)
        return self.index[n]

    def const(self, v) -> int:
        return self.raw("const", v, type(v).__name__)      # True and 1 are different constants

    def value(self, i):
        n = self.nodes[i]
        return n[1] if n[0] == "const" else None

    def reg(self, name: str) -> int:
        r = self.raw("reg", name)
        return self.raw("num", r) if name in self.bits else r

    def neg(self, a: int) -> int:
        v = self.value(a)
        if v is not None:
            return self.const(not v)
        n = self.nodes[a]
        return n[1] if n[0] == "not" else self.raw("not", a)

    def num(self, b: int) -> int:
        v = self.value(b)
        return self.const(int(v)) if v is not None else self.raw("num", b)

    def op(self, o: str, a: int, b: int) -> int:
        va, vb, na, nb = self.value(a), self.value(b), self.nodes[a], self.nodes[b]
        if o in ("&&", "||"):
            stop = o == "||"                       # the value that decides the result
            for v, x in ((va, b), (vb, a)):
                if v is not None:
                    return self.const(stop) if bool(v) == stop else x
            if a == b:
                return a
            if self.neg(a) == b:
                return self.const(stop)
            return self.raw(o, *sorted((a, b)))
        if va is not None and vb is not None:
            return self.const((COMPARE.get(o) or ARITH[o])(va, vb))
        if o in COMPARE:
            if va is not None:                     # constants go on the right
                return self.op(FLIP[o], b, a)
            if a == b:
                return self.const(COMPARE[o](0, 0))
            if vb is not None and na[0] == "num":  # a bit against a constant
                t, f = COMPARE[o](1, vb), COMPARE[o](0, vb)
                return self.const(t) if t == f else na[1] if t else self.neg(na[1])
            if vb is not None and na[0] == "len":  # empty or not
                if (o, vb) in ((">", 0), (">=", 1), ("!=", 0)):
                    return self.raw("flag", na[1])
                if (o, vb) in (("<", 1), ("<=", 0), ("==", 0)):
                    return self.neg(self.raw("flag", na[1]))
        if o == "+" and 0 in (va, vb):
            return b if va == 0 else a
        if o == "-" and vb == 0:
            return a
        if o == "-" and va == 1 and nb[0] == "num":
            return self.num(self.neg(nb[1]))
        return self.raw(o, a, b)

    def select(self, c: int, a: int, b: int) -> int:
        v = self.value(c)
        if v is not None:
            return a if v else b
        if a == b:
            return a
        nc, na, nb = self.nodes[c], self.nodes[a], self.nodes[b]
        if nc[0] == "not":
            return self.select(nc[1], b, a)
        bit = {i: n[1] if n[0] == "num" else self.const(bool(n[1]))
               for i, n in ((a, na), (b, nb))
               if n[0] == "num" or n[0] == "const" and n[2] == "int" and n[1] in (0, 1)}
        if len(bit) == 2:                          # a select between bits used as numbers
            return self.num(self.select(c, bit[a], bit[b]))
        for x, when, o, k in ((a, True, "||", c), (a, False, "&&", self.neg(c))):
            if isinstance(self.value(x), bool) and self.value(x) is when:
                return self.op(o, k, b)
        for x, when, o, k in ((b, False, "&&", c), (b, True, "||", self.neg(c))):
            if isinstance(self.value(x), bool) and self.value(x) is when:
                return self.op(o, k, a)
        return self.raw("select", c, a, b)

    def args(self, i: int) -> tuple:
        n = self.nodes[i]
        return () if n[0] in ("const", "reg", "flag", "len", "draw") else n[1:]

    def below(self, roots) -> list[int]:
        """Everything the roots depend on, arguments first."""
        out, seen = [], set()

        def go(i):
            if i not in seen:
                seen.add(i)
                for a in self.args(i):
                    go(a)
                out.append(i)
        for r in roots:
            go(r)
        return out

    def rebuild(self, i: int, sub: dict[int, int], memo: dict | None = None) -> int:
        """The node with replacements made, simplified again."""
        memo = {} if memo is None else memo
        if i in sub:
            return sub[i]
        if i not in memo:
            n = self.nodes[i]
            a = [self.rebuild(x, sub, memo) for x in self.args(i)]
            memo[i] = (i if not a else self.neg(*a) if n[0] == "not" else self.num(*a)
                       if n[0] == "num" else self.select(*a) if n[0] == "select"
                       else self.op(n[0], *a))
        return memo[i]

    def is_bool(self, i: int) -> bool:
        n = self.nodes[i]
        if n[0] == "select":
            return self.is_bool(n[2])
        return (n[0] in BOOL_OPS or n[0] in ("not", "flag", "draw") or
                n[0] == "const" and isinstance(n[1], bool) or n[0] == "reg" and n[1] in self.bits)


# --- reading a method -----------------------------------------------------------------------

TOKEN = re.compile(r"\s*(?:(\d+\.\d+|\d+(?!\.\d))|((?:backlog|move|arrivals|drops)-p|[A-Za-z_]\w*)"
                   r"|(\.\.|&&|\|\||[<>=!]=|[-+*/%<>=!?:;,(){}\[\]~&|]))")


def method(text: str, name: str) -> tuple[int, int, list[str]]:
    """The span of the method's body in the text (between its braces) and its parameters."""
    m = re.search(rf"(?m)^{name}\s*\(([^)]*)\)\s*\{{", text)
    if not m:
        raise Unsupported(f"no method {name}")
    depth, i = 1, m.end()
    while depth:
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    return m.end(), i - 1, [p.split()[-1] for p in m.group(1).split(",")]


class Reader:
    """Executes a method's body symbolically, once."""

    def __init__(self, text: str, name: str, holes=()):
        self.name = name
        self.holes = set(holes)        # constants without a value yet, used as probabilities
        start, end, self.queues = method(text, name)
        body = re.sub(r"//[^\n]*", "", text[start:end])
        self.toks, i = [], 0
        while body[i:].strip():
            m = TOKEN.match(body, i)
            if not m:
                raise Unsupported(f"cannot read {body[i:].strip()[:30]!r}")
            self.toks.append(m.group(0).strip())
            i = m.end()
        self.i = 0
        self.consts = {}
        for n, v in re.findall(r"(?m)^\s*const\s+(?:int\s+)?(\w+)\s*=\s*([^;]+);", text):
            v = re.sub(r"\b[A-Za-z_]\w*\b", lambda m: str(self.consts[m.group(0)]), v)
            if not re.fullmatch(r"[\d.eE+*/() -]+", v):
                raise Unsupported(f"constant {n} = {v}")
            x = eval(v, {"__builtins__": {}})            # digits and arithmetic signs only
            self.consts[n] = int(x) if float(x).is_integer() and "." not in v else x
        self.registers: dict[str, str] = {}              # name -> declaration
        self.initial: dict[str, int] = {}
        self.g = Graph(set())
        self.env: dict[str, int] = {}
        self.moves: list[tuple[int, str, str, int]] = []   # guard, source, destination, count
        self.draws = 0
        while self.i < len(self.toks):
            self.statement(self.g.const(True))

    def peek(self, k=0):
        return self.toks[self.i + k] if self.i + k < len(self.toks) else ""

    def take(self, want=None):
        t = self.peek()
        if not t:
            raise Unsupported("the method ends in the middle of a statement")
        if want and t != want:
            raise Unsupported(f"expected {want!r} at {' '.join(self.toks[self.i:self.i + 6])!r}")
        self.i += 1
        return t

    def static(self, i: int) -> int:
        v = self.g.value(i)
        if v is None:
            raise Unsupported("a constant is needed here")
        return v

    def statement(self, guard: int):
        g, t = self.g, self.peek()
        if t == ";":
            self.take()
        elif t == "{":
            self.take()
            while self.peek() != "}":
                self.statement(guard)
            self.take()
        elif t in ("global", "local"):
            self.declaration()
        elif t == "if":
            self.take()
            self.take("(")
            c = self.boolean(self.expr())
            self.take(")")
            before = dict(self.env)
            self.statement(g.op("&&", guard, c))
            then, self.env = self.env, dict(before)
            if self.peek() == "else":
                self.take()
                self.statement(g.op("&&", guard, g.neg(c)))
            self.env = {n: g.select(c, then[n], self.env[n]) for n in before}
        elif t == "move-p":
            self.take()
            self.take("(")
            src, _, dst, _ = (self.take() for _ in range(4))
            n = self.static(self.expr())
            self.take(")")
            self.take(";")
            self.moves.append((guard, src, dst, n))
        else:
            self.assignment()

    def declaration(self):
        kind, typ = self.take(), self.take()
        decl = typ
        if typ not in ("int", "bool") or self.peek() == "[":
            raise Unsupported(f"declaration of type {typ}{self.peek()}")
        if self.peek() == "<":
            self.take()
            lo = self.static(self.expr(4))
            self.take("..")
            hi = self.static(self.expr(4))
            self.take(">")
            decl = f"int<{lo}..{hi}>"
        while True:
            name = self.take()
            if self.peek() == "[" or not re.fullmatch(r"[A-Za-z_]\w*", name):
                raise Unsupported("arrays and other types")
            if kind == "global":
                self.registers[name] = decl
                if decl in ("bool", "int<0..1>"):
                    self.g.bits.add(name)
                self.env[name] = (self.g.raw("reg", name) if decl == "bool"
                                  else self.g.reg(name))
                if self.peek() == "=":
                    self.take()
                    self.initial[name] = self.static(self.expr())
            else:
                self.env[name] = self.g.const(False if typ == "bool" else 0)
                if self.peek() == "=":
                    self.take()
                    self.env[name] = self.expr()
            if self.take() == ";":
                return

    def assignment(self):
        name = self.take()
        if name not in self.env:
            raise Unsupported(f"assignment to {name}")
        if self.peek() == "~":
            self.take()
            self.take("bernoulli")
            self.take("(")
            v = self.take() if self.peek() in self.holes else self.static(self.expr())
            self.take(")")
            self.draws += 1
            bit = (self.g.const(bool(v)) if v in (0, 1)
                   else self.g.raw("draw", self.draws, v))
            self.env[name] = self.g.num(bit)
        else:
            self.take("=")
            self.env[name] = self.expr()
        self.take(";")

    def boolean(self, i: int) -> int:
        if not self.g.is_bool(i):
            raise Unsupported("a number is used as a condition")
        return i

    LEVELS = (("||", "|"), ("&&", "&"), ("==", "!="), ("<", "<=", ">", ">="), ("+", "-"), ("*",))

    def expr(self, level: int = -1) -> int:
        g = self.g
        if level == -1:
            c = self.expr(0)
            if self.peek() != "?":
                return c
            self.take()
            a = self.expr()
            self.take(":")
            b = self.expr()
            return g.select(self.boolean(c), a, b)
        if level == len(self.LEVELS):
            return self.atom()
        a = self.expr(level + 1)
        while self.peek() in self.LEVELS[level]:
            o = self.take()
            b = self.expr(level + 1)
            o = {"|": "||", "&": "&&"}.get(o, o)
            if o in ("&&", "||"):
                self.boolean(a), self.boolean(b)
            elif g.is_bool(a) or g.is_bool(b):
                raise Unsupported(f"{o} on conditions")
            a = g.op(o, a, b)
        return a

    def atom(self) -> int:
        g, t = self.g, self.take()
        if t == "(":
            i = self.expr()
            self.take(")")
            return i
        if t == "!":
            return g.neg(self.boolean(self.atom()))
        if t == "-":
            return g.op("-", g.const(0), self.atom())
        if t in ("true", "false"):
            return g.const(t == "true")
        if re.fullmatch(r"\d+", t):
            return g.const(int(t))
        if re.fullmatch(r"\d+\.\d+", t):
            return g.const(float(t))
        if t == "backlog-p":
            self.take("(")
            q = self.take()
            self.take(")")
            if any(q in (s, d) for _, s, d, _ in self.moves):
                raise Unsupported(f"the length of {q} is read after a move")
            return g.raw("len", q)
        if t in ("min", "max"):
            self.take("(")
            a = self.expr()
            self.take(",")
            b = self.expr()
            self.take(")")
            return g.op(t, a, b)
        if t in self.env:
            return self.env[t]
        if t in self.consts:
            return g.const(self.consts[t])
        raise Unsupported(f"cannot read {t!r}")


# --- layout ---------------------------------------------------------------------------------

@dataclass
class Layout:
    graph: Graph
    next: dict[str, int]               # register -> its next value
    moves: list[tuple[int, str, str, int]]
    stage: dict[int, int]              # node -> stage (0: available from the start)
    groups: list[tuple[str, ...]]      # registers updated together
    inside: dict[int, int]             # node -> index of the group whose stage holds it
    read_stage: int                    # stage of the queue-length memory (0: not used)
    ports: list[int]                   # one node per length read
    copies: tuple[str, ...]            # registers whose dependents are computed for both values

    @property
    def stages(self) -> int:
        return max(self.stage.values(), default=0)

    def summary(self) -> dict:
        ops = [i for i, n in enumerate(self.graph.nodes) if i in self.stage and _costs(n)]
        return {"stages": self.stages, "reads": len(self.ports), "operations": len(ops),
                "registers_together": max(map(len, self.groups), default=0),
                "update_depth": max((_depth(self, g) for g in range(len(self.groups))),
                                    default=0),
                "copies": list(self.copies)}


def _costs(n: tuple) -> bool:
    return n[0] not in FREE


def _split(g: Graph, node: int, copies, memo: dict) -> int:
    """Compute what depends on the registers in `copies` and on this step's inputs for both
    values of each register, and select with the register."""
    if not copies:
        return node
    if node in memo:
        return memo[node]
    below = g.below([node])
    regs = {g.nodes[i][1] for i in below if g.nodes[i][0] == "reg"}
    inputs = any(g.nodes[i][0] in ("flag", "len", "draw") for i in below)
    if not regs & set(copies) or not g.args(node):
        out = node
    elif regs <= set(copies) and inputs and g.nodes[node][0] not in ("not", "num"):
        name = sorted(regs)[0]
        r = g.raw("reg", name)
        yes = _split(g, g.rebuild(node, {r: g.const(True)}), copies, memo)
        no = _split(g, g.rebuild(node, {r: g.const(False)}), copies, memo)
        out = g.select(r, yes, no)
    else:
        out = g.rebuild(node, {a: _split(g, a, copies, memo) for a in g.args(node)})
    memo[node] = out
    return out


def _ports(g: Graph, roots, addressed: bool) -> tuple[list[int], set[int]]:
    """The reads of queue lengths: (one node per port, the select nodes a port performs by
    choosing its address). Without `addressed`, every length has its own port."""
    order = g.below(roots)
    lens = [i for i in order if g.nodes[i][0] == "len"]
    if not addressed:
        return lens, set()
    tree = set(lens)
    for i in order:
        if g.nodes[i][0] == "select" and set(g.nodes[i][2:]) <= tree:
            tree.add(i)
    top = set()
    for i in order:
        for k, a in enumerate(g.args(i)):
            if a in tree and not (i in tree and k > 0):
                top.add(a)
    top |= {r for r in roots if r in tree}
    chosen = {i for i in g.below(top) if i in tree and g.nodes[i][0] == "select"}
    return sorted(top), chosen


def _groups(g: Graph, nxt: dict[str, int]) -> list[tuple[str, ...]]:
    """Registers that depend on each other, directly or through others."""
    needs = {r: {g.nodes[i][1] for i in g.below([v]) if g.nodes[i][0] == "reg"} & set(nxt)
             for r, v in nxt.items()}
    reach = {r: set(d) for r, d in needs.items()}
    for k in nxt:
        for r in nxt:
            if k in reach[r]:
                reach[r] |= reach[k]
    out = []
    for r in nxt:
        if not any(r in c for c in out):
            out.append(tuple(q for q in nxt if q == r or q in reach[r] and r in reach[q]))
    return out


def _arrange(g: Graph, nxt, moves, copies, addressed: bool, hw: Hardware) -> Layout | None:
    memo: dict = {}
    nxt = {r: _split(g, v, copies, memo) for r, v in nxt.items()}
    moves = [(_split(g, c, copies, memo), s, d, n) for c, s, d, n in moves]
    roots = [*nxt.values(), *(m[0] for m in moves)]
    order = g.below(roots)
    ports, chosen = _ports(g, roots, addressed)
    groups = _groups(g, nxt)

    # The operations between a group's reads and writes are part of its update.
    inside: dict[int, int] = {}
    for k, regs in enumerate(groups):
        reads = {g.raw("reg", r) for r in regs}
        after = set(reads)
        for i in order:
            if any(a in after for a in g.args(i)):
                after.add(i)
        for i in g.below([nxt[r] for r in regs]):
            if i in after and i not in reads:
                if inside.get(i, k) != k:
                    return None
                inside[i] = k

    # Units: one per outside operation, one per group, one for the length memory.
    unit = {i: ("op", i) for i in order if _costs(g.nodes[i])}
    unit |= {i: ("group", k) for i, k in inside.items()}
    unit |= {i: ("memory",) for i in order if i in chosen or g.nodes[i][0] == "len"}
    for k, regs in enumerate(groups):
        unit |= {g.raw("reg", r): ("group", k) for r in regs}

    def sources(i):                        # units a node's value comes from
        if i in unit:
            return {unit[i]}
        return set().union(*(sources(a) for a in g.args(i))) if g.args(i) else set()

    deps: dict[tuple, set] = {u: set() for u in unit.values()}
    for k, regs in enumerate(groups):
        for r in regs:
            deps[("group", k)] |= sources(nxt[r])
    for i, u in unit.items():
        if g.nodes[i][0] == "len" or i in chosen:
            args = g.args(i)[:1]           # only the address is needed
        else:
            args = g.args(i)
        for a in args:
            deps[u] |= sources(a)
    for u in deps:
        deps[u].discard(u)

    # Longest path to the end, for priorities; fails on a cycle.
    users = {u: [v for v in deps if u in deps[v]] for u in deps}
    height: dict[tuple, int] = {}
    todo = dict(deps)
    left = {u: len(users[u]) for u in deps}
    ready = [u for u in deps if not left[u]]
    while ready:
        u = ready.pop()
        height[u] = 1 + max((height[v] for v in users[u]), default=0)
        for d in todo[u]:
            left[d] -= 1
            if not left[d]:
                ready.append(d)
    if len(height) < len(deps):
        return None

    at: dict[tuple, int] = {}
    s = 0
    while len(at) < len(deps):
        s += 1
        ok = sorted((u for u in deps if u not in at and all(at.get(d, s) < s for d in deps[u])),
                    key=lambda u: (-height[u], u))
        room = hw.per_stage
        for u in ok:
            if u[0] == "op":
                if not room:
                    continue
                room -= 1
            at[u] = s

    stage: dict[int, int] = {}
    for i in order:
        stage[i] = at[unit[i]] if i in unit else max((stage[a] for a in g.args(i)), default=0)
    return Layout(g, nxt, moves, stage, groups, inside, at.get(("memory",), 0), ports, copies)


def _depth(la: Layout, k: int) -> int:
    """The longest chain of operations inside a group's register update."""
    g, d = la.graph, {}
    for i in g.below([la.next[r] for r in la.groups[k]]):
        if la.inside.get(i) == k:
            d[i] = _costs(g.nodes[i]) + max((d.get(a, 0) for a in g.args(i)), default=0)
    return max(d.values(), default=0)


def check(la: Layout, hw: Hardware) -> list[str]:
    """Why the layout breaks the hardware's rules (empty if it does not). Looks only at the
    layout: every value's stage, and what each value is computed from."""
    g, bad = la.graph, []
    nodes = g.below([*la.next.values(), *(m[0] for m in la.moves)])
    home = {r: k for k, regs in enumerate(la.groups) for r in regs}
    where = {}                                     # group -> its stage
    for i in nodes:
        n = g.nodes[i]
        if n[0] == "reg" and n[1] in home and where.setdefault(home[n[1]], la.stage[i]) != \
                la.stage[i]:
            bad.append(f"register {n[1]} is read in two stages")
    served = set()                                 # selects done by choosing an address
    for p in la.ports:
        todo = [p]
        while todo:
            i = todo.pop()
            if g.nodes[i][0] == "select":
                served.add(i)
                todo += g.nodes[i][2:]
            elif g.nodes[i][0] != "len":
                bad.append("a port reads something other than a queue length")
            if la.stage[i] != la.read_stage:
                bad.append("queue lengths are read in two stages")
    covered = {i for p in la.ports for i in g.below([p]) if g.nodes[i][0] == "len"}
    for i in nodes:
        n, s = g.nodes[i], la.stage[i]
        if n[0] == "len" and i not in covered:
            bad.append(f"the length of {n[1]} has no port")
        args = g.args(i)[:1] if i in served else g.args(i)
        for a in args:
            same = (i in la.inside and s == where.get(la.inside[i]) and
                    (la.inside.get(a) == la.inside[i] or
                     g.nodes[a][0] == "reg" and home.get(g.nodes[a][1]) == la.inside[i]))
            if not _costs(n) and i not in la.inside:
                if la.stage[a] > s:
                    bad.append("a value is used before it is ready")
            elif not (la.stage[a] < s or same):
                bad.append("an operation uses a value of its own stage")
        if i in served:                            # a length is used only through its port
            continue
        if any(g.nodes[a][0] == "len" and a not in la.ports for a in g.args(i)):
            bad.append("a length is used without a port")
    for k, regs in enumerate(la.groups):
        for r in regs:
            v = la.next[r]
            if k in where and not (la.stage[v] < where[k] or la.stage[v] == where[k] and
                                   (la.inside.get(v) == k or g.nodes[v][0] == "reg"
                                    and home.get(g.nodes[v][1]) == k)):
                bad.append(f"register {r} is written in another stage than it is read")
        if len(regs) > hw.registers:
            bad.append(f"registers {', '.join(regs)} have to be updated together")
        if _depth(la, k) > hw.depth:
            bad.append(f"the update of {', '.join(regs)} chains {_depth(la, k)} operations")
    if len(la.next) > hw.memory:
        bad.append(f"{len(la.next)} registers in total")
    if la.stages > hw.stages:
        bad.append(f"{la.stages} stages")
    if len(la.ports) > hw.reads:
        bad.append(f"{len(la.ports)} queue lengths read per step")
    busy: dict[int, int] = {}
    for i in nodes:
        if _costs(g.nodes[i]) and i not in la.inside and i not in served:
            busy[la.stage[i]] = busy.get(la.stage[i], 0) + 1
    if max(busy.values(), default=0) > hw.per_stage:
        bad.append(f"{max(busy.values())} operations in one stage")
    return list(dict.fromkeys(bad))


def delay(la: Layout, hw: Hardware) -> int:
    """How many steps after a pass sees the queues its decision is carried out."""
    return max(0, -(-la.stages // hw.pace) - 1)


def layout(text: str, name: str, hw: Hardware, holes=()) -> tuple[Layout | None, list[str]]:
    """The layout of the method with the fewest stages that passes `check`, or the reasons of
    the one that comes closest."""
    rd = Reader(text, name, holes)
    g = rd.g
    nxt = {r: rd.env[r] for r in rd.registers}
    idle = {r: g.reg(r) if rd.registers[r] != "bool" else g.raw("reg", r) for r in nxt}
    # A register that is never written is a constant.
    fixed = {g.raw("reg", r): g.const(bool(rd.initial.get(r, 0))) if r in g.bits
             else g.const(rd.initial.get(r, 0)) for r in nxt if nxt[r] == idle[r]
             and not rd.registers[r].startswith("int<-")}
    while fixed:
        memo: dict = {}
        nxt = {r: g.rebuild(v, fixed, memo) for r, v in nxt.items()
               if g.raw("reg", r) not in fixed}
        rd.moves = [(g.rebuild(c, fixed, memo), s, d, n) for c, s, d, n in rd.moves]
        fixed = {g.raw("reg", r): g.const(bool(rd.initial.get(r, 0))) if r in g.bits
                 else g.const(rd.initial.get(r, 0)) for r in nxt if nxt[r] == idle[r]}
    # Registers nothing depends on are dropped.
    live = set()
    todo = [m[0] for m in rd.moves]
    while todo:
        for i in g.below([todo.pop()]):
            n = g.nodes[i]
            if n[0] == "reg" and n[1] not in live:
                live.add(n[1])
                todo.append(nxt[n[1]])
    nxt = {r: v for r, v in nxt.items() if r in live}
    moves = [m for m in rd.moves if g.value(m[0]) is not False]

    best, why = None, None
    bits = [r for r in nxt if r in g.bits]
    for size in range(len(bits) + 1):
        for copies in itertools.combinations(bits, size):
            for addressed in (True, False):
                la = _arrange(g, nxt, moves, copies, addressed, hw)
                if la is None:
                    continue
                bad = check(la, hw)
                key = (len(bad), la.stages, len(la.ports), len(la.stage))
                if best is None or key < best[0]:
                    best, why = (key, la), bad
    if best is None:
        return None, ["a register or the length memory is needed both before and after itself"]
    best[1].registers = {r: rd.registers[r] for r in nxt}
    best[1].initial = {r: rd.initial.get(r, 0) for r in nxt}
    return (best[1] if not why else None), why


# --- writing the layout as a program ---------------------------------------------------------

def emit(text: str, name: str, la: Layout, late: int = 0) -> str:
    """The program with the method's body replaced by the layout: one block per stage. With
    `late` > 0, every decision waits that many steps in registers before it is carried out."""
    g = la.graph
    order = g.below([*la.next.values(), *(m[0] for m in la.moves)])
    names: dict[int, str] = {}
    blocks: dict[int, list[str]] = {s: [] for s in range(1, la.stages + 1)}
    decls = [f"global {t} {r} = {str(bool(la.initial[r])).lower() if t == 'bool' else la.initial[r]};"
             for r, t in la.registers.items()]
    count: dict[int, int] = {}

    def show(i, top=False) -> str:
        if i in names:
            return names[i]
        n = g.nodes[i]
        if n[0] == "const":
            return str(n[1]).lower() if isinstance(n[1], bool) else str(n[1])
        if n[0] == "flag":
            return f"backlog-p({n[1]}) > 0" if top else f"(backlog-p({n[1]}) > 0)"
        if n[0] == "len":
            return f"backlog-p({n[1]})"
        if n[0] == "not":
            return f"!{show(n[1])}"
        if n[0] == "num":
            return f"{show(n[1])} ? 1 : 0" if top else f"({show(n[1])} ? 1 : 0)"
        s = (f"{show(n[1])} ? {show(n[2])} : {show(n[3])}" if n[0] == "select" else
             f"{n[0]}({show(n[1])}, {show(n[2])})" if n[0] in ("min", "max") else
             f"{show(n[1])} {n[0]} {show(n[2])}")
        return s if top else f"({s})"

    def temp(i, s):
        count[s] = count.get(s, 0) + 1
        t = f"s{s}_{count[s]}"
        n = g.nodes[i]
        if n[0] == "draw":
            decls.append(f"local int {t}_d;")
            decls.append(f"local bool {t};")
            p = n[2] if isinstance(n[2], str) else f"{n[2]:g}"
            blocks[s] += [f"{t}_d ~ bernoulli({p});", f"{t} = {t}_d == 1;"]
        else:
            decls.append(f"local {'bool' if g.is_bool(i) else 'int'} {t};")
            blocks[s].append(f"{t} = {show(i, True)};")
        names[i] = t

    done: set[int] = set()
    for s in range(1, la.stages + 1):
        here = [k for k, regs in enumerate(la.groups)
                if any(la.stage.get(g.raw("reg", r)) == s for r in regs)]
        if s == la.read_stage:
            blocks[s].append("// queue lengths")
            for p in la.ports:
                temp(p, s)
        for i in order:                    # operations outside the register updates
            if la.stage[i] == s and _costs(g.nodes[i]) and i not in la.inside and \
                    i not in names and not (s == la.read_stage and
                                            any(i in g.below([p]) for p in la.ports)):
                temp(i, s)
        for k in here:
            regs = la.groups[k]
            blocks[s].append(f"// update of {', '.join(regs)}")
            for r in regs:
                i, t = g.raw("reg", r), f"old_{r}"
                bit = r in g.bits
                decls.append(f"local {'bool' if bit else 'int'} {t};")
                blocks[s].append(f"{t} = {r} == 1;" if bit and la.registers[r] != "bool"
                                 else f"{t} = {r};")
                names[i] = t
            for i in order:
                if la.inside.get(i) == k and _costs(g.nodes[i]):
                    temp(i, s)
            for r in regs:
                blocks[s].append(f"{r} = {show(la.next[r], True)};")
            done.add(k)
    for k, regs in enumerate(la.groups):   # registers written but not read by later code
        if k not in done:
            raise Unsupported(f"no stage for {', '.join(regs)}")
    # Decisions on their way: go<i>_<j> is made j steps ago.
    bits = []
    for c, *_ in la.moves:
        c = g.neg(c) if g.nodes[c][0] == "not" else c
        if late and g.value(c) is None and c not in bits:
            bits.append(c)
    decls += [f"global int<0..1> go{i}_{j} = 0;" for i in range(1, len(bits) + 1)
              for j in range(1, late + 1)]
    lines = [*decls, ""]
    for s, b in blocks.items():
        lines += [f"// stage {s}", *b, ""]
    lines.append(f"// sending: the decision made {late} step{'s' * (late > 1)} ago" if late
                 else "// sending")
    for c, src, dst, n in la.moves:
        m = f"move-p({src}, {dst}, {n});"
        flip = g.nodes[c][0] == "not"
        base = g.neg(c) if flip else c
        test = (show(c, True) if base not in bits else
                f"go{bits.index(base) + 1}_{late} == {0 if flip else 1}")
        lines.append(m if g.value(c) is True else f"if ({test}) {{ {m} }}")
    if bits:
        lines += ["", "// decisions on their way"]
    for i, c in enumerate(bits, 1):
        lines += [f"go{i}_{j} = go{i}_{j - 1};" for j in range(late, 1, -1)]
        lines.append(f"go{i}_1 = {show(c)} ? 1 : 0;")
    start, end, _ = method(text, name)
    body = "\n".join(("    " + x).rstrip() for x in lines)
    return text[:start] + "\n" + body + "\n" + text[end:]


def same_chain(a: Kernel, b: Kernel, tol: float = 1e-12) -> bool:
    """Whether two programs have the same chain: the same reachable states, transition
    probabilities and rewards. Variables that never change are ignored."""
    va, vb = ({v: x for v, x in k.vars.items() if x.min() != x.max()} for k in (a, b))
    if a.n != b.n or set(va) != set(vb) or set(a.rewards) != set(b.rewards):
        return False
    names = sorted(va)
    ia, ib = (np.lexsort([v[n] for n in names]) for v in (va, vb))
    if any((va[n][ia] != vb[n][ib]).any() for n in names):
        return False
    pa, pb = a.P.tocsr()[ia][:, ia], b.P.tocsr()[ib][:, ib]
    return (abs(sp.csr_matrix(pa - pb)).max() <= tol and
            all(np.abs(a.rewards[r][ia] - b.rewards[r][ib]).max() <= tol for r in a.rewards))
