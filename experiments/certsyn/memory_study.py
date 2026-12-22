"""Write what the crossbar remembers, on hardware that shows one bit per queue.

    python experiments/certsyn/memory_study.py [--sizes 6 8 12] [--values 1 2 4 8] [--bit 1]

The bit says whether the queue holds at least `--bit` packets, so 1 means "not empty". With
`--light` the crossbar has the traffic of xbar_sketch.buffy.

For every queue size and every number of register values: the best table (memory.py), and for one
bit of memory also two conditions, one for changing the connection and one for the register. The
finished programs are written to results/ and proved again on the chain that Buffy builds.
"""

import argparse
import json
import re
import time
from functools import lru_cache

import numpy as np
from large_search import RESULTS, say

from certsyn.certify import verify
from certsyn.grid import Grid
from certsyn.memory import Memory, Table, as_code, search
from certsyn.model import build
from certsyn.sketch import _python, set_constants

MODEL = RESULTS.parent / "models" / "xbar_memory_sketch.buffy"
SEES = ["own0q", "own1q", "oth0q", "oth1q", "turn", "busy"]        # what the hardware shows
OUT = RESULTS / "memory.json"


def text(size: int, values: int, change: str, remember: str, bit: int = 1,
         light: bool = False) -> str:
    t = set_constants(MODEL.read_text(), {"B": size, "K": values, "T": bit})
    if light:
        old = (MODEL.parent / "xbar_sketch.buffy").read_text()
        for line in re.findall(r"traffic [^;]+;", old):
            queue = line.split("~")[0]
            t = re.sub(re.escape(queue) + r"~[^;]+;", line, t)
    return t.replace("??SWITCH", change).replace("??REMEMBER", remember)


def as_rule(code: str, mem: Memory) -> np.ndarray:
    """Where a condition from the grammar holds, by [observation, register]."""
    names = {n: np.repeat(mem.cases[:, j:j + 1], mem.K, axis=1) for j, n in enumerate(SEES)}
    names["reg"] = np.tile(np.arange(mem.K), (mem.O, 1))
    return eval(_python(code), {"__builtins__": {}}, names)


def comparisons(mem: Memory) -> dict[str, np.ndarray]:
    """The grammar: every flag, sums of two flags, and the register, by [observation, register]."""
    v = {n: np.repeat(mem.cases[:, j:j + 1], mem.K, axis=1) for j, n in enumerate(SEES)}
    v["reg"] = np.tile(np.arange(mem.K), (mem.O, 1))
    out = {}
    for n in v:
        out |= {f"{n} < 1": v[n] < 1, f"{n} >= 1": v[n] >= 1}
    for a, b in (("own0q", "own1q"), ("oth0q", "oth1q")):
        for k in (1, 2):
            out |= {f"{a} + {b} < {k}": v[a] + v[b] < k, f"{a} + {b} >= {k}": v[a] + v[b] >= k}
    return out


def tree(values: dict[tuple, int]) -> tuple[int, str]:
    """(leaves, code) of the smallest decision tree over the flags that agrees with `values`."""
    @lru_cache(None)
    def best(cube):
        here = {y for x, y in values.items()
                if all(c is None or c == v for c, v in zip(cube, x))}
        if len(here) <= 1:
            return 1, str(here.pop() if here else 0)
        out = None
        for j, c in enumerate(cube):
            if c is None:
                (n1, yes), (n0, no) = (best((*cube[:j], b, *cube[j + 1:])) for b in (1, 0))
                if out is None or n1 + n0 < out[0]:
                    out = n1 + n0, f"({SEES[j]} >= 1 ? {yes} : {no})"
        return out
    return best((None,) * len(SEES))


def as_trees(mem: Memory, t: Table) -> tuple[int, str, str]:
    """(leaves, condition, statement): the table as decision trees, one per register value."""
    used = mem.used(t)
    size, code = 0, []
    for what, free in ((t.act.astype(int), mem.free), (t.next, np.ones(mem.O, bool))):
        whole = None
        for r in reversed(range(mem.K)):
            n, c = tree({tuple(x): int(y) for x, y, u, f in
                         zip(mem.cases.tolist(), what[:, r], used[:, r], free) if u and f})
            size += n
            whole = c if whole is None else f"(reg == {r} ? {c} : {whole})"
        code.append(whole)
    return size, f"{code[0]} == 1", f"reg = {code[1]};"


def on_chain(program: str, path, note: str) -> dict:
    """The proof of a finished program: on the grid, and by the verifier on Buffy's chain."""
    path.write_text(f"// {note}\n\n" + program[program.index("const B"):])
    g = Grid(program, "xbar", "all")
    _, high, V = g.solve(g.choose(), tol=1e-6)
    k = build(path)
    h, _, _ = verify(k.P, k.rewards["all"], g.at_states(V, k))
    return {"states": k.n, "grid": float(high / g.rate), "chain": float(h / g.rate)}


def save(kind: str, size: str, row: dict):
    """Studies of other sizes may write to the same file meanwhile."""
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    done.setdefault(kind, {})[size] = row
    OUT.write_text(json.dumps(done, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[6, 8, 12])
    ap.add_argument("--values", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--seconds", type=float, default=150, help="per search")
    ap.add_argument("--bit", type=int, default=1)
    ap.add_argument("--light", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    known = json.loads((RESULTS / "large_search.json").read_text())
    tag = ("light_" if a.light else "") + (f"bit{a.bit}_" if a.bit > 1 else "")
    name = f"at least {a.bit}" + (", light" if a.light else "")
    kind = done.setdefault(name, {})
    for size in a.sizes:
        t0 = time.time()
        g = Grid(text(size, 2, "coin == 1", "reg = 0;", a.bit, a.light), "xbar", "all", "ANY")
        row = kind.setdefault(str(size), {})
        row["bound"] = float(g.solve()[0] / g.rate)
        if str(size) in known and not a.light:
            row["lengths"] = {h: min(r["proved"] for r in known[str(size)][h]["by_size"].values())
                              for h in ("flags", "levels", "sums")}
        say(f"{size} packets: no program below {row['bound']:.5f}, {row.get('lengths')}")
        last = None
        for K in a.values:
            mem = Memory(g, SEES, K)
            starts = [mem.widen(last)] if last else []
            for r in kind.values():                    # tables for other sizes, or older ones
                if str(K) in r.get("tables", {}):
                    old = r["tables"][str(K)]
                    starts.append(mem.tidy(Table(np.array(old["act"], bool),
                                                 np.array(old["next"]))))
            parts = 4 if K == 2 else 1                 # several tables to turn into code
            found = [search(mem, a.seconds / parts, [Table(s.act, s.next) for s in starts],
                            a.seed + n) for n in range(parts)]
            t = min(found, key=lambda s: s.loss)
            if K == 2:
                holds = comparisons(mem)
                had = [z for r in kind.values() for z in r.get("code", {}).values()]
                found += [mem.improve(Table(as_rule(z["switch"], mem) & mem.free[:, None],
                                            as_rule(z["register"], mem).astype(int)), most=0)
                          for z in had]
                for depth in (3, 4):
                    got = [as_code(mem, s, holds, depth, first) for s in found
                           for first in (0, 1)]
                    code = min(got, key=lambda c: c[2].loss)
                    row.setdefault("code", {})[str(depth)] = {
                        "switch": code[0], "register": code[1], "proved": code[2].loss}
                    say(f"  {depth} comparisons: {code[2].loss:.5f}  change if {code[0]}, "
                        f"reg = {code[1]}  [{time.time() - t0:.0f} s]")
                    if code[2].loss < t.loss:          # the code can beat the table
                        t = mem.improve(Table(code[2].act, code[2].next))
                c = min(row["code"].values(), key=lambda z: z["proved"])
                c["finished"] = on_chain(
                    text(size, 2, c["switch"], f"reg = {c['register']} ? 1 : 0;", a.bit,
                         a.light),
                    RESULTS / f"xbar_memory_{tag}{size}_code.buffy",
                    f"Written by certsyn from {MODEL.name} for queues of {size} packets.")
                say(f"  on Buffy's chain: {c['finished']}")
            t = last = mem.tidy(t)
            leaves, change, remember = as_trees(mem, t)
            row.setdefault("tables", {})[str(K)] = {
                "proved": t.loss, "leaves": leaves, "act": t.act.astype(int).tolist(),
                "next": t.next.tolist()}
            say(f"  {K} register values: {t.loss:.5f} = {t.loss / row['bound']:.3f}x the bound, "
                f"{leaves} leaves  [{time.time() - t0:.0f} s]")
            if K > 1:
                f = row["tables"][str(K)]["finished"] = on_chain(
                    text(size, K, change, remember, a.bit, a.light),
                    RESULTS / f"xbar_memory_{tag}{size}_{K}.buffy",
                    f"Written by certsyn from {MODEL.name} for queues of {size} packets and a "
                    f"register with {K} values.")
                say(f"  on Buffy's chain: {f}")
            save(name, str(size), row)


if __name__ == "__main__":
    main()
