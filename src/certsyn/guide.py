"""Search for a condition, guided by the best possible choices.

The beam search of sketch.py evaluates every candidate. Here one exact solution scores all of
them at once. Leave the condition open and solve for the best choice in every state (grid.py).
The solution gives the *regret* r(x, a) of making choice a in state x: how much that costs in the
long run if every later choice is the best one. The loss of any program C is then exactly

    cost(C) = cost(best) + sum over x of  D_C(x) r(x, C(x)),

where D_C(x) is how often C visits x. D_C is unknown before C is evaluated, but programs that are
nearly as good visit similar states. So the search scores candidates with the frequencies of
programs it has already evaluated, evaluates the few best exactly, adds their frequencies, and
repeats. (Imitation learning uses the same loop to turn a policy into a decision tree.)

With w(x) = D(x) (r(x, 1) - r(x, 0)), the score of a condition is the sum of w over the states
where it holds. For `a && b` that is a' diag(w) b, so one matrix product scores every pair of
comparisons, and `a || b` follows from a + b - ab. Longer conditions join good shorter ones in the
same way.

On a pipeline whose decisions come `late` steps after it saw the queues, the open choice is made
in the program with that delay, and only programs with exactly that delay are taken.

A last step looks around the best programs. It scores every program that differs in one comparison
with the program's own frequencies and values, evaluates the best of them, and moves on as long
as one is better.

The scores only choose what to evaluate. Each program that is evaluated gets proved bounds from
`Grid.solve`, and the solution with the condition left open is a lower bound for all of them.
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .grid import Grid
from .pipeline import Reader
from .sketch import (Cond, _method, _python, comparisons, completions, delayed, fill, join,
                     pipeline_of, place, set_constants)


@dataclass
class Skeleton:
    """The sketch with one choice for the gaps other than the condition, which is left open."""
    code: dict                       # the other gaps
    grid: Grid
    bound: float                     # proved lower bound over all programs, per step
    V: np.ndarray
    regret: np.ndarray               # cost of choosing 1 rather than 0, in each free state
    free: np.ndarray                 # flat indices of the states where the choice matters
    of: np.ndarray                   # the class of each free state: equal symbol values
    table: dict                      # symbol -> its value in each class
    start: np.ndarray                # frequencies under the best choices


@dataclass
class Result:
    rows: list[dict]                 # evaluated programs, best first
    bound: float                     # over all programs, in the units of the objective
    scored: int                      # conditions scored
    seconds: float
    trace: list[dict] = field(default_factory=list)

    def by_size(self) -> dict[int, dict]:
        """The best program for each number of comparisons."""
        return _by_size(self.rows)


def _by_size(rows) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for r in sorted(rows, key=lambda r: (r["proved"], r["cond"].size)):
        out.setdefault(r["cond"].comparisons, r)
    return dict(sorted(out.items()))


def _objective(spec):
    return next(c for c in spec.costs if c.name == spec.minimise)


def skeleton(spec, text: str, code: dict, gap: str, symbols, tol: float,
             late: int = 0) -> Skeleton:
    choice, name = spec.bound["hole"], _method(text)
    whole = fill(text, {**code, gap: spec.bound["fill"][gap]})
    g = Grid(delayed(text, whole, late, [choice]), name, _objective(spec).reward, choice)
    reader = Reader(re.sub(r"//[^\n]*", "", whole), name, (choice,))
    lo, _, V = g.solve(tol=tol)
    A = g.after(V, g.to[1]) - g.after(V, g.to[0])
    free = np.flatnonzero(np.any([a != b for (_, a), (_, b) in zip(g.to[0], g.to[1])], axis=0))
    key, values = np.zeros(len(free), dtype=np.int64), {}
    for s in symbols:
        values[s] = v = g.symbol(spec.symbols[s]["code"], reader).ravel()[free]
        key = key * (int(v.max()) - int(v.min()) + 1) + v - int(v.min())
    _, first, of = np.unique(key, return_index=True, return_inverse=True)
    table = {s: v[first] for s, v in values.items()}
    pick = np.zeros(V.size, dtype=bool)
    pick[free] = A.ravel()[free] < 0
    D = g.frequencies(g.choose(pick.reshape(V.shape)), tol=1e-7)
    return Skeleton(code, g, lo, V, A.ravel()[free], free, of.ravel(), table, D.ravel()[free])


def _holds(sk: Skeleton, spec, cond: Cond, consts: dict) -> np.ndarray:
    """Where the condition is true, per class."""
    names = {spec.symbols[s]["code"]: v for s, v in sk.table.items()} | consts
    n = len(next(iter(sk.table.values())))
    names |= {"min": np.minimum, "max": np.maximum}
    v = eval(_python(cond.code), {"__builtins__": {}}, names)      # built from declared symbols
    return np.broadcast_to(np.asarray(v, dtype=bool), n)


# A condition is a tree: the index of a comparison, or (op, left, right).

def _truth(t, F: np.ndarray) -> np.ndarray:
    if isinstance(t, np.ndarray):
        return t
    if not isinstance(t, tuple):
        return F[t]
    a, b = _truth(t[1], F), _truth(t[2], F)
    return a * b if t[0] == "&&" else np.maximum(a, b)


def simplify(t, F: np.ndarray):
    """The tree without the parts that change nothing."""
    if not isinstance(t, tuple):
        return t
    whole = _truth(t, F) > 0
    for part in t[1:]:
        if ((_truth(part, F) > 0) == whole).all():
            return simplify(part, F)
    new = (t[0], simplify(t[1], F), simplify(t[2], F))
    return new if new == t else simplify(new, F)


def _cond(t, atoms: list[Cond]) -> Cond:
    return join(_cond(t[1], atoms), _cond(t[2], atoms), t[0]) if isinstance(t, tuple) else atoms[t]


def _leaves(t, path=()):
    if isinstance(t, tuple):
        return _leaves(t[1], (*path, 1)) + _leaves(t[2], (*path, 2))
    return [path]


def _swap(t, path, new):
    if not path:
        return new
    return tuple(_swap(x, path[1:], new) if i == path[0] else x for i, x in enumerate(t))


def polish(t, w: np.ndarray, F: np.ndarray, ones: np.ndarray, sweeps: int = 6):
    """Replace one comparison of the tree at a time by the best one for it, until none helps.
    A tree of && and || is monotone in each of its comparisons x: it equals lo + x (hi - lo),
    with lo and hi its values for x = 0 and x = 1. So one product scores every replacement."""
    score = float(_truth(t, F) @ w)
    for _ in range(sweeps):
        before = score
        for path in _leaves(t):
            lo, hi = _truth(_swap(t, path, 0 * ones), F), _truth(_swap(t, path, ones), F)
            gain = F @ (w * (hi - lo))
            k = int(gain.argmin())
            new = float(lo @ w + gain[k])
            if new < score - 1e-7:
                t, score = _swap(t, path, k), new
        if score > before - 1e-7:
            break
    return score, t


def _nodes(t, path=()):
    return [path] + (_nodes(t[1], (*path, 1)) + _nodes(t[2], (*path, 2))
                     if isinstance(t, tuple) else [])


def around(t, w: np.ndarray, F: np.ndarray, depth: int, many: int) -> list:
    """The best `many` trees that replace, add or remove one comparison of t, by the sum of w."""
    ones, out = np.ones(F.shape[1], dtype=F.dtype), []

    def take(scores, make):
        for k in np.argsort(scores, kind="stable")[:many].tolist():
            out.append((float(scores[k]), make(k)))
    room = len(_leaves(t)) < depth
    for path in _nodes(t):
        part = t
        for i in path:
            part = part[i]
        lo, hi = _truth(_swap(t, path, 0 * ones), F), _truth(_swap(t, path, ones), F)
        base, v, y = float(lo @ w), w * (hi - lo), _truth(part, F)
        if not isinstance(part, tuple):
            take(base + F @ v, lambda k, p=path: _swap(t, p, k))
        else:
            for child in part[1:]:
                out.append((base + float(v @ _truth(child, F)), _swap(t, path, child)))
        if room:
            take(base + F @ (v * y), lambda k, p=path, a=part: _swap(t, p, ("&&", a, k)))
            take(base + float(v @ y) + F @ (v * (1 - y)),
                 lambda k, p=path, a=part: _swap(t, p, ("||", a, k)))
    return [z for _, z in sorted(out, key=lambda z: z[0])[:many]]


def propose(w: np.ndarray, F: np.ndarray, depth: int, keep: int, many: int):
    """Good trees of each size up to `depth`, by the sum of w over the classes where they hold:
    ({size: [(score, tree)]}, how many were scored). `F` holds each comparison's truth value in
    each class, as 0 and 1. The best pairs come from scoring every pair. Larger trees join good
    smaller ones, and the best of them are polished."""
    size = np.abs(w)
    order = np.argsort(-size)
    much = np.cumsum(size[order])
    use = np.sort(order[:int(np.searchsorted(much, (1 - 1e-6) * much[-1])) + 1])
    w, F = (w[use] / much[-1]).astype(np.float32), np.ascontiguousarray(F[:, use])
    ones = np.ones(len(use), dtype=np.float32)
    single, scored = F @ w, len(F)
    order = np.argsort(single, kind="stable")
    out = {1: [(float(single[i]), int(i)) for i in order[:many]]}
    level = {1: ([int(i) for i in range(len(F))], F)}
    for n in range(2, depth + 1):
        best = []
        for k in range(1, n // 2 + 1):                   # join sizes n - k and k
            (ta, A), (tb, B) = level[n - k], level[k]
            sb = B @ w
            for lo in range(0, len(A), 256):
                X = A[lo:lo + 256] * w
                both = X @ B.T
                either = X.sum(axis=1)[:, None] + sb[None, :] - both
                scored += 2 * both.size
                for op, S in (("&&", both), ("||", either)):
                    m = min(4 * keep, S.size - 1)
                    flat = np.argpartition(S.ravel(), m)[:m]
                    best += zip(S.ravel()[flat].tolist(), [op] * m,
                                [ta[lo + z] for z in (flat // len(B)).tolist()],
                                [tb[z] for z in (flat % len(B)).tolist()])
                best = sorted(best, key=lambda b: b[0])[:4 * keep]
        new, seen = [], set()
        for s, op, a, b in best:
            y = _truth((op, a, b), F)
            mark = y.astype(bool).tobytes()
            if mark not in seen:                         # the same choices in every state
                seen.add(mark)
                new.append((s, (op, a, b), y))
                if len(new) == keep:
                    break
        done = {}
        for s, t, _ in new[:2 * many]:
            s, t = polish(t, w, F, ones)
            scored += n * len(F)
            done.setdefault(_truth(t, F).astype(bool).tobytes(), (s, t))
        out[n] = sorted(done.values(), key=lambda z: z[0])[:many]
        level[n] = [t for _, t, _ in new], np.stack([y for *_, y in new])
    return out, scored


def search(spec, hardware: str | None = None, constants: dict | None = None, rounds: int = 12,
           each: int = 6, keep: int = 400, tol: float = 1e-4, seconds: float = 600.0,
           patience: int = 2, depth: int | None = None, threads: int = 3, late: int = 0,
           look: int = 60, log=lambda text: None) -> Result:
    """Find a condition for the sketch with the given constants (such as a queue size), for
    programs whose decisions come `late` steps after they saw the queues. The bound of the
    result is for programs that are at least that late."""
    began = time.time()
    text = set_constants(spec.program.read_text(), constants or {})
    gap, = [g for g in spec.gaps if "forms" in spec.gaps[g]]
    limit = (spec.hardware.get(hardware) or {}).get("comparisons", 99)
    depth = min(depth or spec.gaps[gap].get("depth", 1), limit)
    atoms = comparisons(spec, gap, hardware)
    # Group the atoms by the code of the other gaps they come with.
    groups: dict[tuple, list[Cond]] = {}
    plain = [a for a in atoms
             if not any(spec.symbols[s].get("written_by") for s in a.reads)]
    for a in atoms:
        for c in completions(spec, gap, a, hardware):
            groups.setdefault(tuple((g, t) for g, t in c["code"].items() if g != gap),
                              []).append(a)
    per = _objective(spec).per
    work = []
    piped = pipeline_of(spec, hardware) is not None
    many = (16 if piped else 4) * each                   # many candidates will not fit
    for code, own in groups.items():
        own = list(dict.fromkeys([*own, *plain]))
        if piped:                                        # a part needs no more than the whole
            steps = [place(spec, {gap: a.code, **dict(code)}, hardware) for a in own]
            own = [a for a, d in zip(own, steps) if d is not None and d <= late]
            if not own:
                continue
        symbols = sorted(set().union(*(a.reads for a in own)))
        sk = skeleton(spec, text, dict(code), gap, symbols, tol, late)
        consts = {k: v for k, v in sk.grid.reader.consts.items()}
        F = np.stack([_holds(sk, spec, a, consts) for a in own]).astype(np.float32)
        _, first = np.unique(F.astype(bool), axis=0, return_index=True)
        own, F = [own[i] for i in sorted(first)], F[sorted(first)]
        work.append({"sk": sk, "atoms": own, "F": F, "mix": [sk.start], "best": {},
                     "consts": consts})
        log(f"  other gaps {dict(code)}: {len(own)} comparisons, {F.shape[1]} classes, "
            f"no program below {sk.bound / per:.4g}  [{time.time() - began:.0f} s]")
    if not work:
        return Result([], np.nan, 0, time.time() - began)
    bound = min(x["sk"].bound for x in work) / per
    rows, seen, scored, trace, stale = [], set(), 0, [], 0
    pool = ThreadPoolExecutor(threads)
    top = np.inf

    def run(job):
        """The program's proved cost, its frequencies, and its own regrets."""
        x, t, c, code = job
        sk = x["sk"]
        g, pick = sk.grid, np.zeros(sk.V.size, dtype=bool)
        pick[sk.free] = _holds(sk, spec, c, x["consts"])[sk.of]
        moves = g.choose(pick.reshape(sk.V.shape))
        _, hi, V = g.solve(moves, sk.V, tol=tol, above=3 * top, most=5000)
        D = A = None
        if hi <= 3 * top:
            D = g.frequencies(moves, tol=1e-6, most=5000).ravel()[sk.free]
            A = (g.after(V, g.to[1]) - g.after(V, g.to[0])).ravel()[sk.free]
        return {"cond": c, "code": code, "proved": hi / per, "tree": t}, D, A

    def fresh(x, trees, most):
        """Jobs for the first `most` trees that have not been evaluated and fit the hardware."""
        out = []
        for t in trees:
            t = simplify(t, x["F"])
            c = _cond(t, x["atoms"])
            code = {gap: c.code, **x["sk"].code}
            key = tuple(sorted(code.items()))
            if key not in seen and len(out) < most:
                seen.add(key)
                if not piped or place(spec, code, hardware) == late:
                    out.append((x, t, c, code))
        return out
    for r in range(rounds):
        before = {n: z["proved"] for n, z in _by_size(rows).items()}
        for x in work:
            sk, m = x["sk"], len(next(iter(x["sk"].table.values())))
            # Weights: all frequencies so far, and those of the best program of each size, with
            # the regret of the best choices and with that program's own values.
            weights = [(np.mean(x["mix"], axis=0) * sk.regret, range(1, depth + 1))]
            for size, b in x["best"].items():
                weights += [(b["D"] * sk.regret, [size]), (b["D"] * b["A"], [size])]
            batch = []
            for w, sizes in weights:
                got, n = propose(np.bincount(sk.of, w, m), x["F"], max(sizes), keep, many)
                scored += n
                for size in sizes:
                    batch += fresh(x, [t for _, t in got[size]], max(1, each // depth))
            top = min((z["proved"] for z in rows), default=np.inf) * per
            for row, D, A in pool.map(run, batch):
                rows.append(row)
                if D is not None:
                    x["mix"].append(D)
                    size = row["cond"].comparisons
                    if size not in x["best"] or row["proved"] < x["best"][size]["proved"]:
                        x["best"][size] = dict(row, D=D, A=A)
            x["mix"] = x["mix"][:1] + x["mix"][1:][-20:]
        if not rows:
            break
        rows.sort(key=lambda z: (z["proved"], z["cond"].size))
        trace.append({"round": r + 1, "evaluated": len(rows), "scored": scored,
                      "best": rows[0]["proved"], "seconds": round(time.time() - began, 1)})
        log(f"  round {r + 1}: {len(rows)} evaluated, {scored:,} scored, best "
            f"{rows[0]['proved']:.5g} = {rows[0]['proved'] / bound:.3f}x the bound  "
            f"{rows[0]['cond'].code}  [{time.time() - began:.0f} s]")
        better = any(z["proved"] < 0.999 * before.get(n, np.inf)
                     for n, z in _by_size(rows).items())
        stale = 0 if better else stale + 1
        if stale >= patience or time.time() - began > seconds:
            break
    starts = [(x, b) for x in work for b in x["best"].values()]
    for x, b in sorted(starts, key=lambda z: z[1]["proved"])[:2 if look else 0]:
        m = len(next(iter(x["sk"].table.values())))
        while time.time() - began < 1.5 * seconds:
            w = np.bincount(x["sk"].of, b["D"] * b["A"], m).astype(np.float32)
            near = around(b["tree"], w, x["F"], depth, 4 * look)
            scored += len(x["F"]) * (2 * len(_nodes(b["tree"])) + len(_leaves(b["tree"])))
            top = b["proved"] * per
            done = [(dict(row, D=D, A=A)) for row, D, A in pool.map(run, fresh(x, near, look))]
            rows += [{k: v for k, v in z.items() if k not in "DA"} for z in done]
            new = min(done, key=lambda z: z["proved"], default=b)
            if new["proved"] >= b["proved"]:
                break
            b = new
            trace.append({"round": len(trace) + 1, "evaluated": len(rows), "scored": scored,
                          "best": min(z["proved"] for z in rows),
                          "seconds": round(time.time() - began, 1)})
            log(f"  near it: {len(rows)} evaluated, best {b['proved']:.5g} = "
                f"{b['proved'] / bound:.3f}x  {b['cond'].code}  [{time.time() - began:.0f} s]")
    rows.sort(key=lambda z: (z["proved"], z["cond"].size))
    return Result(rows, bound, scored, time.time() - began, trace)

