"""Code holes: gaps in a Buffy program that certsyn fills with program text.

A sketch is a Buffy program with gaps written `??NAME`. A gap can stand for a condition, an
expression or statements, so it can change what the program keeps in its registers as well as
what it sends. The specification describes what may go into the gaps:

  - `[symbols]`: the quantities the code may read, each with its Buffy text and the class of
    hardware access it needs (`reads`);
  - `[gap.NAME]` with `forms`: a condition built from comparisons such as `{q1} < {q0} + {k}`,
    joined by && and ||;
  - `[gap.NAME]` with `options`: a fixed list of statements;
  - `[hardware.NAME]`: what one kind of hardware offers. `offers` lists the access classes a
    program may use, and `comparisons` how many comparisons a condition may have. `stages`,
    `reads`, `per_stage`, `registers`, `depth`, `memory` and `pace` describe a pipeline
    (pipeline.py): a program that does not fit into it is dropped before it is compiled, and
    one that needs more stages than `pace` is evaluated with its decisions delayed.

A form or an option can also be a table of gaps and code. One choice then fills several gaps
together, which is how the search picks between ways of structuring a program.

The grammar is closed: every identifier in a form is a declared symbol, so a program for given
hardware cannot read anything that hardware does not provide.

The search is a beam search over the size of the condition. Every completed program is compiled
by Buffy, its probability holes (policy.py) are fitted, and its costs are proved with *table
certificates*: F is the solution of Poisson's equation c + P F - F = g, one number per state,
from a sparse linear solve. The solve is not trusted. The checker of certify.py tests the same
inequality in every state as it does for a template certificate, so every bound is a proof.

Table certificates need one equation per state. Template certificates (certify.py) have a fixed
number of coefficients, which is what a symbolic checker needs; `prove_template` finds one for
a finished program.
"""

from __future__ import annotations

import copy
import itertools
import re
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .certify import verify
from .model import Kernel
from .pipeline import Hardware, delay, emit, layout, same_chain
from .policy import AffineKernel, _costs, _run_lps, affine_kernel, sqp_step

GAP = re.compile(r"\?\?([A-Za-z_]\w*)")
SLOT = re.compile(r"\{(\w+)\}")


# --- program text ---------------------------------------------------------------------------

def fill(text: str, code: dict[str, str]) -> str:
    """The sketch with its gaps replaced by code. Comments are left alone. Raises if a gap has
    no code. Code may contain gaps itself."""
    def line(s):
        body, sep, comment = s.partition("//")
        for _ in range(5):
            missing = set(GAP.findall(body)) - set(code)
            if missing:
                raise ValueError(f"no code for gaps {sorted(missing)}")
            body = GAP.sub(lambda m: code[m.group(1)], body)
        return body + sep + comment
    return "\n".join(line(s) for s in text.split("\n"))


def set_constants(text: str, values: dict[str, float]) -> str:
    """Write constants' values into the program text."""
    for name, v in values.items():
        text, n = re.subn(rf"(?m)^(\s*const\s+{name}\s*=\s*)[^;]+;", rf"\g<1>{v:g};", text)
        if n != 1:
            raise ValueError(f"constant {name} is declared {n} times")
    return text


# --- grammar --------------------------------------------------------------------------------

@dataclass(frozen=True)
class Cond:
    """A condition: its Buffy text (or a tuple of gaps and their code), the same condition over
    the chain's state variables (None if a symbol has none), the symbols it reads, and its
    size."""
    code: str | tuple
    state: str | None
    reads: frozenset
    size: int
    parts: tuple                       # (form, its constants) of each comparison
    ops: tuple = ()                    # the connectives between them, applied left to right

    @property
    def comparisons(self) -> int:
        return len(self.parts)


def _symbols(spec, text: str, constants=()) -> list[str]:
    names = [s for s in SLOT.findall(text) if s not in constants]
    unknown = [s for s in names if s not in spec.symbols]
    # Constants of the program are upper case; every other identifier must be a symbol.
    loose = [w for w in re.findall(r"[A-Za-z_]\w*", SLOT.sub(" ", text))
             if not w.isupper() and w not in ("min", "max")]
    if unknown or loose:
        raise ValueError(f"{text!r} uses {unknown + loose}, which [symbols] does not declare")
    return names


def comparison(spec, form, k=0) -> Cond:
    """A form with its constants: a number for `{k}`, or a tuple of names and numbers."""
    ks = dict(k) if isinstance(k, tuple) else {"k": k}
    parts = dict(form) if isinstance(form, tuple) else {"": form}
    code, names, size = {}, [], 0
    for g, text in parts.items():
        used = _symbols(spec, text, ks)
        code[g] = text.format(**ks, **{s: spec.symbols[s]["code"] for s in used})
        names += used
        size += len(re.findall(r"\w+|[<>=!]=?|&&|\|\||[+*-]", SLOT.sub("x", text)))
    state = None
    if "" in parts and all("state" in spec.symbols[s] for s in names):
        state = _python(form.format(**ks, **{s: spec.symbols[s]["state"] for s in names}))
    return Cond(code[""] if "" in code else tuple(code.items()), state, frozenset(names), size,
                ((form, k),))


def _python(text: str) -> str:
    """Buffy's && and || as numpy's & and |, with every comparison in parentheses."""
    parts = re.split(r"(&&|\|\|)", text)
    return "".join({"&&": " & ", "||": " | "}.get(p, f"({p.strip()})") for p in parts)


def join(a: Cond, b: Cond, op: str) -> Cond:
    """`a op b`, for a single comparison b."""
    state = None
    if a.state and b.state:
        state = f"({a.state}) {op[0]} ({b.state})"
    return Cond(f"({a.code}) {op} ({b.code})", state, a.reads | b.reads,
                a.size + b.size + 1, a.parts + b.parts, (*a.ops, op))


def nudge(spec, c: Cond, step: int) -> list[Cond]:
    """The condition with one of its constants moved by `step` either way."""
    out = []
    for i, (form, k) in enumerate(c.parts):
        moved = ([tuple((n, x + d * (n == m)) for n, x in k) for m, _ in k for d in (-step, step)]
                 if isinstance(k, tuple) else
                 [k + d for d in (-step, step)] if "{k}" in form else [])
        for new_k in moved:
            parts = [comparison(spec, f, new_k if j == i else x)
                     for j, (f, x) in enumerate(c.parts)]
            new = parts[0]
            for op, b in zip(c.ops, parts[1:]):
                new = join(new, b, op)
            out.append(new)
    return out


def allowed(spec, hardware: str | None, symbols, needs: str | None = None) -> bool:
    """Whether the hardware offers every access class the symbols (and the form) need."""
    if hardware is None:
        return True
    ok = (None, *spec.hardware[hardware].get("offers", []))
    return needs in ok and all(spec.symbols[s].get("reads") in ok for s in symbols)


def comparisons(spec, gap: str, hardware: str | None) -> list[Cond]:
    """Every form of the grammar with every constant, as far as the hardware can read what it
    needs. A form with a table of gaps lists its constants under `constants`."""
    out = []
    for f in spec.gaps[gap]["forms"]:
        if "fill" in f:
            form = tuple(f["fill"].items())
            axes = [[(n, x) for x in xs] for n, xs in f["constants"].items()]
            ks = list(itertools.product(*axes))
        else:
            lo, hi, step = f.get("k", [0, 0, 1])
            form, ks = f["text"], range(lo, hi + 1, step)
        for k in ks:
            c = comparison(spec, form, k)
            if allowed(spec, hardware, c.reads, f.get("needs")):
                out.append(c)
    return out


def completions(spec, gap: str, cond: Cond, hardware: str | None) -> list[dict]:
    """The condition with every choice for the other gaps. A register written by a gap
    (`written_by`) is maintained exactly when the condition reads it: otherwise that gap
    takes its first option."""
    choices = []
    for g in (g for g in spec.gaps if g != gap):
        opts = spec.gaps[g]["options"]
        read = any(spec.symbols[s].get("written_by") == g for s in cond.reads)
        keep = []
        for o in opts[1:] if read else opts[:1]:
            o = o if isinstance(o, dict) else {g: o}
            names = {t: _symbols(spec, t) for t in o.values()}
            if allowed(spec, hardware, itertools.chain(*names.values())):
                keep.append({h: t.format(**{s: spec.symbols[s]["code"] for s in names[t]})
                             for h, t in o.items()})
        choices.append(keep)
    own = {gap: cond.code} if isinstance(cond.code, str) else dict(cond.code)
    return [{"cond": cond, "code": {**own, **{h: t for o in pick for h, t in o.items()}}}
            for pick in itertools.product(*choices)]


def pipeline_of(spec, hardware: str | None) -> Hardware | None:
    """The pipeline the hardware describes, if it does."""
    limits = {f.name for f in fields(Hardware)}
    given = {k: v for k, v in spec.hardware.get(hardware, {}).items() if k in limits}
    return Hardware(**given) if given else None


def _method(sketch: str) -> str:
    """The method that contains the gaps."""
    body = re.sub(r"//[^\n]*", lambda m: " " * len(m.group(0)), sketch)
    first = GAP.search(body).start()
    return re.findall(r"(?m)^(\w+)\s*\([^)]*\)\s*\{", body[:first])[-1]


def place(spec, code: dict[str, str], hardware: str | None) -> int | None:
    """The delay in steps with which the completed program's decisions are carried out on the
    hardware's pipeline, or None if the program does not fit."""
    hw = pipeline_of(spec, hardware)
    if hw is None:
        return 0
    sketch = spec.program.read_text()
    la, _ = layout(fill(sketch, code), _method(sketch), hw, spec.policy.get("holes", ()))
    return None if la is None else delay(la, hw)


def delayed(sketch: str, text: str, late: int, holes=()) -> str:
    """The completed program with its decisions carried out `late` steps after they are made.
    This does not depend on how the program is laid out, so any layout serves."""
    if not late:
        return text
    name = _method(sketch)
    la, why = layout(text, name, Hardware(registers=99, depth=99), holes)
    if la is None:
        raise ValueError("; ".join(why))
    return emit(text, name, la, late)


# --- one completed program --------------------------------------------------------------------

def solve(k: Kernel, costs: dict[str, np.ndarray]):
    """The stationary distribution pi, and for each cost c the solution h of Poisson's
    equation c + P h - h = pi c, from one sparse LU factorisation."""
    n = k.n
    A = (k.P - sp.identity(n, format="csr")).tolil()
    A[:, n - 1] = np.ones((n, 1))
    lu = spla.splu(A.tocsc())
    e = np.zeros(n)
    e[-1] = 1.0
    pi = lu.solve(e, "T")
    hs = {}
    for name, c in costs.items():
        h = -lu.solve(c)
        h[-1] = 0.0
        hs[name] = h
    return pi, hs


def table_certificates(k: Kernel, spec) -> dict[str, dict]:
    """Every cost's proved bound {"g": bound, "F": certificate}, with F from the solve and the
    bound from the checker."""
    costs = {c.name: c.vector(k) for c in spec.costs}
    _pi, hs = solve(k, costs)
    out = {}
    for c in spec.costs:
        g, _err, _r = verify(k.P, costs[c.name], hs[c.name])
        out[c.name] = {"g": g / c.per, "F": hs[c.name]}
    return out


def exact(ak: AffineKernel, spec, H) -> tuple[dict, dict]:
    """Each cost's long-run value at policy H and its gradient in the holes, which along hole
    k is pi (dc/dH_k + D_k h). Used to fit the holes; not a proof."""
    k = ak.at(H)
    dh = np.asarray(H, dtype=float) - ak.h0
    costs = _costs(ak, spec)
    pi, hs = solve(k, {n: c.c0 + c.dc @ dh for n, c in costs.items()})
    g, grad = {}, {}
    for n, c in costs.items():
        g[n] = max(float(pi @ (c.c0 + c.dc @ dh)) / c.per, 1e-300)
        grad[n] = np.array([pi @ (c.dc[:, i] + D @ hs[n]) for i, D in enumerate(ak.D)]) / c.per
    return g, grad


def fit(ak: AffineKernel, spec, start, limits: dict | None = None, decimals: int = 4,
        max_solves: int = 60) -> dict:
    """The probabilities minimising the objective with every requirement under its limit: the
    trust-region search of policy.py with computed costs in place of certificates. Local; call
    it from several starts."""
    s = copy.copy(spec)
    s.require = dict(limits or spec.require)

    def worst(g):
        return max((g[m] / x for m, x in s.require.items()), default=0.0)

    H = np.asarray(start, dtype=float)
    g, grad = exact(ak, s, H)
    tr, solves = 0.3, 1
    while len(H) and tr >= 10.0 ** -decimals and solves < max_solves:
        ok = worst(g) <= 1
        Hn = sqp_step(ak, s, {m: {"g": v} for m, v in g.items()}, H, 2 if ok else 1, tr, grad,
                      dict.fromkeys(s.require, 1e-5), decimals)
        if Hn is None:
            tr /= 2
            continue
        gn, gradn = exact(ak, s, Hn)
        solves += 1
        okn = worst(gn) <= 1
        better = (gn[s.minimise] < g[s.minimise] * (1 - 1e-5) if ok else worst(gn) < worst(g))
        if (okn and not ok) or (okn == ok and better):
            H, g, grad, tr = Hn, gn, gradn, min(2 * tr, 1.0)
        else:
            tr /= 2
    return {"H": H, "costs": g, "feasible": worst(g) <= 1, "solves": solves}


def best_fit(ak: AffineKernel, spec, limits: dict | None = None, starts=None) -> dict:
    starts = starts or spec.policy.get("starts", [[0.5] * len(ak.holes)])
    fits = [fit(ak, spec, x, limits) for x in starts]
    good = [f for f in fits if f["feasible"]]
    return min(good, key=lambda f: f["costs"][spec.minimise]) if good else fits[0]


def _complete(spec, cand: dict, folder: Path):
    """The specification with the completed program in place of the sketch."""
    s = copy.copy(spec)
    folder.mkdir(parents=True, exist_ok=True)
    s.program = folder / f"{spec.program.stem}.buffy"
    sketch = spec.program.read_text()
    s.program.write_text(delayed(sketch, fill(sketch, cand["code"]), cand.get("delay", 0),
                                 spec.policy.get("holes", ())))
    return s


def _evaluate(args) -> dict:
    """Compile one completed program, fit its probabilities, and prove its costs."""
    spec, cand = args
    t0 = time.time()
    tmp = Path(tempfile.mkdtemp(prefix="certsyn-"))
    row = dict(cand, H={}, proved=None, feasible=False)
    try:
        s = _complete(spec, cand, tmp)
        holes = list(s.policy.get("holes", []))
        if holes:
            ak = affine_kernel(s.kernel, holes, check=False)
            H = best_fit(ak, s)["H"]
            row["H"] = dict(zip(holes, H.tolist()))
            k = ak.at(H)
        else:
            k = s.kernel({})
        row["states"] = k.n
        row["proved"] = {n: c["g"] for n, c in table_certificates(k, s).items()}
        row["feasible"] = all(row["proved"][n] <= x for n, x in s.require.items())
    except (RuntimeError, ValueError) as e:       # does not compile, or no affine form
        row["error"] = str(e)[:300]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    row["seconds"] = time.time() - t0
    return row


def value(spec, row: dict) -> float:
    return row["proved"][spec.minimise] if row["feasible"] else float("inf")


# --- search ---------------------------------------------------------------------------------

@dataclass
class Search:
    rows: list[dict]                  # every program tried, best first
    best: dict                        # the smallest program within `tie` of the best
    seconds: float
    trace: list[dict] = field(default_factory=list)


def search(spec, hardware: str | None = None, workers: int = 4, log=print,
           bound: float = 0.0, known: dict | None = None) -> Search:
    """Beam search over the size of the condition. Level 1 tries every single comparison; each
    further level joins the `beam` best conditions with single comparisons, by && and by ||.
    After every level, constants of the best conditions are moved by each step in `refine`, as
    long as that improves the best by at least 0.1%.
    A completed program is ranked by its proved objective, and must have every requirement
    proved. The search stops early when the best is within `tie` of `bound`, a lower bound
    over all programs (bound.py). `known` keeps evaluated programs for searches on other
    hardware."""
    gaps = [g for g in spec.gaps if "forms" in spec.gaps[g]]
    if len(gaps) != 1:
        raise ValueError("one gap with `forms` is supported, plus any number with `options`")
    gap, table = gaps[0], spec.gaps[gaps[0]]
    depth = min(table.get("depth", 1), (spec.hardware.get(hardware) or {}).get("comparisons", 99))
    beam, tie, t0 = table.get("beam", 6), table.get("tie", 0.01), time.time()
    seen: dict[tuple, dict] = {}
    known = {} if known is None else known
    trace = []

    def ranked():
        return sorted(seen.values(), key=lambda r: (value(spec, r), r["cond"].size))

    def leaders():
        """The best single comparison of each form."""
        by = {}
        for r in ranked():
            if r["cond"].comparisons == 1 and r["feasible"]:
                by.setdefault(r["cond"].parts[0][0], r["cond"])
        return list(by.values())

    def top(most: int):
        """The best conditions. Programs with the same states and proved costs behave the same,
        so only the smallest of them is kept."""
        out = {}
        for r in ranked():
            if r["feasible"] and r["cond"].comparisons <= most:
                same = (r["states"], *(f"{g:.9e}" for g in r["proved"].values()))
                if same not in out or r["cond"].size < out[same].size:
                    out[same] = r["cond"]
        return list(out.values())[:beam]

    dropped: set[tuple] = set()

    def done():
        return value(spec, ranked()[0]) <= bound * (1 + tie)

    with ProcessPoolExecutor(workers) as ex:
        def run(conds, label):
            new, unfit = {}, 0
            for c in conds:
                for cand in completions(spec, gap, c, hardware):
                    key = tuple(sorted(cand["code"].items()))
                    if key in seen or key in new or key in dropped:
                        continue
                    late = place(spec, cand["code"], hardware)
                    if late is None:
                        dropped.add(key)
                        unfit += 1
                    else:
                        new[key] = dict(cand, delay=late)
            todo = {key: c for key, c in new.items() if (key, c["delay"]) not in known}
            for key, r in zip(todo, ex.map(_evaluate, [(spec, c) for c in todo.values()],
                                           chunksize=max(1, len(todo) // (8 * workers)))):
                known[key, r["delay"]] = r
            seen.update({key: known[key, c["delay"]] for key, c in new.items()})
            best = value(spec, ranked()[0]) if seen else float("inf")
            trace.append({"step": label, "programs": len(new), "do_not_fit": unfit,
                          "best": best, "seconds": round(time.time() - t0, 1)})
            log(f"  {label}: {len(new)} programs ({unfit} more do not fit), best {best:.4g}  "
                f"[{time.time() - t0:.0f}s]")

        first = comparisons(spec, gap, hardware)
        for level in range(1, depth + 1):
            if level == 1:
                run(first, "1 comparison")
                if not seen:
                    raise ValueError(f"no program of the grammar fits the hardware {hardware}")
            else:
                run([join(a, b, op) for a in top(level - 1) for b in first
                     for op in ("&&", "||") if b.code != a.code], f"{level} comparisons")
            for step in table.get("refine", []):
                before = float("inf")
                while value(spec, ranked()[0]) < 0.999 * before and not done():
                    before = value(spec, ranked()[0])
                    pool = leaders() if level == 1 else top(level)
                    run([n for c in pool for n in nudge(spec, c, step)],
                        f"{level} comparison{'s' * (level > 1)}, constants +- {step}")
            if done():
                log("  within the tie margin of the lower bound over all programs: stop")
                break

    rows = ranked()
    near = [r for r in rows if value(spec, r) <= value(spec, rows[0]) * (1 + tie)] or rows[:1]
    best = min(near, key=lambda r: (r["cond"].size, value(spec, r)))
    return Search(rows, best, time.time() - t0, trace)


# --- the finished program -------------------------------------------------------------------

def finish(spec, row: dict, path: Path, note: str = "", hardware: str | None = None) -> dict:
    """Write the finished program, with its code and constants in place, compile that file, and
    prove its costs on the chain Buffy builds for it. For a pipeline, the file holds the
    program stage by stage. Without the delay, its chain must equal that of the program before
    the rewriting; the bounds are proved with the delay. Returns the proved bounds."""
    sketch = spec.program.read_text()
    text = set_constants(fill(sketch, row["code"]), row["H"])
    text = re.sub(r"(?m)^[ \t]+\n", "", text)             # lines left empty by an unused gap

    def write(text):
        body = text[re.search(r"(?m)^(const|packet)\b", text).start():]
        path.write_text("".join(f"// {s}".rstrip() + "\n" for s in note.splitlines()) + "\n" +
                        body)

    write(text)
    s = copy.copy(spec)
    s.program = path
    k = s.kernel({})
    out = {}
    if hw := pipeline_of(spec, hardware):
        la, why = layout(text, _method(sketch), hw)
        if la is None:
            raise ValueError(f"the finished program does not fit: {'; '.join(why)}")
        write(emit(text, _method(sketch), la))
        staged = s.kernel({})
        if not same_chain(k, staged):
            raise ValueError("the staged program behaves differently")
        late = row.get("delay", 0)
        if delay(la, hw) > late:
            raise ValueError(f"the finished program is {delay(la, hw)} steps late, not {late}")
        if late:
            write(emit(text, _method(sketch), la, late))
            staged = s.kernel({})
        k, out = staged, {"pipeline": dict(la.summary(), delay=late)}
    certs = table_certificates(k, s)
    pi, _ = solve(k, {})
    return {"states": k.n, "proved": {n: c["g"] for n, c in certs.items()},
            "computed": {c.name: float(pi @ c.vector(k)) / c.per for c in s.costs}, **out}


def prove_template(spec, row: dict, thetas: dict[str, list[float]], workers: int = 3,
                   rounds: int = 6, log=print) -> dict:
    """Template certificates for a completed program. The truth value of the filled condition
    is a mode of the template, so the certificate has separate pieces where it holds and where
    it fails. When a requirement's template bound comes out above its limit, the probabilities
    are fitted again with the target lowered by the same factor and 2% more."""
    tmp = Path(tempfile.mkdtemp(prefix="certsyn-"))
    try:
        s = _complete(spec, row, tmp)
        s.derived = dict(spec.derived, CELL=row["cond"].state)
        s.modes = [*spec.modes, "CELL"]
        ak = affine_kernel(s.kernel, list(s.policy["holes"]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    by_name = {c.name: c for c in s.costs}
    limits, t0 = dict(s.require), time.time()
    H = np.array([row["H"][h] for h in ak.holes])
    for r in range(rounds):
        k = ak.at(H)
        true, _ = exact(ak, s, H)
        # A cost far below its limit is scaled by the limit: a bound that tight is not needed.
        guess = {n: max(true[n], 1e-3 * s.require.get(n, 0.0)) for n in by_name}
        jobs = [(by_name[n], th, guess[n]) for n in s.require for th in thetas[n]]
        got = {}
        for (c, th, _g), e in zip(jobs, _run_lps(k, s, jobs, workers)):
            if c.name not in got or e["g"] < got[c.name]["g"]:
                got[c.name] = e
        log(f"  round {r + 1}: " + ", ".join(
            f"{n} {e['g']:.3e} ({e['g'] / true[n]:.2f}x)" for n, e in got.items())
            + f"  [{time.time() - t0:.0f}s]")
        over = {n: e["g"] / s.require[n] for n, e in got.items() if e["g"] > s.require[n]}
        if not over:
            break
        for n, x in over.items():
            limits[n] *= 0.98 / x
        H = best_fit(ak, s, limits, [H])["H"]
    o = s.minimise
    jobs = [(by_name[o], th, true[o]) for th in thetas[o]]
    got[o] = min(_run_lps(k, s, jobs, workers), key=lambda e: e["g"])
    log(f"  {o} {got[o]['g']:.3e} ({got[o]['g'] / true[o]:.2f}x)  [{time.time() - t0:.0f}s]")
    return {"H": dict(zip(ak.holes, H.tolist())), "rounds": r + 1, "met": not over,
            "template": {n: e["g"] for n, e in got.items()}, "true": true,
            "thetas": {n: e["theta"] for n, e in got.items()}, "check_error": ak.check_error,
            "seconds": round(time.time() - t0, 1)}
