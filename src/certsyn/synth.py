"""Hole search: synthesise Buffy constants together with certificates for a specification.

A specification names
  - the program and its holes (Buffy constants with candidate values),
  - the costs to certify: stationary tails P(q >= b) or the long-run average of a Buffy reward
    (for example drops per step), optionally divided by a known rate (drops / arrivals),
  - requirements (certified cost <= bound) and an objective (a cost to minimise).

Every candidate is compiled, every cost certified, and the candidate is accepted only on the
strength of its certificates. Holes are searched one coordinate at a time over their candidate
values; this is the outer search of the proposal, without the bilinear LP refinement.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .basis import build_basis, grid_basis
from .certify import Certificate, certify, certify_tuned
from .model import Kernel, build, lump


@dataclass
class CostSpec:
    name: str
    tail: str | None = None          # queue variable for a tail cost P(q >= at)
    at: int | None = None
    reward: str | None = None        # Buffy reward for an average cost
    per: float = 1.0                 # divide the certified value by this (e.g. an arrival rate)
    queue: str | None = None         # queue whose decay rate is tuned for a reward cost
    split: str | int | None = None   # region boundary of the target (default: 2 below its top)
    support: list[str] | None = None  # other template coordinates (default: the spec's queues)
    fine: str | None = None          # grid templates: the coordinate kept at knot spacing 1

    def vector(self, k: Kernel) -> np.ndarray:
        if self.tail is not None:
            return (k.var(self.tail) >= self.at).astype(float)
        return k.rewards[self.reward]

    def target(self) -> str:
        return self.tail or self.queue

    def split_at(self, k: Kernel) -> int:
        if self.tail is not None:
            return int(self.at)
        if self.split is not None:
            return int(_eval(self.split, k))
        return k.cap(self.queue) - 2          # drops happen at the top of the buffer


@dataclass
class Spec:
    program: Path
    holes: dict[str, list]
    queues: list[str]
    modes: list[str]
    thetas: list[float]
    costs: list[CostSpec]
    require: dict[str, float]
    minimise: str | None
    search: dict = field(default_factory=dict)
    lump: list[str] = field(default_factory=list)     # variables the future does not read
    variants: list[dict] = field(default_factory=list)  # named assignments of the other holes
    template: dict = field(default_factory=dict)       # the [template] table as written
    derived: dict[str, str] = field(default_factory=dict)  # name -> expression over state
    policy: dict = field(default_factory=dict)         # [policy]: probability holes (policy.py)
    symbols: dict = field(default_factory=dict)        # [symbols], [gap.NAME] and
    gaps: dict = field(default_factory=dict)           # [hardware.NAME]: code holes
    hardware: dict = field(default_factory=dict)       # (sketch.py)
    bound: dict = field(default_factory=dict)          # [bound]: the free decision (bound.py)

    def kernel(self, consts: dict, workdir: Path | None = None) -> Kernel:
        """Build the candidate's chain, lump it, and add the derived coordinates."""
        k = build(self.program, consts, workdir)
        if self.lump:
            drop = [v for v in k.vars if any(v.startswith(p) for p in self.lump)]
            k, _cls = lump(k, drop)
        add_derived(k, self.derived)
        return k

    @staticmethod
    def load(path: str | Path) -> "Spec":
        path = Path(path)
        d = tomllib.loads(path.read_text())
        t = d.get("template", {})
        return Spec(
            program=(path.parent / d["program"]).resolve(),
            holes=d.get("holes", {}),
            queues=t.get("queues", t.get("grid", [])),
            modes=t.get("modes", []),
            thetas=t.get("thetas", [0.05, 0.3, 1.0]),
            costs=[CostSpec(**c) for c in d["cost"]],
            require={r["cost"]: float(r["max"]) for r in d.get("require", [])},
            minimise=d.get("objective", {}).get("minimise"),
            search=d.get("search", {}),
            lump=d.get("lump", {}).get("prefixes", []),
            derived=d.get("derived", {}),
            variants=d.get("variant", []),
            template=t,
            policy=d.get("policy", {}),
            symbols=d.get("symbols", {}),
            gaps=d.get("gap", {}),
            hardware=d.get("hardware", {}),
            bound=d.get("bound", {}),
        )


def _eval(expr, k: Kernel):
    """Evaluate an expression over the state variables (arrays), the program constants of
    this candidate and numpy's `where`, `minimum`, `maximum`."""
    if isinstance(expr, (int, float)):
        return expr
    ns = {"where": np.where, "minimum": np.minimum, "maximum": np.maximum}
    ns.update(k.consts)
    ns.update(k.vars)
    return eval(expr, {"__builtins__": {}}, ns)


def add_derived(k: Kernel, derived: dict[str, str]) -> None:
    """Derived coordinates (for example the total occupancy of a shared buffer, or the
    quantity an admission guard compares) become template coordinates like any queue."""
    for name, expr in derived.items():
        v = np.broadcast_to(np.asarray(_eval(expr, k)), (k.n,)).astype(np.int64)
        k.vars[name] = v
        k.ranges[name] = (int(v.min()), int(v.max()))


def cost_basis(k: Kernel, spec: Spec, cost: CostSpec, theta: float | None = None,
               compact: bool = False):
    """The template certify_cost uses for `cost`: a grid template, or exponentials with the
    tuned decay rate `theta` for the cost's target queue. `compact` leaves out the extra
    region boundaries of `[template] splits` (a template about 3.5x smaller)."""
    if spec.template.get("kind") == "grid":
        steps = {q: 1 for q in [cost.fine] if q}
        return grid_basis(k, spec.template["grid"], steps, spec.modes,
                          int(spec.template.get("grid_step", 2)))
    target = cost.target()
    split = cost.split_at(k)
    others = [q for q in (cost.support or spec.queues) if q != target]
    queues = [target] + others
    # The target queue gets the full feature set; the other queues a support set (emptiness,
    # a linear term, a few exponentials): they enter the target's value function only through
    # how often the target is served. Extra region boundaries (`[template] splits`, for
    # example a policy's threshold) apply to every queue.
    support = spec.search.get("support_thetas", [0.3])
    extra = {} if compact else {q: [int(_eval(x, k)) for x in xs]
                                for q, xs in spec.template.get("splits", {}).items()}
    splits = {q: sorted(set(([split] if q == target else []) + extra.get(q, [])))
              for q in queues}
    return build_basis(k, queues, modes=spec.modes, thetas=spec.thetas,
                       splits=splits, extra_thetas={target: [theta]} if theta else {},
                       queue_thetas={q: support for q in others},
                       knots={q: [0] for q in others})


def certify_cost(k: Kernel, spec: Spec, cost: CostSpec, theta_start=None,
                 grid: int = 8, refine: int = 6, stop_below: float | None = None,
                 give_up_above: float | None = None, lower: bool = False) -> Certificate:
    """Certify one cost. With `stop_below` (in the cost's own units, after division by `per`),
    the decay-rate search stops at the first certificate that meets it; with `give_up_above`,
    when the coarse grid's best certificate is still above that value.

    With `lower`, the certificate is a lower bound instead: for any F, the long-run average of
    c is at least min_s (c + PF - F)(s), which is the upper bound of cmax - c turned around.
    `stop_below` and `give_up_above` then read as "stop once the lower bound is at least" and
    "give up while it stays below"."""
    if lower:
        cmax = float(cost.vector(k).max())
        flipped = _Flipped(cost, cmax)
        cert = certify_cost(k, spec, flipped, theta_start, grid, refine,
                            None if stop_below is None else (cmax - stop_below * cost.per),
                            None if give_up_above is None else (cmax - give_up_above * cost.per))
        cert.g = (cmax - cert.g) / cost.per
        cert.info = dict(cert.info, bound="lower", divided_by=cost.per)
        return cert
    if spec.template.get("kind") == "grid":
        # Piecewise-linear template on a grid: no rates to tune, one LP per bound.
        basis = cost_basis(k, spec, cost)
        target = None if stop_below is None else stop_below * cost.per
        cert = certify(k.P, cost.vector(k), basis, cost.name, stop_below=target,
                       scale=1.0 / target if target and target > 0 else 1.0)
        cert.info = dict(cert.info, template="grid", thetas=None)
        if cost.per != 1.0:
            cert.g = cert.g / cost.per
            cert.info = dict(cert.info, divided_by=cost.per)
        return cert
    target = cost.target()

    def make_basis(th):
        return cost_basis(k, spec, cost, th[target])

    start = {target: theta_start} if theta_start else None
    cert, _th = certify_tuned(k.P, cost.vector(k), make_basis, [target], cost.name,
                              grid=grid, refine=refine, sweeps=1, start=start,
                              stop_below=None if stop_below is None else stop_below * cost.per,
                              give_up_above=None if give_up_above is None
                              else give_up_above * cost.per)
    if cost.per != 1.0:
        cert.g = cert.g / cost.per
        cert.info = dict(cert.info, divided_by=cost.per)
    return cert


@dataclass
class _Flipped:
    """The cost cmax - c, with per = 1: its upper bound is a lower bound of c."""
    base: CostSpec
    cmax: float

    @property
    def name(self) -> str:
        return self.base.name

    @property
    def per(self) -> float:
        return 1.0

    def vector(self, k: Kernel) -> np.ndarray:
        return self.cmax - self.base.vector(k)

    def target(self) -> str:
        return self.base.target()

    def split_at(self, k: Kernel) -> int:
        return self.base.split_at(k)

    @property
    def support(self):
        return self.base.support

    @property
    def fine(self):
        return self.base.fine


def evaluate(spec: Spec, consts: dict, workdir: Path | None = None,
             grid: int = 8, refine: int = 6, log=print,
             max_states: int | None = None) -> dict:
    t0 = time.time()
    k = spec.kernel(consts, workdir)
    if max_states is not None and k.n > max_states:
        row = {"holes": dict(consts), "states": k.n, "feasible": False, "status": "too large",
               "objective": float("inf"), "certified": {}, "lower": {}, "thetas": {},
               "seconds": round(time.time() - t0, 1)}
        log(json.dumps(row))
        return row
    give_up = float(spec.search.get("give_up", 2.0))
    certs: dict[str, Certificate] = {}
    lower: dict[str, float] = {}
    status = None
    # Requirements first, each certified only until it meets its bound. The first one that
    # cannot be met rules the candidate out, and nothing else is certified for it: the
    # objective is tightened only on candidates that meet every requirement.
    ok = True
    for c in spec.costs:
        if c.name in spec.require and c.name != spec.minimise:
            bound = spec.require[c.name]
            certs[c.name] = certify_cost(k, spec, c, grid=grid, refine=refine,
                                         stop_below=bound, give_up_above=give_up * bound)
            if certs[c.name].g > bound:
                ok = False
                # Can the violation itself be proved? A lower-bound certificate above the
                # bound rules the candidate out for certain, not just for want of a proof.
                if spec.search.get("prove_violations"):
                    lc = certify_cost(k, spec, c, grid=grid, refine=refine,
                                      stop_below=bound * (1 + 1e-9),
                                      give_up_above=bound / give_up, lower=True)
                    lower[c.name] = lc.g
                    status = "violates" if lc.g > bound else "undecided"
                break
    if ok:
        for c in spec.costs:
            if c.name not in certs:
                certs[c.name] = certify_cost(k, spec, c, grid=grid, refine=refine)
        ok = all(certs[n].g <= bound for n, bound in spec.require.items())
    if spec.minimise in spec.holes:
        obj = float(consts[spec.minimise]) if ok else float("inf")
    else:
        obj = certs[spec.minimise].g if ok and spec.minimise else (0.0 if ok else float("inf"))
    row = {"holes": dict(consts), "states": k.n, "feasible": ok, "objective": obj,
           "status": "feasible" if ok else (status or "undecided"),
           "certified": {c.name: certs[c.name].g if c.name in certs else None
                         for c in spec.costs},
           "lower": lower,
           "thetas": {n: c.info.get("thetas") for n, c in certs.items()},
           "seconds": round(time.time() - t0, 1)}
    log(json.dumps(row))
    return row


def _evaluate_quiet(args):
    spec, consts, workdir, grid, refine = args
    return evaluate(spec, consts, workdir, grid, refine, log=lambda s: None)


def synthesise(spec: Spec, workdir: Path | None = None, log=print,
               workers: int | None = None) -> dict:
    """Coordinate search over the holes' candidate values. Returns the best feasible
    candidate (by certified objective) and every evaluation. The candidates of one coordinate
    are independent and are certified in parallel (`workers` processes)."""
    if spec.minimise in spec.holes:
        return size(spec, workdir, log, workers)
    names = list(spec.holes)
    grid = int(spec.search.get("grid", 8))
    refine = int(spec.search.get("refine", 6))
    sweeps = int(spec.search.get("sweeps", 2 if len(names) > 1 else 1))
    workers = workers or int(spec.search.get("workers", min(4, os.cpu_count() or 1)))
    current = {h: spec.holes[h][len(spec.holes[h]) // 2] for h in names}
    seen: dict[tuple, dict] = {}
    # One BLAS thread per worker process: the workers already use the cores.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(var, "1")

    def run_all(cands):
        todo = [c for c in cands if tuple(c[h] for h in names) not in seen]
        if workers > 1 and len(todo) > 1:
            with ProcessPoolExecutor(max_workers=min(workers, len(todo))) as ex:
                rows = list(ex.map(_evaluate_quiet,
                                   [(spec, c, workdir, grid, refine) for c in todo]))
        else:
            rows = [_evaluate_quiet((spec, c, workdir, grid, refine)) for c in todo]
        for c, row in zip(todo, rows):
            seen[tuple(c[h] for h in names)] = row
            log(json.dumps(row))
        return [seen[tuple(c[h] for h in names)] for c in cands]

    def run(consts):
        return run_all([consts])[0]

    def violation(row):
        return max((row["certified"][n] / m for n, m in spec.require.items()
                    if row["certified"].get(n) is not None), default=0.0)

    def better(a, b):
        if a["feasible"] != b["feasible"]:
            return a["feasible"]
        if a["feasible"]:
            return a["objective"] < b["objective"]
        # Infeasible: prefer the smallest worst violation ratio among the certified costs.
        return violation(a) < violation(b)

    best = run(current)
    for _ in range(sweeps):
        for h in names:
            for cand in run_all([dict(current, **{h: v}) for v in spec.holes[h]]):
                if better(cand, best):
                    best = cand
            current = dict(best["holes"])
    return {"best": best, "evaluations": list(seen.values())}


def _walk(args):
    """One variant of a sizing search: try the sized hole's values in increasing order and
    stop at the first one whose requirements are all certified."""
    spec, variant, workdir, grid, refine, max_states = args
    rows = []
    hole = spec.minimise
    fixed = {kk: v for kk, v in variant.items() if kk != "name"}
    for size in sorted(spec.holes[hole]):
        consts = dict(fixed, **{hole: size})
        row = evaluate(spec, consts, workdir, grid, refine, log=lambda s: None,
                       max_states=max_states)
        row["variant"] = variant.get("name", json.dumps(fixed))
        rows.append(row)
        progress = os.environ.get("CERTSYN_PROGRESS")
        if progress:                                   # one line per candidate, as it ends
            with open(progress, "a") as f:
                f.write(json.dumps(row) + "\n")
        if row["feasible"] or row["status"] == "too large":
            break
    return rows


def size(spec: Spec, workdir: Path | None = None, log=print,
         workers: int | None = None) -> dict:
    """Sizing search: the objective is a hole (a buffer size, say). For every variant (an
    assignment of the other holes: a policy and its parameters), find the smallest certified
    value of the sized hole; the best variant is the one with the smallest. Variants are
    walked in parallel."""
    grid = int(spec.search.get("grid", 8))
    refine = int(spec.search.get("refine", 6))
    max_states = spec.search.get("max_states")
    workers = workers or int(spec.search.get("workers", min(4, os.cpu_count() or 1)))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(var, "1")
    variants = spec.variants or [{}]
    jobs = [(spec, v, workdir, grid, refine, max_states) for v in variants]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            walks = list(ex.map(_walk, jobs))
    else:
        walks = [_walk(j) for j in jobs]
    rows = [r for w in walks for r in w]
    for r in rows:
        log(json.dumps(r))
    per_variant = {}
    for v, w in zip(variants, walks):
        name = v.get("name", json.dumps(v))
        feas = [r for r in w if r["feasible"]]
        per_variant[name] = {
            "smallest": feas[0]["holes"][spec.minimise] if feas else None,
            "proved_violating_up_to": max((r["holes"][spec.minimise] for r in w
                                           if r["status"] == "violates"), default=None),
            "walk": w,
        }
    feas = [r for r in rows if r["feasible"]]

    def slack(r):          # ties on the size go to the variant with the most certified slack
        return max(r["certified"][n] / b for n, b in spec.require.items())

    best = min(feas, key=lambda r: (r["objective"], slack(r))) if feas else None
    return {"best": best, "variants": per_variant, "evaluations": rows}
