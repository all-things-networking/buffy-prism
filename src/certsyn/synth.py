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

from .basis import build_basis
from .certify import Certificate, certify_tuned
from .model import Kernel, build


@dataclass
class CostSpec:
    name: str
    tail: str | None = None          # queue variable for a tail cost P(q >= at)
    at: int | None = None
    reward: str | None = None        # Buffy reward for an average cost
    per: float = 1.0                 # divide the certified value by this (e.g. an arrival rate)
    queue: str | None = None         # queue whose decay rate is tuned for a reward cost

    def vector(self, k: Kernel) -> np.ndarray:
        if self.tail is not None:
            return (k.var(self.tail) >= self.at).astype(float)
        return k.rewards[self.reward]

    def target(self) -> str:
        return self.tail or self.queue

    def split(self, k: Kernel) -> int:
        if self.tail is not None:
            return int(self.at)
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

    @staticmethod
    def load(path: str | Path) -> "Spec":
        path = Path(path)
        d = tomllib.loads(path.read_text())
        t = d.get("template", {})
        return Spec(
            program=(path.parent / d["program"]).resolve(),
            holes=d.get("holes", {}),
            queues=t["queues"],
            modes=t.get("modes", []),
            thetas=t.get("thetas", [0.05, 0.3, 1.0]),
            costs=[CostSpec(**c) for c in d["cost"]],
            require={r["cost"]: float(r["max"]) for r in d.get("require", [])},
            minimise=d.get("objective", {}).get("minimise"),
            search=d.get("search", {}),
        )


def certify_cost(k: Kernel, spec: Spec, cost: CostSpec, theta_start=None,
                 grid: int = 8, refine: int = 6, stop_below: float | None = None,
                 give_up_above: float | None = None) -> Certificate:
    """Certify one cost. With `stop_below` (in the cost's own units, after division by `per`),
    the decay-rate search stops at the first certificate that meets it; with `give_up_above`,
    when the coarse grid's best certificate is still above that value."""
    target = cost.target()
    split = cost.split(k)
    others = [q for q in spec.queues if q != target]
    queues = [target] + others

    # The target queue gets the full feature set; the other queues a support set (emptiness,
    # a linear term, a few exponentials): they enter the target's value function only through
    # how often the target is served.
    support = spec.search.get("support_thetas", [0.3])

    def make_basis(th):
        return build_basis(k, queues, modes=spec.modes, thetas=spec.thetas,
                           splits={target: [split]}, extra_thetas={target: [th[target]]},
                           queue_thetas={q: support for q in others},
                           knots={q: [0] for q in others})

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


def evaluate(spec: Spec, consts: dict, workdir: Path | None = None,
             grid: int = 8, refine: int = 6, log=print) -> dict:
    t0 = time.time()
    k = build(spec.program, consts, workdir)
    give_up = float(spec.search.get("give_up", 2.0))
    certs: dict[str, Certificate] = {}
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
                break
    if ok:
        for c in spec.costs:
            if c.name not in certs:
                certs[c.name] = certify_cost(k, spec, c, grid=grid, refine=refine)
        ok = all(certs[n].g <= bound for n, bound in spec.require.items())
    obj = certs[spec.minimise].g if ok and spec.minimise else (0.0 if ok else float("inf"))
    row = {"holes": dict(consts), "states": k.n, "feasible": ok, "objective": obj,
           "certified": {c.name: certs[c.name].g if c.name in certs else None
                         for c in spec.costs},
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
