"""A lower bound over every program: how good could any completion of a sketch be?

Take a sketch whose decision is a free coin (one probability hole). Buffy's staged layout makes
arrivals separate transitions, so the chain has a state in which the arrivals of the step are
known and the decision has not been made. Compiling at two values of the hole gives the two
kernels M_0 and M_1 the decision selects between, and with them a Markov decision process whose
policies see every queue and register exactly.

For a weight lam >= 0 per requirement, a function F and a number g with

    c(s, a) + lam . (r(s, a) - limit) + M_a F (s) - F(s) >= g      for all states s, choices a

prove that every program meeting the requirements has cost at least g, whatever it reads and
however much it remembers. F comes from policy iteration and lam from a search; neither is
trusted, and the inequality is checked in every state with a rounding-error bound.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .certify import EPS
from .model import build


@dataclass
class Decision:
    M: list[sp.csr_matrix]                 # one kernel per choice
    c: dict[str, list[np.ndarray]]         # cost -> per choice, the cost of the transition
    stages: int                            # transitions per time step
    free: np.ndarray                       # states where the choice matters


def decision_process(program: Path, hole: str, spec) -> Decision:
    ks = [build(program, {hole: x}, staged=True) for x in (0.5, 0.75)]
    a, b = ks
    if a.n != b.n or any((a.vars[v] != b.vars[v]).any() for v in a.vars):
        raise ValueError("the reachable states depend on the choice's probability")
    stage = a.var("stage")
    D = (b.P - a.P) / 0.25
    M = []
    for x in (-0.5, 0.5):                  # hole = 0 and hole = 1
        m = (a.P + x * D).tocsr()
        m.data[np.abs(m.data) < 1e-13] = 0.0
        m.eliminate_zeros()
        if m.data.min() < 0 or abs(m.sum(1) - 1).max() > 1e-12:
            raise ValueError("the chain is not affine in the choice")
        M.append(m)
    costs = {}
    for c in spec.costs:
        if c.tail is not None:             # tails are read at the start of a time step
            v = c.vector(a) * (stage == 0)
            costs[c.name] = [v, v]
        else:
            r0, r1 = a.rewards[c.reward], b.rewards[c.reward]
            costs[c.name] = [r0 + x * (r1 - r0) / 0.25 for x in (-0.5, 0.5)]
    return Decision(M, costs, int(stage.max()) + 1, np.asarray(abs(D).sum(1)).ravel() > 1e-12)


def _mix(d: Decision, act: np.ndarray, v: list[np.ndarray]) -> np.ndarray:
    return np.where(act == 1, v[1], v[0])


def _evaluate(d: Decision, act: np.ndarray, vecs: list[np.ndarray]):
    n = len(act)
    pick = sp.diags((act == 1).astype(float))
    P = (pick @ d.M[1] + (sp.identity(n) - pick) @ d.M[0]).tocsr()
    A = (P - sp.identity(n, format="csr")).tolil()
    A[:, n - 1] = np.ones((n, 1))
    lu = spla.splu(A.tocsc())
    out = []
    for v in vecs:
        y = lu.solve(v)
        h, g = -y, y[-1]
        h[-1] = 0.0
        out.append((float(g), h))
    return out


def optimal(d: Decision, cost: list[np.ndarray], act: np.ndarray | None = None,
            max_iter: int = 60):
    """Policy iteration for the average cost. Returns (choice per state, F)."""
    n = len(cost[0])
    act = np.zeros(n, dtype=int) if act is None else act
    for _ in range(max_iter):
        (_g, F), = _evaluate(d, act, [_mix(d, act, cost)])
        q = [cost[a] + d.M[a] @ F for a in (0, 1)]
        scale = 1e-11 * (1.0 + np.abs(F))
        new = np.where(q[1] < q[0] - scale, 1, np.where(q[0] < q[1] - scale, 0, act))
        if (new == act).all():
            break
        act = new
    return act, F


def check(d: Decision, cost: list[np.ndarray], F: np.ndarray) -> float:
    """The g that F proves: the least value of cost + M_a F - F, less a rounding-error bound."""
    low = np.inf
    for a in (0, 1):
        r = cost[a] + d.M[a] @ F - F
        nnz = np.diff(d.M[a].indptr).astype(float)
        err = 2.0 * (nnz + 3.0) * EPS * (d.M[a] @ np.abs(F) + np.abs(F) + np.abs(cost[a]))
        low = min(low, float((r - err).min()))
    return low


def any_program(spec, iters: int = 40, late: int = 0) -> dict:
    """The proved lower bound on the objective over every program that meets the requirement
    named by `[bound] binding` (other requirements are dropped, which can only lower the
    bound). `[bound] fill` turns the sketch's decision into a coin with probability `hole`.
    With `late` > 0, over every program whose decisions are carried out at least that many
    steps after it sees the queues."""
    from .sketch import delayed, fill
    binding = spec.bound.get("binding")
    with tempfile.TemporaryDirectory(prefix="certsyn-") as tmp:
        program = Path(tmp) / f"{spec.program.stem}.buffy"
        sketch = spec.program.read_text()
        program.write_text(delayed(sketch, fill(sketch, spec.bound["fill"]), late,
                                   [spec.bound["hole"]]))
        d = decision_process(program, spec.bound["hole"], spec)
    per = {c.name: c.per for c in spec.costs}
    o = d.c[spec.minimise]
    if binding is None:
        act, F = optimal(d, o)
        return {"bound": check(d, o, F) * d.stages / per[spec.minimise], "weight": 0.0,
                "states": len(act), "stages": d.stages}
    limit = spec.require[binding] * per[binding] / d.stages       # per transition
    r = d.c[binding]
    best, act = {"bound": -np.inf}, None
    lo, hi = -12.0, 6.0                                           # log10 of the weight
    for _ in range(iters):
        lam = 10 ** ((lo + hi) / 2)
        cost = [o[a] + lam * (r[a] - limit) for a in (0, 1)]
        act, F = optimal(d, cost, act)
        g = check(d, cost, F) * d.stages / per[spec.minimise]
        if g > best["bound"]:
            best = {"bound": g, "weight": lam}
        (used, _h), = _evaluate(d, act, [_mix(d, act, r)])
        if used > limit:
            lo = np.log10(lam)
        else:
            hi = np.log10(lam)
        if hi - lo < 1e-4:
            break
    return dict(best, states=len(act), stages=d.stages)
