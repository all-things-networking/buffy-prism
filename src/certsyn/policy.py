"""Policy holes: probabilities that the program draws with, synthesised with their certificates.

A policy hole is a Buffy constant used as the probability of a random draw that the program
makes at most once per time step (for example `c ~ bernoulli(PSL)` in one branch of a
scheduler, where the branch is chosen by what the scheduler observes). Every transition
probability of the chain is then affine in the holes,

    P(H) = P(H0) + sum_k (H_k - H0_k) D_k,

and so is every Buffy reward. certsyn gets P(H0) and the D_k from K + 1 compilations, and
checks the affine form at one more random point: a hole that enters a step twice (a product
of probabilities), or that changes which states are reachable, is rejected, not approximated.

Joint synthesis alternates two linear programs, the learner-verifier loop of the proposal:

  - certificates: with the policy fixed, certify every cost (the usual template LPs);
  - policy: with every certificate F_j fixed, c_j + P(H) F_j - F_j is affine in H, so the
    policy that minimises the objective's certified bound, subject to every requirement's
    certified bound staying under its limit, is an LP in H (K variables, one row per state
    and cost).

Each step keeps the other's solution valid (the old certificates still certify the new
policy; the new certificates are only kept where they improve on the old ones), so the
certified objective never increases. The loop stops at a fixed point. It is a local method:
the joint problem is bilinear. If the starting policy violates a requirement, a first phase
minimises the worst certified requirement ratio instead, until every requirement holds.

The chosen policy is rounded to a few decimals and its certificates are verified again on the
chain that Buffy compiles for it, so the affine model is never trusted for the final claim.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from .certify import MAX_SCALE, verify
from .model import Kernel


@dataclass
class AffineKernel:
    """The chain as an affine function of the policy holes."""

    base: Kernel                      # the chain at H0
    holes: list[str]
    h0: np.ndarray
    D: list[sp.csr_matrix]            # dP / dH_k
    dR: dict[str, np.ndarray]         # reward -> n x K matrix of d reward / dH_k
    fixed: dict                       # the other constants of this family member
    check_error: float                # deviation of the affine form at the check point

    @property
    def n(self) -> int:
        return self.base.n

    def at(self, H) -> Kernel:
        H = np.asarray(H, dtype=float)
        dh = H - self.h0
        P = self.base.P.copy()
        for x, Dk in zip(dh, self.D):
            if x:
                P = P + x * Dk
        P = P.tocsr()
        P.data[np.abs(P.data) < 1e-15] = 0.0
        P.eliminate_zeros()
        rewards = {r: v + self.dR[r] @ dh for r, v in self.base.rewards.items()}
        consts = dict(self.fixed, **{h: float(x) for h, x in zip(self.holes, H)})
        return Kernel(name=self.base.name, P=P, vars=self.base.vars, ranges=self.base.ranges,
                      rewards=rewards, initial=self.base.initial, consts=consts)


def align(ref: Kernel, k: Kernel) -> Kernel:
    """Reorder k's states to match ref's (by their valuations). Raises if the state sets
    differ: then the holes change which states are reachable."""
    names = list(ref.vars)
    if k.n == ref.n and all((k.vars[v] == ref.vars[v]).all() for v in names):
        return k
    if k.n != ref.n or set(k.vars) != set(names):
        raise ValueError(f"reachable states depend on the holes ({ref.n} vs {k.n} states)")
    index = {tuple(row): i for i, row in enumerate(np.stack([ref.vars[v] for v in names], 1))}
    try:
        perm = np.array([index[tuple(row)] for row in
                         np.stack([k.vars[v] for v in names], 1)])   # k state i -> ref state
    except KeyError as e:
        raise ValueError("reachable states depend on the holes") from e
    Q = sp.csr_matrix((np.ones(k.n), (perm, np.arange(k.n))), shape=(k.n, k.n))
    inv = np.empty_like(perm)
    inv[perm] = np.arange(k.n)
    return Kernel(name=k.name, P=(Q @ k.P @ Q.T).tocsr(), vars={v: k.vars[v][inv] for v in names},
                  ranges=k.ranges, rewards={r: v[inv] for r, v in k.rewards.items()},
                  initial=int(perm[k.initial]), consts=k.consts)


def embed(ref: Kernel, k: Kernel) -> np.ndarray:
    """Index of each of k's states among ref's states (matched by valuation). At a policy with
    probabilities of exactly 0 or 1, the chain Buffy compiles can reach fewer states than the
    interior chains do; those states are a closed subset of ref's, so a certificate F for ref
    restricted to them, F[embed(ref, k)], is a certificate for k with at most the same bound.
    Raises if k has a state ref lacks."""
    names = list(ref.vars)
    if set(k.vars) != set(names):
        raise ValueError("the chains have different state variables")
    index = {tuple(row): i for i, row in enumerate(np.stack([ref.vars[v] for v in names], 1))}
    try:
        return np.array([index[tuple(row)] for row in np.stack([k.vars[v] for v in names], 1)])
    except KeyError as e:
        raise ValueError(f"state {e} is reachable in the compiled chain only") from e


def affine_kernel(make_kernel, holes: list[str], fixed: dict | None = None, h0: float = 0.5,
                  delta: float = 0.25, seed: int = 0, tol: float = 1e-12,
                  check: bool = True) -> AffineKernel:
    """Build the affine form of the chain in the policy holes. `make_kernel(consts)` compiles
    and builds one member (Spec.kernel). Interior values only, so no transition vanishes.
    `check=False` skips the check point (check_error is then nan), for ranking only."""
    fixed = dict(fixed or {})
    K = len(holes)
    base_consts = dict(fixed, **{h: h0 for h in holes})
    k0 = make_kernel(base_consts)
    D, dR = [], {r: np.zeros((k0.n, K)) for r in k0.rewards}
    for i, h in enumerate(holes):
        kh = align(k0, make_kernel(dict(base_consts, **{h: h0 + delta})))
        D.append(((kh.P - k0.P) / delta).tocsr())
        for r in k0.rewards:
            dR[r][:, i] = (kh.rewards[r] - k0.rewards[r]) / delta
    ak = AffineKernel(base=k0, holes=list(holes), h0=np.full(K, h0), D=D, dR=dR, fixed=fixed,
                      check_error=float("nan"))
    if not check:
        return ak
    # Check the affine form at a random interior point.
    x = np.round(np.random.default_rng(seed).uniform(0.1, 0.9, K), 4)
    kx = align(k0, make_kernel(dict(fixed, **dict(zip(holes, x)))))
    pred = ak.at(x)
    err = float(abs(kx.P - pred.P).max()) if kx.P.nnz else 0.0
    rerr = max((float(np.abs(kx.rewards[r] - pred.rewards[r]).max()) for r in kx.rewards),
               default=0.0)
    ak.check_error = max(err, rerr)
    if ak.check_error > tol:
        raise ValueError(f"the chain is not affine in {holes} (deviation {ak.check_error:.3g}): "
                         "is a hole drawn more than once per step?")
    return ak


@dataclass
class _Cost:
    name: str
    c0: np.ndarray        # cost per step at H0
    dc: np.ndarray        # n x K, d cost / dH (zero for tails)
    per: float


def _costs(ak: AffineKernel, spec) -> dict[str, _Cost]:
    out = {}
    K = len(ak.holes)
    for c in spec.costs:
        if c.tail is not None:
            out[c.name] = _Cost(c.name, c.vector(ak.base), np.zeros((ak.n, K)), c.per)
        else:
            out[c.name] = _Cost(c.name, ak.base.rewards[c.reward], ak.dR[c.reward], c.per)
    return out


def _affine_rows(ak: AffineKernel, cost: _Cost, F: np.ndarray):
    """c + P(H) F - F = a + B H, one row per state."""
    B = np.column_stack([cost.dc[:, k] + ak.D[k] @ F for k in range(len(ak.holes))])
    a = cost.c0 + ak.base.P @ F - F - B @ ak.h0
    return a, B


def _policy_lp(ak: AffineKernel, spec, certs: dict, costs: dict, objective: bool,
               margin: float):
    """With objective=False: the policy minimising the worst certified requirement ratio t.
    With objective=True: the policy minimising the objective's certified bound (relative to
    its current value, as t) with every requirement certified under its limit. Returns
    (H, t) or None if infeasible."""
    K = len(ak.holes)
    A_ub, b_ub = [], []
    for name, limit in spec.require.items():
        a, B = _affine_rows(ak, costs[name], certs[name]["F"])
        s = limit * costs[name].per
        if objective:            # a + B H <= s (1 - margin)
            A_ub.append(np.hstack([B / s, np.zeros((ak.n, 1))]))
            b_ub.append((1 - margin) - a / s)
        else:                    # (a + B H) / s <= t
            A_ub.append(np.hstack([B / s, -np.ones((ak.n, 1))]))
            b_ub.append(-a / s)
    if objective:
        o = spec.minimise
        a, B = _affine_rows(ak, costs[o], certs[o]["F"])
        s = certs[o]["g"] * costs[o].per
        A_ub.append(np.hstack([B / s, -np.ones((ak.n, 1))]))
        b_ub.append(-a / s)
    obj = np.zeros(K + 1)
    obj[-1] = 1.0
    res = linprog(obj, A_ub=np.vstack(A_ub), b_ub=np.concatenate(b_ub),
                  bounds=[(0.0, 1.0)] * K + [(None, None)], method="highs")
    if res.status != 0 or res.x is None:
        return None
    return res.x[:K], float(res.x[-1])


def policy_step(ak: AffineKernel, spec, certs: dict, H: np.ndarray, phase: int,
                margin: float = 1e-3, decimals: int = 4,
                trust: float = 0.1) -> tuple[np.ndarray, dict]:
    """One policy LP with the certificates fixed, then a verified, rounded move towards its
    solution (halving the step if rounding or floating point pushes a bound over).

    Phase 2 (requirements certified): minimise the objective's certified bound. Phase 1: if
    some policy satisfies every requirement under the current certificates, take the best of
    those (as in phase 2); otherwise move at most `trust` per hole towards the policy with the
    smallest worst requirement ratio (the certificates are re-fitted before the next move, so
    the repair does not overshoot to a policy that the old certificates merely favour)."""
    costs = _costs(ak, spec)
    best = _policy_lp(ak, spec, certs, costs, objective=True, margin=margin)
    repair = best is None
    if repair:
        if phase == 2:
            return H, {"lp": "infeasible"}
        best = _policy_lp(ak, spec, certs, costs, objective=False, margin=margin)
        if best is None:
            return H, {"lp": "infeasible"}
    target, value = best
    if repair:
        d = target - H
        span = float(np.abs(d).max())
        if span > trust:
            target = H + d * (trust / span)
    worst_now = _worst(certified(ak, spec, certs, H), spec)
    for lam in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.0):
        Hn = np.clip(np.round(H + lam * (target - H), decimals), 0.0, 1.0)
        g = certified(ak, spec, certs, Hn)
        ok = _worst(g, spec) <= 1.0 if not repair else _worst(g, spec) <= worst_now
        if ok:
            return Hn, {"lp_value": value, "step": lam, "repair": repair, "certified": g}
    return H, {"lp_value": value, "step": 0.0, "repair": repair}


def sensitivity(ak: AffineKernel, cost, entry: dict) -> np.ndarray:
    """Gradient of a template's certified bound with respect to the policy holes.

    The bound at policy H is the value of the LP  min g  s.t.  c + (P(H) - I) Phi a <= g.
    Its dual solution mu is a distribution over the states (the template's view of the
    stationary distribution), and by the envelope theorem the bound's derivative along hole
    k is  mu . (dc/dH_k + D_k F)  with F the LP's certificate. The dual comes with the
    certificate LP, so this costs no extra LP. The gradient only guides the search: every
    accepted policy is certified afresh."""
    mu = np.asarray(entry["mu"], dtype=float)
    if mu.sum() <= 0:
        raise RuntimeError(f"no dual solution for {cost.name}")
    mu = mu / mu.sum()
    F = entry["F_lp"]
    return np.array([mu @ (cost_dc + ak.D[j] @ F) for j, cost_dc in
                     enumerate(entry["dc"].T)]) / entry["per"]


def sqp_step(ak: AffineKernel, spec, certs: dict, H: np.ndarray, phase: int, trust: float,
             grads: dict, margins: dict | None = None, decimals: int = 4):
    """Proposed move: minimise the linearised log of the objective's certified bound (phase 2)
    or of the worst requirement ratio (phase 1), each requirement's linearised log bound
    under its limit less its margin, |dH| <= trust. Returns the rounded new policy, or None."""
    margins = margins or {}
    K = len(ak.holes)
    A_ub, b_ub = [], []
    for name, limit in spec.require.items():
        g = certs[name]["g"]
        row = grads[name] / g                       # d log g / dH
        if phase == 2:     # log g + row dH <= log(limit (1 - margin))
            A_ub.append(np.append(row, 0.0))
            b_ub.append(np.log(limit * (1 - margins.get(name, 1e-3))) - np.log(g))
        else:              # log(g / limit) + row dH <= t
            A_ub.append(np.append(row, -1.0))
            b_ub.append(np.log(limit) - np.log(g))
    if phase == 2:
        g = certs[spec.minimise]["g"]
        A_ub.append(np.append(grads[spec.minimise] / g, -1.0))
        b_ub.append(0.0)
    obj = np.zeros(K + 1)
    obj[-1] = 1.0
    bounds = [(max(-trust, -h), min(trust, 1 - h)) for h in H] + [(None, None)]
    res = linprog(obj, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=bounds,
                  method="highs")
    if res.x is None:          # no move keeps the requirements within the trust region
        return None
    Hn = np.clip(np.round(H + res.x[:K], decimals), 0.0, 1.0)
    if np.all(Hn == H):
        return None
    return Hn


def certified(ak: AffineKernel, spec, certs: dict, H) -> dict[str, float]:
    """Each certificate's verified bound at policy H (in the cost's own units)."""
    k = ak.at(H)
    out = {}
    for c in spec.costs:
        if c.name in certs:
            g, _err, _r = verify(k.P, c.vector(k), certs[c.name]["F"])
            out[c.name] = g / c.per
    return out


def _worst(g: dict, spec) -> float:
    return max(g[n] / lim for n, lim in spec.require.items())


def _certify_one(k: Kernel, spec, cost, theta, prev_g: float | None = None,
                 compact: bool = False) -> dict:
    """One certificate LP for `cost` at decay rate `theta` (no tuning)."""
    from .certify import certify
    from .synth import cost_basis
    scale = 1.0 if not prev_g else min(1.0 / max(prev_g * cost.per, 1e-300), MAX_SCALE)
    try:
        cert = certify(k.P, cost.vector(k), cost_basis(k, spec, cost, theta, compact),
                       cost.name, scale=scale)
    except RuntimeError:            # LP breakdown: no certificate from this rate
        return {"F": np.zeros(k.n), "g": float("inf"), "theta": theta,
                "mu": np.zeros(k.n), "F_lp": np.zeros(k.n)}
    return {"F": cert.F, "g": cert.g / cost.per, "theta": theta,
            "mu": cert.info.get("dual"), "F_lp": cert.F}


def _refit(ak: AffineKernel, spec, H, name: str, entry: dict, limit: float) -> dict:
    """Fit the decay rate of one requirement's certificate at policy H until the limit is
    certified (or the search gives up); keep the better of the result and `entry`.
    `[policy] refit = "search"` (default) runs a coarse search; `"local"` tries 1.3x either
    side of the current rate, which costs two LPs."""
    from .synth import certify_cost
    k = ak.at(H)
    c = next(x for x in spec.costs if x.name == name)
    if spec.policy.get("refit", "search") == "local" and entry.get("theta"):
        best = entry
        for t in (entry["theta"] * 1.3, entry["theta"] / 1.3):
            e = _certify_one(k, spec, c, t, entry["g"])
            if e["g"] < best["g"]:
                best = dict(entry, **e)
            if best["g"] <= limit:
                break
        return best
    cert = certify_cost(k, spec, c, theta_start=entry.get("theta"), grid=4, refine=3,
                        stop_below=limit, give_up_above=3 * limit)
    if cert.g >= entry["g"]:
        return entry
    return dict(entry, F=cert.F, g=cert.g, F_lp=cert.F, mu=cert.info.get("dual"),
                theta=(cert.info.get("thetas") or {}).get(c.target(), entry.get("theta")))


def _lp_job(args):
    k, spec, cost, theta, prev_g, *compact = args
    return _certify_one(k, spec, cost, theta, prev_g, bool(compact and compact[0]))


def _run_lps(k: Kernel, spec, jobs: list, workers: int) -> list[dict]:
    """Certificate LPs (cost, decay rate, previous bound[, compact template]), in parallel
    processes when `workers` > 1. Each LP is independent; the results come back in order."""
    if workers <= 1 or len(jobs) <= 1:
        return [_lp_job((k, spec, *j)) for j in jobs]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
        return list(ex.map(_lp_job, [(k, spec, *j) for j in jobs]))


def certify_all(ak: AffineKernel, spec, H, previous: dict | None = None,
                mode: str = "fixed", log=print) -> dict:
    """Certificates for every cost at policy H.

    mode "full": decay-rate search per cost (grid, then golden section); "quick": a coarser
    search; "local": the previous rate and 1.3x either side; "fixed": the previous rate only
    (one LP per cost). A previous certificate is kept when it is still better at H: it
    remains valid, since any F gives a sound bound. Requirements far below their limits are
    not tightened further. In "local" and "fixed" mode the LPs run in `[policy] workers`
    processes."""
    from .synth import certify_cost
    k = ak.at(H)
    costs = _costs(ak, spec)
    workers = int(spec.policy.get("workers", 1))
    out, jobs = {}, []
    for c in spec.costs:
        prev = (previous or {}).get(c.name)
        th = prev["theta"] if prev else None
        if mode in ("full", "quick") or prev is None:
            grid, refine = (8, 6) if mode == "full" else (4, 3)
            stop = 0.01 * spec.require[c.name] if c.name in spec.require else None
            cert = certify_cost(k, spec, c, theta_start=th, grid=grid, refine=refine,
                                stop_below=stop)
            out[c.name] = {"F": cert.F, "g": cert.g,
                           "theta": (cert.info.get("thetas") or {}).get(c.target()),
                           "mu": cert.info.get("dual"), "F_lp": cert.F}
            continue
        thetas = [th] if (mode == "fixed" or th is None) else [th / 1.3, th, th * 1.3]
        if c.name in spec.require and prev["F"].any():
            # A requirement with ample slack keeps its old certificate: no LP needed.
            g_old, _e, _r = verify(k.P, c.vector(k), prev["F"])
            if g_old / c.per <= 0.1 * spec.require[c.name]:
                out[c.name] = dict(prev, g=g_old / c.per)
                continue
        if c.name in spec.require and not prev["F"].any() and spec.template.get("splits"):
            # No certificate yet: try the compact template first. A requirement with ample
            # slack needs no tight bound, and its LP on the full template can stall the
            # solver (flow 0's loss of 1e-11 at a 1e-5 limit).
            compact = _run_lps(k, spec, [(c, th, prev["g"], True)], 1)[0]
            if compact["g"] <= 0.1 * spec.require[c.name]:
                out[c.name] = compact
                continue
        jobs += [(c, t, prev["g"]) for t in thetas]
    for (c, _t, _g), e in zip(jobs, _run_lps(k, spec, jobs, workers)):
        if c.name not in out or e["g"] < out[c.name]["g"]:
            out[c.name] = e
    for c in spec.costs:
        new = out[c.name]
        prev = (previous or {}).get(c.name)
        if prev is not None and prev["F"].any():
            g_old, _e, _r = verify(k.P, c.vector(k), prev["F"])
            if g_old / c.per < new["g"]:
                new = dict(new, F=prev["F"], g=g_old / c.per)
        new["dc"] = costs[c.name].dc
        new["per"] = c.per
        out[c.name] = new
    return out


def synthesise_policy(spec, fixed: dict | None = None, log=print) -> dict:
    """Synthesise the policy holes together with certificates, from the spec's starting
    policy.

    `[policy] step = "sqp"` (default): each iteration linearises the log of every certified
    bound in the holes (gradients from the certificate LPs' duals), takes the best move inside
    a trust region, certifies the new policy, and accepts it only if the certified objective
    improves (or, while a requirement is not yet certified, the worst requirement ratio).
    Trial policies are certified at the current decay rates (one LP per cost); the rates are
    re-fitted locally when no move is accepted, and searched in full at the end.
    `"alternate"` instead fixes the certificates during each policy LP."""
    pol = spec.policy
    holes = list(pol["holes"])
    start = pol.get("start", 0.5)
    H = np.array([start.get(h, 0.5) if isinstance(start, dict) else float(start) for h in holes])
    iters = int(pol.get("iterations", 40))
    tol = float(pol.get("tol", 1e-3))
    mode = pol.get("step", "sqp")
    trust = float(pol.get("trust", 0.2))
    min_trust = float(pol.get("min_trust", 1e-3))
    t0 = time.time()
    ak = affine_kernel(spec.kernel, holes, fixed)
    log(json.dumps({"event": "affine", "fixed": fixed, "states": ak.n,
                    "check_error": ak.check_error, "seconds": round(time.time() - t0, 1)}))
    seeds = pol.get("thetas")
    if seeds:
        # Decay rates given in the spec: refit locally around them instead of a search.
        # The guessed values only set each LP's scale; a poor guess (a tail of 1e-7 scaled
        # as 1e-3) can stall the solver, so a restart passes the last certified values.
        zero = np.zeros(ak.n)
        known = pol.get("start_values") or {}
        guess = {c.name: {"theta": seeds.get(c.name), "F": zero,
                          "g": known.get(c.name) or spec.require.get(c.name, 1e-3)}
                 for c in spec.costs}
        certs = certify_all(ak, spec, H, previous=guess, mode=pol.get("start_fit", "local"),
                            log=log)
    else:
        certs = certify_all(ak, spec, H, mode="quick", log=log)
    history = []
    lps = {"trial_policies": 0, "refits": 0, "repeats_skipped": 0}
    # A requirement that fails narrowly at the start (as when a run restarts from a policy
    # reached with refitted rates) may only need its decay rate fitted to this policy.
    for name, limit in spec.require.items():
        if limit < certs[name]["g"] <= 3 * limit:
            certs[name] = _refit(ak, spec, H, name, certs[name], limit)
            lps["refits"] += 1
    costs = _costs(ak, spec)
    margins = {n: 1e-3 for n in spec.require}   # keep proposals just inside each limit

    def gvals(cs=None):
        return {n: c["g"] for n, c in (cs or certs).items()}

    def phase_of(cs):
        return 1 if _worst(gvals(cs), spec) > 1 else 2

    def level(cs, phase):
        g = gvals(cs)
        return g[spec.minimise] if phase == 2 else _worst(g, spec)

    def record(info=None):
        row = {"event": "iterate", "fixed": fixed, "phase": phase_of(certs),
               "policy": dict(zip(holes, H.tolist())), "certified": gvals(),
               "seconds": round(time.time() - t0, 1)}
        row.update(info or {})
        history.append(row)
        log(json.dumps(row))

    def grads_of(cs):
        return {c.name: sensitivity(ak, costs[c.name], cs[c.name]) for c in spec.costs
                if c.name in spec.require or c.name == spec.minimise}

    record()
    refitted = False
    for _ in range(iters):
        phase = phase_of(certs)
        if mode == "alternate":
            H_new, info = policy_step(ak, spec, certs, H, phase)
            if np.all(H_new == H):
                break
            before = level(certs, phase)
            H = H_new
            certs = certify_all(ak, spec, H, previous=certs, mode="local", log=log)
            record({"step": info.get("step")})
            if phase == 2 and level(certs, phase) > before * (1 - tol):
                break
            continue
        grads = grads_of(certs)
        accepted = False
        tr = trust
        # Policies rejected under the current certificates. When a requirement caps the step,
        # a smaller trust region proposes the same policy again, and certifying it again
        # would give the same verdict: skip it.
        rejected = set()
        while tr >= min_trust:
            Hn = sqp_step(ak, spec, certs, H, phase, tr, grads, margins)
            if Hn is None:
                tr /= 2
                continue
            if tuple(Hn.tolist()) in rejected:
                lps["repeats_skipped"] += 1
                tr /= 2
                continue
            trial = certify_all(ak, spec, Hn, previous=certs, mode="fixed", log=log)
            lps["trial_policies"] += 1
            # A requirement that fails narrowly may only need a decay rate fitted to the new
            # policy: search the rate, stopping as soon as the limit is certified.
            for name, limit in spec.require.items():
                if limit < trial[name]["g"] <= 3 * limit:
                    trial[name] = _refit(ak, spec, Hn, name, trial[name], limit)
                    lps["refits"] += 1
            p_new = phase_of(trial)
            improved = level(trial, phase) < level(certs, phase) * (1 - tol)
            better = (p_new == 2 and phase == 1) or (p_new == phase and improved)
            log(json.dumps({"event": "trial", "fixed": fixed, "trust": tr,
                            "policy": dict(zip(holes, Hn.tolist())),
                            "certified": gvals(trial), "accepted": better,
                            "seconds": round(time.time() - t0, 1)}))
            if better:
                H, certs, accepted = Hn, trial, True
                trust = min(2 * tr, 0.5)
                break
            rejected.add(tuple(Hn.tolist()))
            tr /= 2
        if accepted:
            refitted = False
            record({"trust": trust})
            continue
        if refitted:
            break
        # No move helps under the current decay rates: re-fit them here and try again.
        certs = certify_all(ak, spec, H, previous=certs, mode="local", log=log)
        lps["refits"] += 1
        refitted = True
        trust = max(trust, 0.05)
    certs = certify_all(ak, spec, H, previous=certs, mode=pol.get("final_fit", "quick"), log=log)
    record({"final": True})
    feasible = _worst(gvals(), spec) <= 1
    return {"fixed": fixed, "policy": dict(zip(holes, H.tolist())), "feasible": feasible,
            "certified": gvals(),
            "objective": certs[spec.minimise]["g"] if feasible else float("inf"),
            "certificates": {n: c["F"] for n, c in certs.items()},
            "thetas": {n: c.get("theta") for n, c in certs.items()},
            "history": history, "affine": ak, "lps": lps,
            "seconds": round(time.time() - t0, 1)}


def confirm(spec, result: dict, workdir=None) -> dict[str, float]:
    """Verify the result's certificates on the chain Buffy compiles for the chosen policy."""
    ak = result["affine"]
    k = spec.kernel(dict(result["fixed"] or {}, **result["policy"]), workdir)
    idx = embed(ak.base, k)
    out = {}
    for c in spec.costs:
        g, _e, _r = verify(k.P, c.vector(k), result["certificates"][c.name][idx])
        out[c.name] = g / c.per
    out["states"] = k.n
    return out
