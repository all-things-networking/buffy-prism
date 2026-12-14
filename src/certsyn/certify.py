"""Certificates: the average-cost (Poisson) inequality, synthesised by LP over a template.

For any function F on the states of a finite chain with kernel P and any stationary pi,
E_pi[PF - F] = 0, so

    E_pi[c] <= g(F) := max_s ( c(s) + (PF)(s) - F(s) ).                      (*)

A certificate is the vector F (a template F = Phi a). Its certified value is g(F), computed by
the verifier over every state, plus a bound on floating-point error. The LP only proposes a;
soundness never depends on the LP solver. With c = 1{backlog >= b}, (*) bounds a stationary
tail; with c = expected drops per step, it bounds the long-run loss rate.

The learner solves  min g  s.t.  Phi_S-rows of (P Phi - Phi) a - g <= -c  on a subset S of the
states; the verifier evaluates every state and adds the worst violators to S (cutting planes).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from .basis import Basis, orthonormalise

EPS = np.finfo(float).eps
MAX_SCALE = 1e9          # costs are magnified at most this much (a bound of 0 would ask for inf)
DS_TIME_LIMIT = 120.0    # seconds of dual simplex before falling back to interior point


@dataclass
class Certificate:
    cost: str
    g: float                     # certified upper bound on the long-run average of the cost
    g_lp: float                  # LP value on the last active set (not certified)
    coeffs: np.ndarray           # template coefficients (in units of the unscaled cost)
    names: list[str]
    F: np.ndarray                # the certificate itself, one value per state
    rounds: int
    active_states: int
    n_states: int
    fp_error: float              # floating-point error term included in g
    seconds: float
    info: dict = field(default_factory=dict)

    @property
    def n_coeffs(self) -> int:
        return int(np.sum(np.abs(self.coeffs) > 1e-12 * max(1.0, np.abs(self.coeffs).max())))

    def summary(self) -> str:
        return (f"{self.cost}: g <= {self.g:.4g}  ({self.n_coeffs}/{len(self.coeffs)} coefficients, "
                f"{self.rounds} rounds, {self.active_states}/{self.n_states} states in the LP, "
                f"{self.seconds:.1f}s)")


def verify(P: sp.csr_matrix, c: np.ndarray, F: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Certified value of F: max_s c + PF - F, plus a floating-point error bound.

    The error term bounds the rounding of the sparse product and the two subtractions
    (Higham-style bound (nnz_row + 2) * eps * (|P||F| + |F| + |c|) per row, doubled for safety).
    """
    PF = P @ F
    r = c + PF - F
    nnz = np.diff(P.indptr).astype(float)
    err = 2.0 * (nnz + 3.0) * EPS * (np.abs(P) @ np.abs(F) + np.abs(F) + np.abs(c))
    i = int(np.argmax(r + err))
    return float(r[i] + err[i]), float(err.max()), r


def _solve_lp(D: np.ndarray, c: np.ndarray, rows: np.ndarray, bound: float):
    K = D.shape[1]
    if sp.issparse(D):
        A = sp.hstack([D[rows], -sp.csr_matrix(np.ones((len(rows), 1)))]).tocsc()
    else:
        A = np.hstack([D[rows], -np.ones((len(rows), 1))])
    obj = np.zeros(K + 1)
    obj[-1] = 1.0
    bounds = [(-bound, bound) if bound else (None, None)] * K + [(None, None)]
    # Dual simplex is fastest here; on a numerical breakdown, fall back to interior point.
    for method in ("highs-ds", "highs-ipm"):
        opts = {"time_limit": DS_TIME_LIMIT} if method == "highs-ds" else {}
        res = linprog(obj, A_ub=A, b_ub=-c[rows], bounds=bounds, method=method, options=opts)
        if res.status == 3 and bound is None:
            # Reported unbounded, which a stochastic chain's LP cannot be (g >= E_pi c): a
            # numerical artefact of a degenerate LP. Bounding the coefficients settles it;
            # the bound is never active at a solution.
            res = linprog(obj, A_ub=A, b_ub=-c[rows],
                          bounds=[(-1e9, 1e9)] * K + [(None, None)], method=method,
                          options=opts)
        if res.x is not None and res.status == 0:
            break
    if res.x is None:
        raise RuntimeError(f"certificate LP failed: {res.message}")
    # A non-optimal but available point is still usable: any coefficients give a sound
    # certificate once verified, only possibly a looser one. The duals of the rows form a
    # distribution over the states (used for sensitivities; zero if unavailable).
    marg = getattr(getattr(res, "ineqlin", None), "marginals", None)
    mu = np.zeros(len(rows)) if marg is None else np.clip(-np.asarray(marg), 0.0, None)
    return res.x[:K], float(res.x[-1]), mu


def certify(P: sp.csr_matrix, c: np.ndarray, basis: Basis, cost_name: str = "cost",
            max_rounds: int = 40, init_states: int = 20000, add_per_round: int = 2000,
            rel_tol: float = 1e-3, coeff_bound: float = 1e15, seed: int = 0,
            scale: float = 1.0, stop_below: float | None = None) -> Certificate:
    """Certificate for the long-run average of `c` over the template `basis`. `scale` is a
    first guess of 1 / (the certified value); a good guess saves an LP. With `stop_below`, the
    first certificate at or below that value is returned without further tightening."""
    t0 = time.time()
    P = P.tocsr()
    n = P.shape[0]
    c = np.asarray(c, dtype=float)
    if sp.issparse(basis.Phi):                          # grid templates: local, sparse
        Phi = basis.Phi.tocsr()
        D = (P @ Phi - Phi).tocsr()
    else:
        Phi, _T = orthonormalise(basis)                 # same span, well conditioned
        D = P @ Phi - Phi                               # n x K, drift of each basis function
    rng = np.random.default_rng(seed)

    # Scale the cost so that the LP's objective is of order 1 (tails of 1e-6 would otherwise
    # sit at the solver's feasibility tolerance). Rescaling (c, a, g) together changes nothing.
    best = None
    failures = []
    for _pass in range(4):
        cs = c * scale
        if n <= init_states:
            active = np.arange(n)
        else:
            seeds = [np.flatnonzero(cs > 0), rng.choice(n, init_states, replace=False)]
            # where each basis function is largest
            seeds.append(np.asarray(Phi.argmax(axis=0)).ravel() if sp.issparse(Phi)
                         else np.argmax(Phi, axis=0))
            active = np.unique(np.concatenate(seeds))
        rounds = 0
        try:
            while True:
                rounds += 1
                a, g_lp, mu_act = _solve_lp(D, cs, active,
                                            None if len(active) == n else coeff_bound)
                r = cs + D @ a
                g_ver = float(r.max())
                if g_ver <= g_lp + rel_tol * max(abs(g_lp), 1e-12) or rounds >= max_rounds \
                        or len(active) == n:
                    break
                viol = np.flatnonzero(r > g_lp)
                viol = viol[np.argsort(-r[viol])][:add_per_round]
                active = np.union1d(active, viol)
        except RuntimeError as e:
            # Typically a cost far below the solver's tolerances (loss rates of 1e-7 per
            # step): magnify it and try again.
            failures.append(str(e))
            if best is not None:
                break
            scale *= 1e3
            continue
        a_unscaled = a / scale
        F = Phi @ a_unscaled
        g_cert, fp_err, _ = verify(P, c, F)
        mu = np.zeros(n)
        mu[active] = mu_act
        cand = (g_cert, g_lp / scale, a_unscaled, F, rounds, len(active), fp_err, mu)
        if best is None or cand[0] < best[0]:
            best = cand
        # Next pass: rescale so that the certified value is about 1.
        if g_cert <= 0 or abs(np.log10(max(g_cert * scale, 1e-300))) < 1:
            break
        if stop_below is not None and g_cert <= stop_below:
            break
        scale = min(1.0 / g_cert, MAX_SCALE)

    if best is None:
        raise RuntimeError(failures[-1])
    g_cert, g_lp, a, F, rounds, n_active, fp_err, mu = best
    return Certificate(cost=cost_name, g=g_cert, g_lp=g_lp, coeffs=a,
                       names=[f"q{i}" for i in range(len(a))], F=F, rounds=rounds,
                       active_states=n_active, n_states=n, fp_error=fp_err,
                       seconds=time.time() - t0,
                       info={"template_terms": basis.K, "template_rank": len(a), "dual": mu})


def certify_tuned(P: sp.csr_matrix, c: np.ndarray, make_basis, tune: list[str],
                  cost_name: str = "cost", lo: float = 0.01, hi: float = 3.0,
                  grid: int = 12, refine: int = 10, sweeps: int = 2,
                  start: dict[str, float] | None = None, stop_below: float | None = None,
                  give_up_above: float | None = None, **kw):
    """Certify with one extra exponential rate per queue in `tune`, chosen to minimise the
    certified bound (a grid in log theta, then golden-section refinement, one queue at a time).

    `make_basis(thetas: dict[queue, float]) -> Basis`. Every evaluation is a complete, sound
    certificate, so the search can only improve the bound. With `stop_below` (a requirement
    rather than an objective), the search ends at the first certificate at or below it. With
    `give_up_above`, it also ends when the best certificate of the coarse grid is still above
    that value (the requirement is out of reach; refining would not bring it down that far).
    Returns (certificate, thetas).
    """
    cache: dict[tuple, Certificate] = {}
    if stop_below is not None:
        kw["stop_below"] = stop_below

    class _Enough(Exception):
        pass

    def evaluate(th: dict[str, float]) -> Certificate:
        key = tuple(round(th[q], 6) for q in tune)
        if key not in cache:
            try:
                cache[key] = certify(P, c, make_basis(th), cost_name, **kw)
            except RuntimeError as e:          # LP breakdown: treat as an uninformative bound
                cache[key] = Certificate(cost=cost_name, g=float("inf"), g_lp=float("inf"),
                                         coeffs=np.zeros(0), names=[], F=np.zeros(P.shape[0]),
                                         rounds=0, active_states=0, n_states=P.shape[0],
                                         fp_error=0.0, seconds=0.0, info={"error": str(e)})
            cache[key].info["thetas"] = {q: float(th[q]) for q in tune}
            if stop_below is not None and cache[key].g <= stop_below:
                raise _Enough(cache[key])
        return cache[key]

    def obj(cert: Certificate) -> float:
        return np.log(max(cert.g, 1e-300))

    try:
        th = dict(start or {q: np.sqrt(lo * hi) for q in tune})
        best = evaluate(th)
        if 0 < best.g < np.inf:
            kw["scale"] = min(1.0 / best.g, MAX_SCALE)   # later evaluations start at that scale
        for _ in range(sweeps):
            for q in tune:
                xs = np.linspace(np.log(lo), np.log(hi), grid)
                vals = []
                for x in xs:
                    t = dict(th, **{q: float(np.exp(x))})
                    vals.append(obj(evaluate(t)))
                i = int(np.argmin(vals))
                if give_up_above is not None and np.exp(vals[i]) > give_up_above:
                    raise _Enough(evaluate(dict(th, **{q: float(np.exp(xs[i]))})))
                a, b = xs[max(i - 1, 0)], xs[min(i + 1, grid - 1)]
                gr = (np.sqrt(5) - 1) / 2
                x1, x2 = b - gr * (b - a), a + gr * (b - a)
                f1 = obj(evaluate(dict(th, **{q: float(np.exp(x1))})))
                f2 = obj(evaluate(dict(th, **{q: float(np.exp(x2))})))
                for _ in range(refine):
                    if f1 < f2:
                        b, x2, f2 = x2, x1, f1
                        x1 = b - gr * (b - a)
                        f1 = obj(evaluate(dict(th, **{q: float(np.exp(x1))})))
                    else:
                        a, x1, f1 = x1, x2, f2
                        x2 = a + gr * (b - a)
                        f2 = obj(evaluate(dict(th, **{q: float(np.exp(x2))})))
                cands = {float(np.exp(xs[i])): vals[i], float(np.exp(x1)): f1,
                         float(np.exp(x2)): f2}
                tq = min(cands, key=cands.get)
                th = dict(th, **{q: tq})
                cert = evaluate(th)
                if cert.g < best.g:
                    best = cert
    except _Enough as done:
        best = done.args[0]
        best.info = dict(best.info, stopped_early=True)
    best.info = dict(best.info, evaluations=len(cache))
    return best, dict(best.info["thetas"])
