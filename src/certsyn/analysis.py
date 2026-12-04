"""Ground truth for certificates: exact stationary distribution and simulation.

Neither is part of a certificate. They exist to measure how tight certified bounds are
(gate G1 of the proposal).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def stationary(P: sp.csr_matrix, refine: int = 200) -> tuple[np.ndarray, float]:
    """Stationary distribution of an irreducible (on its reachable set) finite chain.

    Solves pi (P - I) = 0, sum pi = 1 by a sparse LU, then applies a few power steps.
    Returns (pi, residual) with residual = ||pi P - pi||_1.
    """
    n = P.shape[0]
    A = (P.T - sp.identity(n, format="csr")).tolil()
    A[n - 1, :] = np.ones(n)
    rhs = np.zeros(n)
    rhs[n - 1] = 1.0
    pi = spla.spsolve(A.tocsc(), rhs)
    pi = np.clip(pi, 0.0, None)
    pi /= pi.sum()
    PT = P.T.tocsr()
    for _ in range(refine):
        pi = PT @ pi
        pi /= pi.sum()
    resid = float(np.abs(PT @ pi - pi).sum())
    return pi, resid


def simulate_visits(P: sp.csr_matrix, start: int, chains: int = 2000, steps: int = 50_000,
                    burn: int = 2_000, chunk: int = 500, seed: int = 0) -> np.ndarray:
    """Visit counts per state over `chains` independent runs of `steps` steps after a burn-in.

    Time averages of any state cost c are (counts @ c) / counts.sum().
    """
    rng = np.random.default_rng(seed)
    P = P.tocsr()
    n = P.shape[0]
    indptr, indices = P.indptr, P.indices
    row = np.repeat(np.arange(n), np.diff(indptr))
    # Per-row cumulative probabilities, shifted by the row index so that the concatenation is
    # increasing: the next state of s with uniform u is found by searchsorted(shifted, s + u).
    cum = np.empty_like(P.data)
    for s in range(n):
        a, b = indptr[s], indptr[s + 1]
        cum[a:b] = np.cumsum(P.data[a:b])
        cum[b - 1] = 1.0
    shifted = row + cum

    def step(states: np.ndarray) -> np.ndarray:
        u = rng.random(states.shape[0])
        pos = np.searchsorted(shifted, states + u, side="right")
        pos = np.minimum(pos, indptr[states + 1] - 1)
        return indices[pos]

    x = np.full(chains, start, dtype=np.int64)
    for _ in range(burn):
        x = step(x)
    counts = np.zeros(n, dtype=np.int64)
    buf = np.empty((chunk, chains), dtype=np.int64)
    done = 0
    while done < steps:
        m = min(chunk, steps - done)
        for t in range(m):
            x = step(x)
            buf[t] = x
        counts += np.bincount(buf[:m].ravel(), minlength=n)
        done += m
    return counts


def simulate_batches(P: sp.csr_matrix, start: int, batches: int = 8, seed: int = 0,
                     **kw) -> list[np.ndarray]:
    """Independent simulation batches (visit counts), for batch-means error bars."""
    return [simulate_visits(P, start, seed=seed + 1000 * b + 1, **kw) for b in range(batches)]


def batch_estimate(batches: list[np.ndarray], cost: np.ndarray) -> tuple[float, float]:
    """Simulated time average of `cost` and its batch-means standard error."""
    est = np.array([float(c @ cost) / c.sum() for c in batches])
    se = float(est.std(ddof=1) / np.sqrt(len(est))) if len(est) > 1 else float("nan")
    return float(est.mean()), se
