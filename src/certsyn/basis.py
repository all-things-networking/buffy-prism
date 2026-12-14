"""Certificate templates: the basis functions a certificate F = sum_k a_k phi_k is built from.

Per queue q (capacity B), the 1-D features are
  1, exp(theta (q - B)) for theta on a fixed grid, ramps (q - k)^+ / B at knots k,
  1{q = 0} and 1{q >= B - 1}.
Features of different queues are multiplied (all products up to `order` queues), and every
product is copied once per joint value of the mode variables (phases, scheduler registers):
the mode-indexed potentials of the proposal. Columns are scaled to max |phi| = 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
import scipy.sparse as sp

from .model import Kernel

DEFAULT_THETAS = (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5)


@dataclass
class Basis:
    Phi: np.ndarray      # n x K (dense), or a scipy sparse matrix for grid templates
    names: list[str]

    @property
    def K(self) -> int:
        return self.Phi.shape[1]


def queue_features(q: np.ndarray, cap: int, thetas, knots,
                   splits=()) -> tuple[list[np.ndarray], list[str]]:
    """1-D features of one queue.

    `splits` are region boundaries (typically a tail threshold b): every exponential is also
    included restricted to each side of each split, so that the certificate can be exponential
    below b and linear above it, as the relative value function of 1{q >= b} is.
    """
    q = q.astype(float)
    feats, names = [], []
    for th in thetas:
        feats.append(np.exp(th * (q - cap)))
        names.append(f"exp{th:g}")
        for k in splits:
            below = q < k
            feats.append(np.where(below, np.exp(th * (q - k)), 0.0))
            names.append(f"exp{th:g}<{k}")
            feats.append(np.where(~below, np.exp(th * (q - cap)), 0.0))
            names.append(f"exp{th:g}>={k}")
    for k in sorted(set(int(k) for k in list(knots) + list(splits))):
        if 0 <= k < cap:
            feats.append(np.maximum(q - k, 0.0) / cap)
            names.append(f"ramp{k}")
    for k in splits:
        feats.append((q >= k).astype(float))
        names.append(f"ge{k}")
    feats.append((q == 0).astype(float))
    names.append("zero")
    feats.append((q >= cap - 1).astype(float))
    names.append("full")
    return feats, names


def build_basis(k: Kernel, queues: list[str], modes: list[str] | None = None,
                thetas=DEFAULT_THETAS, knots: dict[str, list[int]] | None = None,
                order: int = 2, splits: dict[str, list[int]] | None = None,
                extra_thetas: dict[str, list[float]] | None = None,
                queue_thetas: dict[str, list[float]] | None = None) -> Basis:
    """`thetas` apply to every queue unless `queue_thetas[q]` overrides them;
    `extra_thetas[q]` adds tuned rates for queue q."""
    modes = modes or []
    knots = knots or {}
    splits = splits or {}
    extra_thetas = extra_thetas or {}
    queue_thetas = queue_thetas or {}
    per_queue = []
    for name in queues:
        cap = k.cap(name)
        ks = knots.get(name, [0, cap // 4, cap // 2, (3 * cap) // 4])
        ths = list(queue_thetas.get(name, thetas)) + list(extra_thetas.get(name, []))
        f, nm = queue_features(k.var(name), cap, ths, ks, splits.get(name, ()))
        per_queue.append((name, f, nm))

    cols = [np.ones(k.n)]
    names = ["1"]
    for r in range(1, min(order, len(per_queue)) + 1):
        for group in combinations(per_queue, r):
            for choice in product(*[range(len(g[1])) for g in group]):
                v = np.ones(k.n)
                label = []
                for (qn, f, nm), i in zip(group, choice):
                    v = v * f[i]
                    label.append(f"{qn}:{nm[i]}")
                cols.append(v)
                names.append("*".join(label))

    if modes:
        mode_vals = np.stack([k.var(m) for m in modes], axis=1)
        uniq = np.unique(mode_vals, axis=0)
        base_cols, base_names = cols, names
        cols, names = [], []
        for u in uniq:
            ind = np.all(mode_vals == u, axis=1).astype(float)
            tag = ",".join(f"{m}={int(x)}" for m, x in zip(modes, u))
            for c, nm in zip(base_cols, base_names):
                cols.append(c * ind)
                names.append(f"[{tag}]{nm}")

    Phi = np.stack(cols, axis=1)
    scale = np.abs(Phi).max(axis=0)
    keep = scale > 0
    Phi = Phi[:, keep] / scale[keep]
    names = [nm for nm, kp in zip(names, keep) if kp]
    return Basis(Phi=Phi, names=names)


def orthonormalise(basis: Basis, rcond: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """An orthonormal basis Q of span(Phi) (dropping near-dependent directions) and the map T
    with Phi[:, kept] ~ Q T. Exponentials on a theta grid are nearly collinear; solving the LP
    over Q keeps coefficients of order 1 and the LP numerically honest. The certificate is the
    vector F = Q b either way."""
    U, s, Vt = np.linalg.svd(basis.Phi, full_matrices=False)
    k = int(np.sum(s > rcond * s[0]))
    return U[:, :k], (np.diag(s[:k]) @ Vt[:k])


def _hat_cell(x: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray, int]:
    """For knots 0, step, 2 step, ...: each value's two neighbouring knots (n x 2) and their
    piecewise-linear weights (n x 2), and the number of knots."""
    x = x.astype(float)
    nk = max(2, int(np.ceil(x.max() / step)) + 1)
    j = np.minimum((x // step).astype(np.int64), nk - 2)
    t = (x - j * step) / step
    return np.stack([j, j + 1], axis=1), np.stack([1 - t, t], axis=1), nk


def grid_basis(k: Kernel, coords: list[str], steps: dict[str, int], modes: list[str] | None = None,
               default_step: int = 2) -> Basis:
    """Piecewise-linear certificates: tensor-product hat functions on a grid over `coords`
    (knot spacing per coordinate; 1 makes the template exact along that coordinate), one copy
    per joint value of the mode variables. The functions are local, so the LP is sparse and no
    exponential rates need tuning; the price is more terms than the exponential templates."""
    n = k.n
    idx = np.zeros((n, 1), dtype=np.int64)       # each state's cell corners (flattened index)
    wts = np.ones((n, 1))                        # and their multilinear weights
    for x in coords:
        jj, w, nk = _hat_cell(k.var(x), int(steps.get(x, default_step)))
        idx = (idx[:, :, None] * nk + jj[:, None, :]).reshape(n, -1)
        wts = (wts[:, :, None] * w[:, None, :]).reshape(n, -1)
    if modes:
        key = np.stack([k.var(m) for m in modes], axis=1)
        _, grp = np.unique(key, axis=0, return_inverse=True)
        idx = idx * (int(grp.max()) + 1) + grp.ravel()[:, None]
    Phi = sp.csr_matrix((wts.ravel(), (np.repeat(np.arange(n), idx.shape[1]), idx.ravel())))
    Phi.sum_duplicates()
    Phi.eliminate_zeros()
    used = np.flatnonzero(Phi.getnnz(axis=0) > 0)
    return Basis(Phi=Phi[:, used].tocsr(), names=[f"hat{int(u)}" for u in used])
