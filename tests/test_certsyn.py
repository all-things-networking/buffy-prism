"""Tests for the certsyn prototype: python tests/test_certsyn.py (or pytest, if installed).

The kernel tests need no compiler; the Buffy test runs only when buffyc-mc is available.
"""

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from certsyn.analysis import stationary  # noqa: E402
from certsyn.basis import build_basis, grid_basis  # noqa: E402
from certsyn.certify import certify, certify_tuned, verify  # noqa: E402
from certsyn.model import Kernel, find_compiler, lump  # noqa: E402


def birth_death(n=31, up=0.3, down=0.5) -> Kernel:
    rows, cols, vals = [], [], []
    for s in range(n):
        u = up if s < n - 1 else 0.0
        d = down if s > 0 else 0.0
        for t, p in ((s + 1, u), (s - 1, d), (s, 1 - u - d)):
            if p > 0:
                rows.append(s)
                cols.append(t)
                vals.append(p)
    P = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    q = np.arange(n)
    return Kernel(name="bd", P=P, vars={"q": q}, ranges={"q": (0, n - 1)}, rewards={}, initial=0)


def test_certificate_is_sound_and_tight_on_birth_death():
    k = birth_death()
    pi, _ = stationary(k.P)
    q = k.var("q")
    for b in (5, 10, 20):
        c = (q >= b).astype(float)
        cert, _ = certify_tuned(k.P, c, lambda t: build_basis(
            k, ["q"], thetas=(0.05, 0.3, 1.0), splits={"q": [b]},
            extra_thetas={"q": [t["q"]]}), ["q"], grid=8, refine=6)
        exact = float(pi @ c)
        assert cert.g >= exact * (1 - 1e-9)          # sound
        assert cert.g <= 1.1 * exact                 # tight: the template contains the answer


def test_any_function_gives_a_valid_bound():
    """Soundness of the certificate form: for any F the verifier's value is >= the true
    stationary average, so a bad certificate can only be loose, never wrong."""
    k = birth_death()
    pi, _ = stationary(k.P)
    c = (k.var("q") >= 8).astype(float)
    rng = np.random.default_rng(1)
    for _ in range(20):
        F = rng.normal(size=k.n) * 10
        g, _, _ = verify(k.P, c, F)
        assert g >= float(pi @ c)


def test_untuned_template_is_still_sound():
    k = birth_death()
    pi, _ = stationary(k.P)
    c = (k.var("q") >= 15).astype(float)
    cert = certify(k.P, c, build_basis(k, ["q"], thetas=(0.1,)))
    assert cert.g >= float(pi @ c)


def test_buffy_queue_if_compiler_available():
    try:
        find_compiler()
    except FileNotFoundError:
        print("skipped: buffyc-mc not available")
        return
    from certsyn.model import build
    k = build(ROOT / "experiments" / "certsyn" / "models" / "queue1.buffy")
    pi, _ = stationary(k.P)
    q = k.var("q_ib")
    c = (q >= 15).astype(float)
    cert, _ = certify_tuned(k.P, c, lambda t: build_basis(
        k, ["q_ib"], thetas=(0.05, 0.3, 1.0), splits={"q_ib": [15]},
        extra_thetas={"q_ib": [t["q_ib"]]}), ["q_ib"])
    exact = float(pi @ c)
    assert exact <= cert.g <= 1.1 * exact



def test_lower_bound_form_is_sound_and_tight():
    """For any F, min_s (c + PF - F) is at most the stationary average; certifying the upper
    bound of cmax - c gives a lower bound of c."""
    k = birth_death()
    pi, _ = stationary(k.P)
    c = (k.var("q") >= 10).astype(float)
    exact = float(pi @ c)
    rng = np.random.default_rng(2)
    for _ in range(20):
        F = rng.normal(size=k.n) * 10
        assert float((c + k.P @ F - F).min()) <= exact
    cert, _ = certify_tuned(k.P, c.max() - c, lambda t: build_basis(
        k, ["q"], thetas=(0.05, 0.3, 1.0), splits={"q": [10]},
        extra_thetas={"q": [t["q"]]}), ["q"], grid=8, refine=6)
    lower = c.max() - cert.g
    assert 0.99 * exact <= lower <= exact * (1 + 1e-9)


def _with_noise(k: Kernel, lumpable: bool) -> Kernel:
    """k with an extra coin z, redrawn every step. When `lumpable`, the future ignores z;
    otherwise z = 1 blocks the up move."""
    n = k.n
    P = k.P.toarray()
    big = np.zeros((2 * n, 2 * n))
    for z in (0, 1):
        rows = P.copy()
        if not lumpable and z == 1:
            for s in range(n - 1):
                rows[s, s] += rows[s, s + 1]
                rows[s, s + 1] = 0.0
        for z2 in (0, 1):
            big[z * n:(z + 1) * n, z2 * n:(z2 + 1) * n] = 0.5 * rows
    q = np.tile(k.var("q"), 2)
    zv = np.repeat([0, 1], n)
    return Kernel(name="bdz", P=sp.csr_matrix(big), vars={"q": q, "z": zv},
                  ranges={"q": k.ranges["q"], "z": (0, 1)},
                  rewards={"r": (q >= 8).astype(float)}, initial=0)


def test_lumping_is_exact_and_checked():
    k = _with_noise(birth_death(), lumpable=True)
    lk, cls = lump(k, ["z"])
    assert lk.n == k.n // 2 and set(lk.vars) == {"q"}
    pi, _ = stationary(k.P)
    lpi, _ = stationary(lk.P)
    assert abs(float(pi @ k.rewards["r"]) - float(lpi @ lk.rewards["r"])) < 1e-12
    # A certificate of the lumped chain lifts to the original one with the same value.
    c = lk.rewards["r"]
    cert = certify(lk.P, c, build_basis(lk, ["q"], thetas=(0.05, 0.3, 1.0)))
    g0, _, _ = verify(k.P, k.rewards["r"], cert.F[cls])
    assert abs(g0 - cert.g) < 1e-9
    try:
        lump(_with_noise(birth_death(), lumpable=False), ["z"])
    except ValueError:
        pass
    else:
        raise AssertionError("a chain whose future reads z must not be lumped")



def test_grid_template_is_sparse_sound_and_exact_at_spacing_one():
    """A grid with knot spacing 1 can represent any function of the queue, so its certificate
    is the exact value; a coarser grid is still sound."""
    k = birth_death()
    pi, _ = stationary(k.P)
    c = (k.var("q") >= 12).astype(float)
    exact = float(pi @ c)
    fine = grid_basis(k, ["q"], {"q": 1})
    assert sp.issparse(fine.Phi) and fine.K == k.n
    assert abs(certify(k.P, c, fine).g - exact) <= 1e-6 * exact
    coarse = certify(k.P, c, grid_basis(k, ["q"], {"q": 4}))
    assert coarse.g >= exact * (1 - 1e-9)


def _toy_policy_kernel(consts, N=30, arrivals=((0, 0.7), (1, 0.1), (2, 0.2)), T=5,
                      twice=False):
    """A queue with batch arrivals (mean 0.5), served with probability HS below T and HL from
    T on (observed before the arrival). Each step also pays an effort equal to the service
    probability. With `twice` the long-queue probability is used for two draws per step (not
    affine)."""
    hs, hl = float(consts["HS"]), float(consts["HL"])
    rows, cols, vals = [], [], []
    effort = np.zeros(N + 1)
    for q in range(N + 1):
        h = hs if q < T else hl
        if twice and q >= T:
            h = hl * hl
        effort[q] = h
        for a, pa in arrivals:
            for s_, ps in ((0, 1 - h), (1, h)):
                nq = min(N, max(0, q + a - (s_ if q > 0 else 0)))
                rows.append(q); cols.append(nq); vals.append(pa * ps)
    P = sp.csr_matrix((vals, (rows, cols)), shape=(N + 1, N + 1))
    P.sum_duplicates()
    return Kernel(name="toy", P=P, vars={"q": np.arange(N + 1)}, ranges={"q": (0, N)},
                  rewards={"effort": effort}, initial=0, consts=dict(consts))


def _toy_spec():
    from certsyn.synth import CostSpec, Spec
    spec = Spec(program=Path("toy"), holes={}, queues=["q"], modes=[], thetas=[0.05, 0.3, 1.0],
                costs=[CostSpec(name="effort", reward="effort", queue="q"),
                       CostSpec(name="tail", tail="q", at=12)],
                require={"effort": 0.6}, minimise="tail",
                search={"support_thetas": [0.3]},
                policy={"holes": ["HS", "HL"], "start": 0.7, "iterations": 40})
    spec.kernel = lambda consts, workdir=None: _toy_policy_kernel(consts)
    return spec


def test_policy_holes_are_affine_and_checked():
    from certsyn.policy import affine_kernel
    ak = affine_kernel(lambda c: _toy_policy_kernel(c), ["HS", "HL"])
    assert ak.check_error < 1e-12
    x = {"HS": 0.3, "HL": 0.9}
    direct = _toy_policy_kernel(x)
    assert abs(ak.at([0.3, 0.9]).P - direct.P).max() < 1e-14
    assert np.abs(ak.at([0.3, 0.9]).rewards["effort"] - direct.rewards["effort"]).max() < 1e-14
    try:
        affine_kernel(lambda c: _toy_policy_kernel(c, twice=True), ["HS", "HL"])
    except ValueError:
        pass
    else:
        raise AssertionError("a hole drawn twice per step must be rejected")


def test_policy_synthesis_is_sound_and_improves():
    from certsyn.policy import synthesise_policy
    spec = _toy_spec()
    res = synthesise_policy(spec, log=lambda s: None)
    assert res["feasible"]
    hist = [h["certified"]["tail"] for h in res["history"] if h["phase"] == 2]
    assert all(b <= a * (1 + 1e-9) for a, b in zip(hist, hist[1:]))
    assert hist[-1] < hist[0]
    # Sound at the chosen policy, and close to the best policy of the class.
    k = _toy_policy_kernel(res["policy"])
    pi, _ = stationary(k.P)
    exact_tail = float(pi @ (k.var("q") >= 12))
    exact_effort = float(pi @ k.rewards["effort"])
    assert res["certified"]["tail"] >= exact_tail * (1 - 1e-9)
    assert res["certified"]["effort"] >= exact_effort * (1 - 1e-9)
    assert exact_effort <= 0.6
    best = np.inf
    for hs in np.linspace(0, 1, 41):
        for hl in np.linspace(0, 1, 41):
            kk = _toy_policy_kernel({"HS": hs, "HL": hl})
            p, _ = stationary(kk.P, refine=0)
            if p @ kk.rewards["effort"] <= 0.6:
                best = min(best, float(p @ (kk.var("q") >= 12)))
    print(f"  toy policy {res['policy']}: certified tail {res['certified']['tail']:.3e}, "
          f"exact {exact_tail:.3e}, best of class {best:.3e}")
    assert res["certified"]["tail"] <= 3 * best


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
