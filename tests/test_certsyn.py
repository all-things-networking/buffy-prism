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
from certsyn.basis import build_basis  # noqa: E402
from certsyn.certify import certify, certify_tuned, verify  # noqa: E402
from certsyn.model import Kernel, find_compiler  # noqa: E402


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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
