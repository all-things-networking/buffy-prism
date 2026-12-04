"""Figures for docs/notes/certsyn-template-synthesis.md.

Every figure is computed from the two certsyn models with the certsyn code itself; the
synthesis figure also reads the committed gate results (results/g1_gate.json).

Usage (from the repo root; about two minutes):
  BUFFYC=/path/to/buffyc-mc .venv/bin/python experiments/certsyn/figures.py
Writes PNGs to docs/notes/figures/certsyn/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from certsyn.analysis import stationary  # noqa: E402
from certsyn.basis import build_basis, queue_features  # noqa: E402
from certsyn.certify import certify, certify_tuned, verify  # noqa: E402
from certsyn.model import build  # noqa: E402
from certsyn.synth import Spec  # noqa: E402

OUT = ROOT / "docs" / "notes" / "figures" / "certsyn"

# Reference palette (dataviz skill): categorical slots 1-3, text inks, recessive grid.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "lines.linewidth": 1.6, "lines.markersize": 4.5,
    "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 150,
    "savefig.bbox": "tight", "savefig.facecolor": "white",
})

QUEUE1 = HERE / "models" / "queue1.buffy"
THETAS = (0.05, 0.3, 1.0)
THETA_STAR = 0.5880          # root of the arrival increment's log-MGF for queue1 (Kingman)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


def queue1_basis(k, b=None, theta=None, split=True):
    return build_basis(k, ["q_ib"], thetas=THETAS,
                       splits={"q_ib": [b]} if (split and b is not None) else None,
                       extra_thetas={"q_ib": [theta]} if theta is not None else None)


def relative_value(P, c, g, i0):
    """Exact solution of (I - P) h = c - g with h[i0] = 0 (the Poisson equation)."""
    n = P.shape[0]
    A = (sp.eye(n) - P).toarray()
    rhs = c - g
    A[i0, :] = 0.0
    A[i0, i0] = 1.0
    rhs[i0] = 0.0
    return np.linalg.solve(A, rhs)


# --- 1. what a certificate has to look like --------------------------------------------------

def fig_relative_value(k, pi):
    q = k.var("q_ib")
    o = np.argsort(q)
    b = 20
    c = (q >= b).astype(float)
    exact = float(pi @ c)
    i0 = int(np.flatnonzero(q == 0)[0])
    h = relative_value(k.P, c, exact, i0)
    cert, _ = certify_tuned(k.P, c, lambda t: queue1_basis(k, b, t["q_ib"]), ["q_ib"])
    F = cert.F - cert.F[i0]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3))
    ax = axes[0]
    ax.plot(q[o], h[o], color=BLUE, label="exact relative value h")
    ax.plot(q[o], F[o], color=ORANGE, ls=(0, (4, 2)), label="certificate F (template)")
    ax.axvline(b, color=INK2, lw=0.8, ls=":")
    ax.text(b + 0.8, ax.get_ylim()[1] * 0.45, f"b = {b}", color=INK2)
    ax.set(xlabel="backlog q", ylabel="value (h(0) = F(0) = 0)",
           title="Certificate for P(q ≥ 20): the function itself")
    ax.legend(loc="upper left")

    ax = axes[1]
    dh, dF = np.diff(h[o]), np.diff(F[o])
    ax.semilogy(q[o][:-1], dh, color=BLUE, label="h(q+1) − h(q)")
    ax.semilogy(q[o][:-1], np.maximum(dF, 1e-12), color=ORANGE, ls=(0, (4, 2)),
                label="F(q+1) − F(q)")
    ax.axvline(b, color=INK2, lw=0.8, ls=":")
    ax.set_ylim(top=dh.max() * 40)
    ax.text(b + 2, 1e-3, f"below b: slope {np.log(dh[15] / dh[10]) / 5:.3f} per packet\n"
            f"(the queue's decay rate θ* = {THETA_STAR})", color=INK2)
    ax.text(b + 2, dh[b + 10] * 3, "above b: constant, so h is linear", color=INK2)
    ax.set(xlabel="backlog q", ylabel="increment (log scale)",
           title="Its increments: exponential below b, constant above")
    ax.legend(loc="center right")
    save(fig, "relative-value.png")
    return cert, exact


# --- 2. the feature dictionary ----------------------------------------------------------------

def fig_features(sched_basis):
    B, b = 60, 20
    qs = np.arange(0, B)
    feats, names = queue_features(qs, B, THETAS, knots=[0, 15, 30, 45], splits=[b])
    f = dict(zip(names, feats))
    colors = dict(zip(THETAS, (BLUE, ORANGE, AQUA)))

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.6))
    panels = [
        ("Exponentials  exp(θ(q − B))", lambda th: f"exp{th:g}"),
        ("Below the split  exp(θ(q − b))·1{q < b}", lambda th: f"exp{th:g}<{b}"),
        ("Above the split  exp(θ(q − B))·1{q ≥ b}", lambda th: f"exp{th:g}>={b}"),
    ]
    for ax, (title, key) in zip(axes[0], panels):
        for th in THETAS:
            ax.plot(qs, f[key(th)], color=colors[th], label=f"θ = {th:g}")
        ax.axvline(b, color=INK2, lw=0.8, ls=":")
        ax.set(title=title, xlabel="backlog q", ylim=(-0.04, 1.08))
    axes[0][0].legend(loc="upper left")

    ax = axes[1][0]
    for kn in (0, 15, 20, 30, 45):
        y = f[f"ramp{kn}"]
        ax.plot(qs, y, color=INK2, lw=1.2)
        ax.text(B + 0.5, y[-1], f"k = {kn}", color=INK2, ha="left", va="center", fontsize=8)
    ax.set(title="Ramps  (q − k)⁺ / B", xlabel="backlog q", ylim=(-0.04, 1.08), xlim=(-3, 70))

    ax = axes[1][1]
    for name, label, col in ((f"ge{b}", f"1{{q ≥ {b}}}", BLUE), ("zero", "1{q = 0}", ORANGE),
                             ("full", "1{q ≥ B − 1}", AQUA)):
        ax.step(qs, f[name], where="mid", color=col, label=label)
    ax.set(title="Indicators", xlabel="backlog q", ylim=(-0.04, 1.08))
    ax.legend(loc="center right")

    # Singular values of a two-queue, mode-indexed basis: why the LP works in an orthonormal one.
    ax = axes[1][2]
    s = np.linalg.svd(sched_basis.Phi, compute_uv=False)
    keep = s > 1e-10 * s[0]
    ax.semilogy(np.arange(len(s))[keep], s[keep], ".", color=BLUE, label="kept")
    ax.semilogy(np.arange(len(s))[~keep], np.maximum(s[~keep], 1e-18), ".", color=ORANGE,
                label="dropped (< 1e-10 · max)")
    ax.set(title=f"Singular values of Φ (scheduler, {len(s)} columns)",
           xlabel="index", ylabel="singular value")
    ax.legend(loc="lower left")
    fig.tight_layout()
    save(fig, "features.png")


# --- 3. residuals: where the bound is decided -----------------------------------------------

VARIANTS = (
    ("fixed θ grid", BLUE, dict(split=False, tune=False)),
    ("+ region split at b", ORANGE, dict(split=True, tune=False)),
    ("+ tuned decay rate", AQUA, dict(split=True, tune=True)),
)


def certify_variant(k, c, b, split, tune):
    if tune:
        cert, _ = certify_tuned(k.P, c, lambda t: queue1_basis(k, b, t["q_ib"], split),
                                ["q_ib"])
        return cert
    return certify(k.P, c, queue1_basis(k, b, None, split))


FLOOR = 0.1


def fig_residuals(k, pi):
    q = k.var("q_ib")
    o = np.argsort(q)
    b = 24
    c = (q >= b).astype(float)
    exact = float(pi @ c)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for label, col, kw in VARIANTS:
        cert = certify_variant(k, c, b, **kw)
        _, _, r = verify(k.P, c, cert.F)
        ax.semilogy(q[o], np.maximum(r[o] / exact, FLOOR), color=col, marker="o", ms=2.5,
                    label=f"{label}: max = {cert.g / exact:.2f}× exact")
    ax.axhline(1.0, color=INK2, lw=0.8, ls=":")
    ax.text(61, 1.0, "exact\nvalue", color=INK2, va="center")
    ax.axvline(b, color=INK2, lw=0.8, ls=":")
    ax.text(b + 0.5, 1100, f"b = {b}", color=INK2, va="top")
    ax.set(xlabel=f"backlog q   (states with slack, r < {FLOOR:g} × exact, drawn at the floor)",
           ylabel="r(q) / exact,  r = c + PF − F",
           title=f"Residual of each certificate for P(q ≥ {b}); the bound is its maximum",
           ylim=(FLOOR / 1.5, 2000), xlim=(-2, 66))
    ax.legend(loc="upper left")
    save(fig, "residuals.png")


def fig_ablation(k, pi):
    q = k.var("q_ib")
    bs = list(range(11, 28))
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for label, col, kw in VARIANTS:
        ratios = []
        for b in bs:
            c = (q >= b).astype(float)
            ratios.append(certify_variant(k, c, b, **kw).g / float(pi @ c))
        ax.semilogy(bs, ratios, color=col, marker="o", label=label)
    ax.axhline(5.0, color=INK2, lw=0.8, ls=":")
    ax.text(bs[0], 5.6, "G1 bar: 5×", color=INK2)
    ax.set(xlabel="threshold b (exact tail from 1.6e-3 at b = 11 to 1.3e-7 at b = 27)",
           ylabel="certified / exact (log)", title="What each template ingredient buys (single queue)")
    ax.legend(loc="upper left")
    save(fig, "ablation.png")


# --- 4. tuning the decay rate -----------------------------------------------------------------

def fig_theta(k, pi):
    q = k.var("q_ib")
    thetas = np.exp(np.linspace(np.log(0.01), np.log(3.0), 40))
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for b, col in ((12, BLUE), (20, ORANGE), (27, AQUA)):
        c = (q >= b).astype(float)
        exact = float(pi @ c)
        r = [certify(k.P, c, queue1_basis(k, b, th)).g / exact for th in thetas]
        ax.loglog(thetas, r, color=col, label=f"b = {b}  (exact {exact:.1e})")
    ax.axvline(THETA_STAR, color=INK2, lw=0.8, ls=":")
    ax.text(0.011, 2.0, f"dotted: θ* = {THETA_STAR}, the queue's own decay rate", color=INK2)
    ax.set(xlabel="extra decay rate θ in the template (log)",
           ylabel="certified / exact (log)",
           title="Certified bound as a function of the tuned decay rate")
    ax.legend(loc="upper left")
    save(fig, "theta-search.png")


# --- 5. two queues and a mode: the scheduler's certificate ----------------------------------

def sched_tail_certificate():
    spec = Spec.load(HERE / "sched2.toml")
    k = build(spec.program, {"P": 0.75})
    support = spec.search["support_thetas"]
    basis = build_basis(k, ["sched_ib0", "sched_ib1"], modes=["on"], thetas=spec.thetas,
                        splits={"sched_ib0": [20]}, extra_thetas={"sched_ib0": [0.3866]},
                        queue_thetas={"sched_ib1": support}, knots={"sched_ib1": [0]})
    c = (k.var("sched_ib0") >= 20).astype(float)
    cert = certify(k.P, c, basis, "P(q0 >= 20)")
    return k, basis, cert


def fig_sched_certificate(k, cert):
    q0, q1, on = k.var("sched_ib0"), k.var("sched_ib1"), k.var("on")
    F = cert.F - cert.F.min()
    vmax = np.quantile(F, 0.995)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), sharey=True)
    for ax, mode, title in ((axes[0], 0, "phase off (flow 0 quiet)"),
                            (axes[1], 1, "phase on (flow 0 bursting)")):
        grid = np.full((41, 41), np.nan)
        m = on == mode
        grid[q1[m], q0[m]] = F[m]
        im = ax.imshow(grid, origin="lower", cmap=SEQ, vmin=0, vmax=vmax, aspect="auto")
        ax.axvline(20, color="white", lw=1.0, ls=":")
        ax.set(title=title, xlabel="flow 0 backlog q0")
        ax.grid(False)
    axes[0].set_ylabel("flow 1 backlog q1")
    cb = fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02)
    cb.set_label("certificate F (shifted to min 0)")
    cb.outline.set_edgecolor(GRID)
    fig.suptitle(f"Certificate for P(q0 ≥ 20) at P = 0.75 (certified value {cert.g:.2e})",
                 x=0.06, y=1.03, ha="left", fontsize=10.5)
    save(fig, "scheduler-certificate.png")


# --- 6. the synthesis loop's view -----------------------------------------------------------

def fig_synthesis():
    rep = json.loads((HERE / "results" / "g1_gate.json").read_text())
    evals = sorted(rep["models"]["sched2"]["synthesis"]["evaluations"],
                   key=lambda e: float(e["holes"]["P"]))
    Ps = [float(e["holes"]["P"]) for e in evals]
    spec = Spec.load(HERE / "sched2.toml")
    exact = {"loss0": [], "loss1": [], "tail0": []}
    for P in Ps:
        k = build(spec.program, {"P": P})
        pi, _ = stationary(k.P)
        for cost in spec.costs:
            exact[cost.name].append(float(pi @ cost.vector(k)) / cost.per)
    cert = {n: [e["certified"][n] for e in evals] for n in exact}
    best = float(rep["models"]["sched2"]["synthesis"]["best"]["holes"]["P"])

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))
    ax = axes[0]
    for name, col, label in (("loss0", BLUE, "flow 0"), ("loss1", ORANGE, "flow 1")):
        ax.semilogy(Ps, cert[name], color=col, marker="o", label=f"{label}, certified")
        ax.semilogy(Ps, exact[name], color=col, ls=(0, (4, 2)), label=f"{label}, exact")
    ax.axhline(1e-5, color=INK, lw=0.9)
    ax.text(Ps[-1] + 0.005, 6e-6, "requirement: loss ≤ 1e-5", color=INK, ha="right", va="top")
    ax.set_ylim(1e-17, 3e-4)
    ax.axvline(best, color=INK2, lw=0.8, ls=":")
    ax.set(xlabel="hole P (serve flow 0 when both queues are backlogged)",
           ylabel="drops per arrival (log)", title="Requirements: both loss rates")
    ax.legend(loc="lower center", fontsize=8, ncol=2)

    ax = axes[1]
    ax.semilogy(Ps, cert["tail0"], color=BLUE, marker="o", label="certified")
    ax.semilogy(Ps, exact["tail0"], color=BLUE, ls=(0, (4, 2)), label="exact")
    feas = [e["feasible"] for e in evals]
    for P, ok in zip(Ps, feas):
        if ok:
            ax.axvspan(P - 0.025, P + 0.025, color=AQUA, alpha=0.15, lw=0)
    ax.axvline(best, color=INK2, lw=0.8, ls=":")
    ax.text(best + 0.01, max(cert["tail0"]) * 0.6, f"chosen P = {best:g}", color=INK2)
    ax.set(xlabel="hole P", ylabel="P(q0 ≥ 20) (log)",
           title="Objective: flow 0's tail (shaded: certified feasible)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    save(fig, "synthesis.png")


def main():
    k = build(QUEUE1)
    pi, _ = stationary(k.P)
    fig_relative_value(k, pi)
    fig_residuals(k, pi)
    fig_ablation(k, pi)
    fig_theta(k, pi)
    ks, basis, cert = sched_tail_certificate()
    fig_features(basis)
    fig_sched_certificate(ks, cert)
    fig_synthesis()


if __name__ == "__main__":
    main()
