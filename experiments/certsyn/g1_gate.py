"""Gate G1 of the certified-synthesis proposal, on the certsyn prototype.

G1 (first milestone): one certified tail within about 5x of the true tail; the Tier-1 bar is
certified delay/loss tails within about 2-5x of the true ones at probabilities 1e-3 to 1e-6.

For each model this script
  1. (sched2 only) synthesises the hole P from `sched2.toml`, accepting a candidate only on the
     strength of its certificates;
  2. certifies the stationary tails P(q >= b) for every threshold b whose true tail lies in
     [1e-7, 2e-3], and the long-run loss rate of every queue;
  3. compares each certified bound with the exact stationary value (sparse solve) and with
     simulation (batch means), and, for the single queue, with Kingman's martingale bound.

Usage (from the repo root):
  BUFFYC=/path/to/buffyc-mc .venv/bin/python experiments/certsyn/g1_gate.py [--quick]
Writes experiments/certsyn/results/g1_gate.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from certsyn.analysis import batch_estimate, simulate_batches, stationary  # noqa: E402
from certsyn.basis import build_basis  # noqa: E402
from certsyn.certify import certify, certify_tuned  # noqa: E402
from certsyn.model import build  # noqa: E402
from certsyn.synth import Spec, synthesise  # noqa: E402

LO, HI = 1e-7, 2e-3          # thresholds whose exact tail falls in this window are reported
G1_WINDOW = (1e-6, 1e-3)     # the gate's window
G1_RATIO = 5.0


def tail_rows(k, pi, sims, queue, others, modes, thetas, support, log):
    """Certify P(queue >= b) over the thresholds in the window; one decay-rate search, reused."""
    q = k.var(queue)
    exact = {b: float(pi @ (q >= b)) for b in range(1, k.cap(queue) + 1)}
    bs = [b for b, v in exact.items() if LO <= v <= HI]
    if not bs:
        return []
    bs = sorted(set(bs[::max(1, len(bs) // 9)] + [bs[-1]]))    # at most about 10 thresholds
    b_mid = bs[len(bs) // 2]

    def make_basis(th, b):
        return build_basis(k, [queue] + others, modes=modes, thetas=thetas,
                           splits={queue: [b]}, extra_thetas={queue: [th]},
                           queue_thetas={o: support for o in others},
                           knots={o: [0] for o in others})

    t0 = time.time()
    cert, th = certify_tuned(k.P, (q >= b_mid).astype(float),
                             lambda t: make_basis(t[queue], b_mid), [queue],
                             f"P({queue}>={b_mid})", grid=8, refine=6, sweeps=1)
    theta = th[queue]
    log(f"  {queue}: decay rate {theta:.4f} tuned at b={b_mid} "
        f"({cert.info['evaluations']} LPs, {time.time() - t0:.0f}s)")
    rows = []
    for b in bs:
        c = (q >= b).astype(float)
        cb = cert if b == b_mid else certify(k.P, c, make_basis(theta, b), f"P({queue}>={b})")
        sim, se = batch_estimate(sims, c) if sims else (float("nan"), float("nan"))
        rows.append({"cost": f"P({queue} >= {b})", "queue": queue, "b": b,
                     "certified": cb.g, "exact": exact[b], "simulated": sim, "sim_se": se,
                     "ratio": cb.g / exact[b], "template_rank": cb.info["template_rank"],
                     "lp_seconds": round(cb.seconds, 1)})
        log(f"    b={b:3d} certified {cb.g:.3e}  exact {exact[b]:.3e}  sim {sim:.3e}"
            f"  ratio {cb.g / exact[b]:.3f}")
    return rows


def loss_rows(k, pi, sims, queues, modes, thetas, support, rewards, rates, log):
    rows = []
    for queue, rew in zip(queues, rewards):
        others = [o for o in queues if o != queue]
        c = k.rewards[rew]
        split = k.cap(queue) - 2

        def make_basis(t):
            return build_basis(k, [queue] + others, modes=modes, thetas=thetas,
                               splits={queue: [split]}, extra_thetas={queue: [t[queue]]},
                               queue_thetas={o: support for o in others},
                               knots={o: [0] for o in others})

        cert, _ = certify_tuned(k.P, c, make_basis, [queue], f"loss({queue})",
                                grid=8, refine=6, sweeps=1)
        ex = float(pi @ c)
        sim, se = batch_estimate(sims, c) if sims else (float("nan"), float("nan"))
        rate = rates[queue]
        rows.append({"cost": f"loss rate of {queue} (drops per arrival)", "queue": queue,
                     "certified": cert.g / rate, "exact": ex / rate,
                     "simulated": sim / rate, "sim_se": se / rate,
                     "ratio": cert.g / ex if ex > 0 else float("inf"),
                     "template_rank": cert.info["template_rank"]})
        log(f"    loss {queue}: certified {cert.g / rate:.3e} exact {ex / rate:.3e}"
            f" ratio {cert.g / ex:.3f}")
    return rows


def kingman_queue1(b: int) -> float:
    """Kingman's bound P(Q >= b) <= exp(-theta* b) for the infinite-buffer queue1 (arrivals
    {0: .45, 1: .30, 2: .25}, one departure per step); the finite buffer only lowers the tail."""
    def mgf(t):
        return 0.45 * np.exp(-t) + 0.30 + 0.25 * np.exp(t) - 1.0
    ts = brentq(mgf, 1e-6, 5.0)
    return float(np.exp(-ts * b))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="short simulation, coarse hole grid")
    ap.add_argument("--no-sim", action="store_true")
    args = ap.parse_args()
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    sim_kw = dict(chains=1000, steps=10_000, burn=1_000) if args.quick else \
        dict(chains=4000, steps=25_000, burn=2_000)
    batches = 4 if args.quick else 8
    report = {"window": G1_WINDOW, "ratio_bar": G1_RATIO, "models": {}}

    # --- queue1: single queue, Kingman comparison -------------------------------------------
    log("queue1: single queue, batch arrivals (mean 0.8), one departure per step")
    k = build(HERE / "models" / "queue1.buffy")
    pi, resid = stationary(k.P)
    sims = None if args.no_sim else simulate_batches(k.P, k.initial, batches, **sim_kw)
    rows = tail_rows(k, pi, sims, "q_ib", [], [], [0.05, 0.3, 1.0], [0.3], log)
    for r in rows:
        r["kingman"] = kingman_queue1(r["b"])
    rows += loss_rows(k, pi, sims, ["q_ib"], [], [0.05, 0.3, 1.0], [0.3], ["drops"],
                      {"q_ib": 0.8}, log)
    report["models"]["queue1"] = {"states": k.n, "stationary_residual": resid, "rows": rows}

    # --- sched2: synthesise P, then certify ----------------------------------------------------
    log("sched2: two flows, coarse observation, hole P (serve flow 0 when both backlogged)")
    spec = Spec.load(HERE / "sched2.toml")
    if args.quick:
        spec.holes = {"P": [0.5, 0.6, 0.7, 0.8]}
    t0 = time.time()
    syn = synthesise(spec, log=lambda s: log("  candidate " + s))
    best = syn["best"]
    log(f"  synthesised {best['holes']} feasible={best['feasible']} "
        f"objective={best['objective']:.3e} ({time.time() - t0:.0f}s)")
    k = build(spec.program, best["holes"])
    pi, resid = stationary(k.P)
    sims = None if args.no_sim else simulate_batches(k.P, k.initial, batches, **sim_kw)
    rows = []
    qs = ["sched_ib0", "sched_ib1"]
    support = spec.search.get("support_thetas", [0.3])
    for qn in qs:
        rows += tail_rows(k, pi, sims, qn, [o for o in qs if o != qn], ["on"],
                          spec.thetas, support, log)
    rows += loss_rows(k, pi, sims, qs, ["on"], spec.thetas, support, ["drops0", "drops1"],
                      {"sched_ib0": 0.5, "sched_ib1": 0.35}, log)
    report["models"]["sched2"] = {"states": k.n, "stationary_residual": resid,
                                  "synthesis": syn, "rows": rows}

    # --- gate --------------------------------------------------------------------------------
    # Tails and loss rates alike: every certified cost whose true value lies in the window.
    in_window = [r for m in report["models"].values() for r in m["rows"]
                 if G1_WINDOW[0] <= r["exact"] <= G1_WINDOW[1]]
    worst = max(r["ratio"] for r in in_window)
    report["gate"] = {"rows_in_window": len(in_window), "worst_ratio": worst,
                      "pass": bool(worst <= G1_RATIO)}
    log(f"G1: {len(in_window)} certified tails/loss rates in [1e-6, 1e-3]; worst certified/exact = "
        f"{worst:.3f} -> {'PASS' if worst <= G1_RATIO else 'FAIL'} (bar {G1_RATIO}x)")

    (out_dir / "g1_gate.json").write_text(json.dumps(report, indent=1, default=float))
    write_markdown(report, out_dir / "g1_gate.md", args)
    return 0 if report["gate"]["pass"] else 1


def write_markdown(report, path, args):
    def fmt(x):
        return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3g}"

    opts = [o for o, on in (("--quick", args.quick), ("--no-sim", args.no_sim)) if on]
    out = ["# Gate G1: certified tails against exact and simulated values", "",
           f"Options: {' '.join(opts) or 'none'}. "
           "Certified = sound upper bound from a certsyn certificate. Exact = stationary "
           "distribution by sparse solve. Simulated = batch means (± one standard error).", ""]
    g = report["gate"]
    out += [f"**G1 {'PASS' if g['pass'] else 'FAIL'}**: {g['rows_in_window']} tails and loss rates with true "
            f"value in [1e-6, 1e-3]; worst certified/exact ratio {g['worst_ratio']:.3f} "
            f"(bar {report['ratio_bar']}x).", ""]
    for name, m in report["models"].items():
        out += [f"## {name} ({m['states']} states)", ""]
        if "synthesis" in m:
            best = m["synthesis"]["best"]
            out += [f"Synthesised holes: `{best['holes']}` (certified objective "
                    f"{best['objective']:.3g}; feasible: {best['feasible']}).", "",
                    "| P | feasible | " + " | ".join(best["certified"]) + " |",
                    "|---|---|" + "---|" * len(best["certified"])]
            for e in sorted(m["synthesis"]["evaluations"], key=lambda e: e["holes"]["P"]):
                out.append(f"| {e['holes']['P']} | {e['feasible']} | " +
                           " | ".join(fmt(v) for v in e["certified"].values()) + " |")
            out += ["", "Costs with a requirement are certified only until they meet it, so their "
                    "columns are upper bounds, not the tightest certificate.", ""]
        has_k = any("kingman" in r for r in m["rows"])
        hdr = "| cost | certified | exact | simulated | certified/exact |"
        sep = "|---|---|---|---|---|"
        if has_k:
            hdr += " Kingman bound |"
            sep += "---|"
        out += [hdr, sep]
        for r in m["rows"]:
            sim = f"{fmt(r['simulated'])} ± {fmt(r['sim_se'])}"
            line = (f"| {r['cost']} | {fmt(r['certified'])} | {fmt(r['exact'])} | {sim} | "
                    f"{r['ratio']:.3f} |")
            if has_k:
                line += f" {fmt(r.get('kingman'))} |"
            out.append(line)
        out.append("")
    path.write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    sys.exit(main())
