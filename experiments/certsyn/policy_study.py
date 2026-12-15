"""Policy synthesis study: the four-cell scheduler of models/sched3.buffy.

For every threshold T of the spec, certsyn synthesises the four service probabilities
together with their certificates (certsyn.policy). The study then measures what that cost,
against ground truth that is not part of any certificate:

  - the exact costs of the synthesised policy (stationary distribution of its chain);
  - the best policy of the same class found from exact costs (a 6^4 grid over the four
    probabilities, then Nelder-Mead from the best feasible point): what a synthesiser with
    perfect analysis could reach;
  - the best single weight (sched2.buffy's class, the G1 result), exactly and certified;
  - the certificates checked again on the chain Buffy compiles for the chosen policy, and a
    simulation of that chain.

    python experiments/certsyn/policy_study.py [--T 8 16] [--log-dir DIR] [--no-baseline]
                                               [--no-sim]

Writes results/sched3_policy.json and results/sched3_policy.md.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from certsyn.analysis import simulate_visits  # noqa: E402
from certsyn.policy import affine_kernel, confirm, synthesise_policy  # noqa: E402
from certsyn.synth import Spec  # noqa: E402

SPEC = HERE / "sched3.toml"
OUT = HERE / "results"


def exact_costs(ak, spec, H) -> dict[str, float]:
    k = ak.at(H)
    n = k.n
    A = (k.P.T - sp.identity(n, format="csr")).tolil()
    A[n - 1, :] = np.ones(n)
    e = np.zeros(n)
    e[-1] = 1.0
    pi = np.clip(spla.spsolve(A.tocsc(), e), 0.0, None)
    pi /= pi.sum()
    return {c.name: float(pi @ c.vector(k)) / c.per for c in spec.costs}


def exact_best(ak, spec, grid: int = 6) -> dict:
    """Best policy of the class by exact costs: a grid, then Nelder-Mead on the log of the
    objective with a steep penalty for violated requirements."""
    from scipy.optimize import minimize
    obj = spec.minimise

    def feasible(v):
        return all(v[n] <= m for n, m in spec.require.items())

    best = None
    pts = np.linspace(0, 1, grid)
    for x in itertools.product(pts, repeat=len(ak.holes)):
        v = exact_costs(ak, spec, x)
        if feasible(v) and (best is None or v[obj] < best[1][obj]):
            best = (np.array(x), v)

    def f(x):
        v = exact_costs(ak, spec, np.clip(x, 0, 1))
        pen = sum(max(0.0, np.log(v[n] / m)) for n, m in spec.require.items())
        return np.log(max(v[obj], 1e-300)) + 100 * pen

    res = minimize(f, best[0], method="Nelder-Mead",
                   options=dict(xatol=1e-4, fatol=1e-6, maxiter=800))
    x = np.clip(res.x, 0, 1)
    v = exact_costs(ak, spec, x)
    if not (feasible(v) and v[obj] < best[1][obj]):
        x, v = best
    return {"policy": dict(zip(ak.holes, np.round(x, 4).tolist())), "exact": v}


def one_weight_exact(ak, spec) -> dict:
    """sched2.buffy's class (all four probabilities equal), by exact costs on a fine grid."""
    best = None
    for p in np.linspace(0, 1, 201):
        v = exact_costs(ak, spec, [p] * len(ak.holes))
        if all(v[n] <= m for n, m in spec.require.items()) and \
                (best is None or v[spec.minimise] < best[1][spec.minimise]):
            best = (float(p), v)
    return {"P": best[0], "exact": best[1]}


def unpause(events: list[dict]) -> list[dict]:
    """Take out of the logged times any spell when the run was frozen. A `paused` event
    {"at": s, "seconds_lost": d}, appended once the run has stopped, means that the events
    before it logged after time s are d seconds late."""
    for i, p in enumerate(events):
        if p["event"] == "paused":
            for e in events[:i]:
                if e.get("seconds", 0) > p["at"]:
                    e["seconds"] = round(e["seconds"] - p["seconds_lost"], 1)
    return events


def from_log(path: Path) -> dict:
    """A synthesis run recorded by `--log-dir` (one JSON event per line)."""
    ev = unpause([json.loads(line) for line in path.read_text().splitlines() if line.strip()])
    res = next(e for e in ev if e["event"] == "result")
    conf = next(e for e in ev if e["event"] == "confirm")
    aff = next(e for e in ev if e["event"] == "affine")
    return {"policy": res["policy"], "feasible": res["feasible"],
            "certified": res["certified"], "seconds": res["seconds"], "lps": res["lps"],
            "thetas": res["thetas"], "compiled_chain": conf["certified_on_compiled_chain"],
            "affine_check_error": aff["check_error"],
            "history": [e for e in ev if e["event"] == "iterate"],
            "trials": [e for e in ev if e["event"] == "trial"]}


def run_one(args):
    T, baseline, sim, log_dir = args
    spec = Spec.load(SPEC)
    logged = log_dir / f"sched3_T{T}.jsonl" if log_dir else None
    cached = log_dir / f"sched3_T{T}_row.json" if log_dir else None
    if cached and cached.exists() and logged.exists() and \
            cached.stat().st_mtime >= logged.stat().st_mtime:
        return json.loads(cached.read_text())     # baselines and simulation already done
    prior = []
    if logged and logged.exists():
        prior = unpause([json.loads(x) for x in logged.read_text().splitlines() if x.strip()])
    if any(e["event"] == "result" for e in prior):
        r = from_log(logged)
        ak = affine_kernel(spec.kernel, list(spec.policy["holes"]), {"T": T})
    else:
        # An interrupted run restarts from its last accepted policy (the trial in progress
        # and any decay-rate refits are redone); the log keeps every part, with times
        # counted from the first start. A `stopped` event records when a run was stopped.
        steps = [e for e in prior if e["event"] == "iterate"]
        offset = max((e.get("seconds", 0.0) for e in prior), default=0.0)
        if steps:
            spec.policy["start"] = steps[-1]["policy"]
            spec.policy["start_values"] = steps[-1]["certified"]
        lines = [json.dumps(e) for e in prior if e["event"] in ("iterate", "trial")]
        if steps:
            with open(logged, "a") as f:
                f.write(json.dumps({"event": "resume", "policy": steps[-1]["policy"],
                                    "seconds": offset}) + "\n")

        def log(line, shift=True):
            e = json.loads(line)
            if shift and "seconds" in e:
                e["seconds"] = round(e["seconds"] + offset, 1)
                line = json.dumps(e)
            lines.append(line)
            if logged:
                with open(logged, "a") as f:
                    f.write(line + "\n")

        res = synthesise_policy(spec, fixed={"T": T}, log=log)
        ak = res["affine"]
        res["seconds"] = round(res["seconds"] + offset, 1)
        res["lps"]["trial_policies"] += sum(1 for e in prior if e["event"] == "trial")
        r = {"policy": res["policy"], "feasible": res["feasible"],
             "certified": res["certified"], "seconds": res["seconds"], "lps": res["lps"],
             "thetas": res["thetas"], "compiled_chain": confirm(spec, res),
             "affine_check_error": ak.check_error,
             "history": [json.loads(x) for x in lines if '"iterate"' in x],
             "trials": [json.loads(x) for x in lines if '"trial"' in x]}
        if logged:
            log(json.dumps({"event": "result", **{k: r[k] for k in
                            ("policy", "feasible", "certified", "seconds", "lps", "thetas")}}),
                shift=False)
            log(json.dumps({"event": "confirm",
                            "certified_on_compiled_chain": r["compiled_chain"]}))
    H = [r["policy"][h] for h in ak.holes]
    row = {"T": T, **{k: r[k] for k in ("policy", "feasible", "certified", "compiled_chain",
                                         "seconds", "lps", "thetas", "affine_check_error")},
           "exact": exact_costs(ak, spec, H), "states": ak.n,
           "history": [{k: h[k] for k in ("phase", "policy", "certified", "seconds")}
                       for h in r["history"]],
           "trials": len(r["trials"]),
           "restarts": sum('"event": "resume"' in x
                           for x in logged.read_text().splitlines()) if logged else 0,
           "accepted": sum(1 for t in r["trials"] if t.get("accepted"))}
    if baseline:
        t = time.time()
        row["best_of_class"] = exact_best(ak, spec)
        row["one_weight"] = one_weight_exact(ak, spec)
        row["baseline_seconds"] = round(time.time() - t, 1)
    if sim:
        k = ak.at(H)
        counts = sum(simulate_visits(k.P, k.initial, chains=2000, steps=20_000, seed=s)
                     for s in range(4))
        row["simulated"] = {c.name: float(counts @ c.vector(k) / counts.sum()) / c.per
                            for c in spec.costs}
    if cached:
        cached.write_text(json.dumps(row))
    return row


def fmt(x):
    return "—" if x is None else f"{x:.3g}"


def report(rows, g1) -> str:
    spec = Spec.load(SPEC)
    o = spec.minimise
    lines = [
        "# Policy synthesis: the four-cell scheduler",
        "",
        "Generated by `experiments/certsyn/policy_study.py` from `sched3.toml`. The scheduler "
        "sees each queue as short (below T) or long (T or more); when both are backlogged it "
        "serves flow 0 with probability PSS, PSL, PLS or PLL by cell (first letter: flow 0's "
        "queue, second: flow 1's). Requirements: both flows lose at most 1 packet in "
        "100,000 (certified). Objective: flow 0's tail P(q0 >= 20), certified.",
        "",
        "| T | synthesised (PSS, PSL, PLS, PLL) | certified tail | exact tail | "
        "certified / exact | best of class (exact) | its tail | time (with restarts) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        pol = ", ".join(f"{v:.3f}" for v in r["policy"].values())
        b = r.get("best_of_class")
        bp = ", ".join(f"{v:.3f}" for v in b["policy"].values()) if b else "—"
        lines.append(
            f"| {r['T']} | {pol} | {fmt(r['certified'][o])} | {fmt(r['exact'][o])} | "
            f"{r['certified'][o] / r['exact'][o]:.2f} | {bp} | "
            f"{fmt(b['exact'][o]) if b else '—'} | {r['seconds'] / 60:.0f} min |")
    lines += ["", "Every cost at the synthesised policy (certified on the affine model, "
              "verified again on the chain Buffy compiles for the policy, exact, simulated):",
              ""]
    lines += ["| T | cost | limit | certified | on compiled chain | exact | simulated |",
              "|---|---|---|---|---|---|---|"]
    for r in rows:
        for c in spec.costs:
            n = c.name
            lim = spec.require.get(n)
            lines.append(f"| {r['T']} | {n} | {fmt(lim)} | {fmt(r['certified'][n])} | "
                         f"{fmt(r['compiled_chain'][n])} | {fmt(r['exact'][n])} | "
                         f"{fmt(r.get('simulated', {}).get(n))} |")
    ow = next((r["one_weight"] for r in rows if "one_weight" in r), None)
    lines += ["", "## Against one weight", ""]
    if g1:
        lines.append(f"- One weight (sched2.buffy), certified: P = {g1['P']}, "
                     f"tail {fmt(g1['certified'])} (G1 gate result).")
    if ow:
        lines.append(f"- One weight, exact best: P = {ow['P']:.3f}, tail {fmt(ow['exact'][o])}.")
    best = min((r for r in rows if r["feasible"]), key=lambda r: r["certified"][o], default=None)
    if best:
        lines.append(f"- Four cells, certified (T = {best['T']}): tail "
                     f"{fmt(best['certified'][o])}.")
    lines += ["", "## Search", ""]
    for r in rows:
        lines.append(f"- T = {r['T']}: {r['accepted']} accepted steps out of "
                     f"{r['lps']['trial_policies']} certified trial policies, "
                     f"{r['lps']['refits']} decay-rate refits, "
                     f"{r['lps'].get('repeats_skipped', 0)} repeated proposals skipped, "
                     f"{r['seconds'] / 60:.0f} min including {r.get('restarts', 0)} "
                     f"restarts from the last accepted policy; "
                     f"{r['states']} states in the affine model "
                     f"({r['compiled_chain'].get('states', r['states'])} reachable at the "
                     f"chosen policy); affine form checked to "
                     f"{r['affine_check_error']:.1e}.")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, nargs="*")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--no-sim", action="store_true")
    ap.add_argument("--log-dir", type=Path,
                    help="record each synthesis run here, or reuse a recorded one")
    args = ap.parse_args()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(var, "1")
    spec = Spec.load(SPEC)
    Ts = args.T or spec.holes.get("T", [8])
    jobs = [(T, not args.no_baseline, not args.no_sim, args.log_dir) for T in Ts]
    with ProcessPoolExecutor(max_workers=min(4, len(jobs))) as ex:
        rows = list(ex.map(run_one, jobs))
    g1 = None
    g1_path = OUT / "g1_gate.json"
    if g1_path.exists():
        d = json.loads(g1_path.read_text())
        try:
            best = d["models"]["sched2"]["synthesis"]["best"]
            g1 = {"P": best["holes"]["P"], "certified": best["certified"]["tail0"]}
        except (KeyError, TypeError):
            g1 = None
    OUT.mkdir(exist_ok=True)
    (OUT / "sched3_policy.json").write_text(json.dumps(rows, indent=1))
    (OUT / "sched3_policy.md").write_text(report(rows, g1))
    print(report(rows, g1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
