"""Buffer sizing for a three-port shared-buffer switch (models/dt3.buffy, spec dt3.toml).

1. certsyn's sizing search: for each admission policy, the smallest buffer M whose
   requirements (the well-behaved ports' loss rates) are certified, with lower-bound
   certificates proving smaller buffers too small where they can.
2. Exact loss rates (stationary distribution of the lumped chain) along each policy's buffer
   grid, up to the exact smallest M: how much buffer certification costs, and how tight the
   certificates are.
3. At the chosen design: simulated loss rates, and the certificates lifted to the unlumped
   chain (the program's own state space) and checked there.

Writes results/dt3_sizing.{json,md}. The synthesis never sees exact values.

    python experiments/certsyn/dt3_study.py [--reuse] [--no-sim]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from certsyn.analysis import batch_estimate, simulate_batches, stationary  # noqa: E402
from certsyn.certify import verify  # noqa: E402
from certsyn.model import build, lump  # noqa: E402
from certsyn.synth import Spec, add_derived, certify_cost, size  # noqa: E402

SPEC = HERE / "dt3.toml"
OUT = HERE / "results"


def lumped(spec: Spec, consts: dict):
    """The unlumped kernel, the lumped one (with derived coordinates) and the class map."""
    k0 = build(spec.program, consts)
    drop = [v for v in k0.vars if any(v.startswith(p) for p in spec.lump)]
    k, cls = lump(k0, drop)
    add_derived(k, spec.derived)
    return k0, k, cls


def exact_row(args):
    spec, consts = args
    t = time.time()
    _k0, k, _ = lumped(spec, consts)
    pi, _res = stationary(k.P)
    loss = {c.name: float(pi @ c.vector(k)) / c.per for c in spec.costs}
    return {"holes": consts, "states": k.n, "loss": loss, "seconds": round(time.time() - t, 1)}


def exact_walk(args):
    """Exact losses along one variant's grid, up to its first exactly feasible size."""
    spec, variant = args
    fixed = {kk: v for kk, v in variant.items() if kk != "name"}
    rows = []
    for m in sorted(spec.holes[spec.minimise]):
        r = exact_row((spec, dict(fixed, **{spec.minimise: m})))
        r["feasible"] = all(r["loss"][n] <= b for n, b in spec.require.items())
        rows.append(r)
        if r["feasible"]:
            break
    return rows


def confirm(spec: Spec, consts: dict, sim: bool, log) -> dict:
    """Certificates at the chosen design, lifted to the unlumped chain; simulation."""
    k0, k, cls = lumped(spec, consts)
    pi, _ = stationary(k.P)
    out = {"holes": consts, "states_lumped": k.n, "states_program": k0.n, "costs": {}}
    sims = simulate_batches(k.P, k.initial, 8, chains=2000, steps=20_000, burn=2_000) \
        if sim else None
    grid, refine = int(spec.search.get("grid", 8)), int(spec.search.get("refine", 6))
    for c in spec.costs:
        up = certify_cost(k, spec, c, grid=grid, refine=refine)
        lo = certify_cost(k, spec, c, grid=grid, refine=refine, lower=True)
        # Lift the upper certificate to the program's own chain and check it there.
        F = up.F[cls]
        g0, err0, _ = verify(k0.P, k0.rewards[c.reward], F)
        row = {"upper": up.g, "lower": lo.g, "exact": float(pi @ c.vector(k)) / c.per,
               "upper_on_program_chain": g0 / c.per, "fp_error": err0 / c.per,
               "template_rank": up.info.get("template_rank")}
        if sims:
            m, se = batch_estimate(sims, c.vector(k))
            row["simulated"], row["sim_se"] = m / c.per, se / c.per
        out["costs"][c.name] = row
        log(f"  {c.name}: lower {lo.g:.3e}  exact {row['exact']:.3e}  upper {up.g:.3e} "
            f"(program chain {row['upper_on_program_chain']:.3e})"
            + (f"  simulated {row['simulated']:.3e} ± {row['sim_se']:.1e}" if sims else ""))
    return out


def fmt(x, digits=2):
    return "—" if x is None else f"{x:.{digits}e}"


def write_markdown(rep: dict, path: Path) -> None:
    spec = rep["spec"]
    req = ", ".join(f"{n} ≤ {b:g}" for n, b in spec["require"].items())
    out = ["# Buffer sizing for a three-port shared-buffer switch", "",
           f"Program `models/dt3.buffy`, spec `dt3.toml`. Requirements: {req} (losses per "
           "arriving packet at the bursty port 1 and the steady port 2, while port 0 receives "
           "incast bursts at twice its link rate). Buffer sizes tried: "
           f"{', '.join(map(str, spec['sizes']))}. Synthesis took {rep['synth_seconds']:.0f} s.",
           "", "## Smallest buffer per policy", "",
           "| policy | certified smallest M | proved too small | exact smallest M | "
           "port 0 loss at certified M (upper) |",
           "|---|---|---|---|---|"]
    for name, v in rep["variants"].items():
        cert_m = v["smallest"]
        proved = v["proved_violating_up_to"]
        ex = v.get("exact_smallest")
        walk = v["walk"]
        last = walk[-1]
        loss0 = last["certified"].get("loss0") if last["feasible"] else None
        if cert_m is None and last["status"] == "too large":
            cert_m_s = f"> {walk[-2]['holes']['M'] if len(walk) > 1 else '?'} " \
                       f"(M = {last['holes']['M']}: {last['states']} states, over the limit)"
        else:
            cert_m_s = str(cert_m) if cert_m is not None else f"> {max(spec['sizes'])}"
        out.append(f"| {name} | {cert_m_s} | {'M ≤ ' + str(proved) if proved else '—'} | "
                   f"{ex if ex is not None else '> ' + str(v.get('exact_checked_up_to', '?'))} | "
                   f"{fmt(loss0)} |")
    best = rep["best"]
    if best:
        out += ["", f"Chosen design: **{best['variant']}, M = {best['holes']['M']}**.", ""]
    out += ["## Every candidate the search visited", "",
            "| policy | M | states | loss1 upper | loss2 upper | lower bound | exact loss1 | "
            "exact loss2 | status |", "|---|---|---|---|---|---|---|---|---|"]
    exact = {(json.dumps(r["holes"], sort_keys=True)): r for r in rep["exact"]}
    for r in rep["evaluations"]:
        e = exact.get(json.dumps(r["holes"], sort_keys=True))
        lo = ", ".join(f"{n} ≥ {x:.2e}" for n, x in r.get("lower", {}).items()) or "—"
        out.append(
            f"| {r['variant']} | {r['holes']['M']} | {r['states']} | "
            f"{fmt(r['certified'].get('loss1'))} | {fmt(r['certified'].get('loss2'))} | {lo} | "
            f"{fmt(e['loss']['loss1']) if e else '—'} | {fmt(e['loss']['loss2']) if e else '—'} | "
            f"{r['status']} |")
    if rep.get("confirm"):
        c = rep["confirm"]
        out += ["", "## The chosen design", "",
                f"{c['states_lumped']} lumped states ({c['states_program']} in the program's "
                "own chain). Upper certificates lifted to the program's chain and checked there.",
                "", "| cost | lower | exact | upper | upper, program chain | simulated |",
                "|---|---|---|---|---|---|"]
        for n, x in c["costs"].items():
            sim = f"{fmt(x['simulated'])} ± {fmt(x['sim_se'], 1)}" if "simulated" in x else "—"
            out.append(f"| {n} | {fmt(x['lower'])} | {fmt(x['exact'])} | {fmt(x['upper'])} | "
                       f"{fmt(x['upper_on_program_chain'])} | {sim} |")
    path.write_text("\n".join(out) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true", help="reuse the synthesis in the json")
    ap.add_argument("--no-sim", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    spec = Spec.load(SPEC)
    jpath = OUT / "dt3_sizing.json"

    def log(s):
        print(s, flush=True)

    if args.reuse and jpath.exists():
        rep = json.loads(jpath.read_text())
    else:
        t = time.time()
        res = size(spec, log=lambda s: None)
        rep = {"spec": {"require": spec.require, "sizes": spec.holes[spec.minimise]},
               "synth_seconds": time.time() - t, **res}
        jpath.write_text(json.dumps(rep, indent=1))
        log(f"synthesis done in {rep['synth_seconds']:.0f} s; best: "
            f"{rep['best'] and (rep['best']['variant'], rep['best']['holes']['M'])}")

    # Exact losses along every variant's grid, up to its exact smallest size; and at every
    # candidate the search visited.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(var, "1")
    with ProcessPoolExecutor(max_workers=int(spec.search.get("workers", 4))) as ex:
        walks = list(ex.map(exact_walk, [(spec, v) for v in spec.variants]))
    rep["exact"] = [r for w in walks for r in w]
    for v, w in zip(spec.variants, walks):
        entry = rep["variants"][v["name"]]
        feas = [r for r in w if r["feasible"]]
        entry["exact_smallest"] = feas[0]["holes"]["M"] if feas else None
        entry["exact_checked_up_to"] = w[-1]["holes"]["M"]
        log(f"{v['name']}: certified {entry['smallest']}, exact {entry['exact_smallest']}")
    seen = {json.dumps(r["holes"], sort_keys=True) for r in rep["exact"]}
    todo = [r["holes"] for r in rep["evaluations"]
            if json.dumps(r["holes"], sort_keys=True) not in seen and r["status"] != "too large"]
    if todo:
        with ProcessPoolExecutor(max_workers=int(spec.search.get("workers", 4))) as ex:
            rep["exact"] += list(ex.map(exact_row, [(spec, h) for h in todo]))
    jpath.write_text(json.dumps(rep, indent=1))

    if rep["best"]:
        log(f"confirming {rep['best']['variant']} at M = {rep['best']['holes']['M']}")
        rep["confirm"] = confirm(spec, rep["best"]["holes"], not args.no_sim, log)
    jpath.write_text(json.dumps(rep, indent=1))
    write_markdown(rep, OUT / "dt3_sizing.md")
    log(f"wrote {OUT / 'dt3_sizing.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
