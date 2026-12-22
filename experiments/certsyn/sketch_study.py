"""Fill the gaps of a sketch for each kind of hardware its specification lists.

    python experiments/certsyn/sketch_study.py SPEC.toml [--workers N] [--hardware NAME ...]
    python experiments/certsyn/sketch_study.py SPEC.toml --template NAME

The first form proves the lower bound over all programs, searches once per hardware, and writes
each finished program to results/<spec>_<hardware>.buffy with a summary in results/<spec>.json.
The second form finds template certificates for the program already found for one hardware.
"""

import argparse
import json
import time
from pathlib import Path

from certsyn.bound import any_program
from certsyn.sketch import Cond, finish, pipeline_of, prove_template, search, value
from certsyn.synth import Spec

HERE = Path(__file__).parent
RESULTS = HERE / "results"


def say(s=""):
    print(s, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hardware", nargs="*")
    ap.add_argument("--template")
    a = ap.parse_args()
    spec, name = Spec.load(a.spec), Path(a.spec).stem
    out = RESULTS / f"{name}.json"

    if a.template:
        done = json.loads(out.read_text())
        row = done["hardware"][a.template]
        c = row["cond"]
        cond = Cond(c["code"], c["state"], frozenset(c["reads"]), c["size"],
                    tuple(map(tuple, c["parts"])), tuple(c["ops"]))   # one form per part
        say(f"{name} / {a.template}: template certificates for {c['code']}")
        row["template"] = prove_template(spec, dict(row, cond=cond), spec.template["proof"],
                                         a.workers, log=say)
        say(json.dumps(row["template"]))
        out.write_text(json.dumps(done, indent=1) + "\n")
        return

    t0 = time.time()
    b = any_program(spec)
    b["seconds"] = round(time.time() - t0, 1)
    say(f"{name}: no program that fills the sketch has {spec.minimise} below {b['bound']:.4g} "
        f"({b['states']} states, {b['seconds']} s)")
    done = {"spec": name, "objective": spec.minimise, "bound": b, "hardware": {}}
    known: dict = {}
    bounds = {0: b["bound"]}
    for hw in a.hardware or spec.hardware:
        say(f"{hw}: {spec.hardware[hw]}")
        r = search(spec, hw, a.workers, log=say, bound=b["bound"], known=known)
        best, c = r.best, r.best["cond"]
        errors = sorted({x["error"] for x in r.rows if x.get("error")})
        path = RESULTS / f"{name}_{hw}.buffy"
        note = (f"Written by certsyn from {spec.program.name} for the hardware \"{hw}\" of "
                f"{Path(a.spec).name}.")
        if pipeline_of(spec, hw):
            note += "\nThe method is written stage by stage. The code chosen for the gaps:\n" + \
                "\n".join(f"  {g}: {t}" for g, t in best["code"].items() if t)
        f = finish(spec, best, path, note, hw)
        for n, x in spec.require.items():
            if f["proved"][n] > x:
                raise SystemExit(f"{path.name}: {n} proved {f['proved'][n]} is above {x}")
        g, late = f["proved"][spec.minimise], best.get("delay", 0)
        if late not in bounds:         # over programs that act this late or later
            bounds[late] = any_program(spec, late=late)["bound"]
        done["hardware"][hw] = {
            "code": best["code"], "H": best["H"],
            "cond": {"code": c.code, "state": c.state, "reads": sorted(c.reads), "size": c.size,
                     "parts": c.parts, "ops": c.ops},
            "programs": len(r.rows), "errors": errors, "seconds": round(r.seconds, 1),
            "trace": r.trace, "finished": f, "over_bound": g / b["bound"],
            "delay": late, "bound_at_delay": bounds[late],
            "runners_up": [{"code": x["code"], "H": x["H"], "value": value(spec, x)}
                           for x in r.rows[:5]]}
        say(f"  {len(r.rows)} programs in {r.seconds:.0f} s, errors {errors}")
        say(f"  best: {best['code']} {best['H']}")
        if "pipeline" in f:
            say(f"  layout: {f['pipeline']}")
        say(f"  proved on the finished program: { {n: f'{x:.4g}' for n, x in f['proved'].items()} }"
            f", {g / b['bound']:.3f}x the lower bound"
            + (f", {g / bounds[late]:.3f}x that for a delay of {late} ({bounds[late]:.4g})"
               if late else ""))
        out.write_text(json.dumps(done, indent=1) + "\n")


if __name__ == "__main__":
    main()
