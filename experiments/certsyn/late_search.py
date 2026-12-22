"""Is a better rule worth a later decision? The crossbar's condition for pipelines of several
speeds and queues of several sizes.

    python experiments/certsyn/late_search.py [--sizes 6 8 12] [--pace 2 3 4 6 9]

A pipeline has `pace` stages per packet time. A program with more stages acts on queue lengths
from earlier steps. For every delay the study finds the best program with exactly that delay, and
a lower bound for all programs that are at least that late. The best program for every pipeline is
written to results/, compiled by Buffy, and proved again on the chain that Buffy builds.
"""

import argparse
import json
import time
from pathlib import Path

from large_search import RESULTS, SPEC, say

from certsyn.certify import verify
from certsyn.grid import Grid
from certsyn.guide import search
from certsyn.model import build
from certsyn.sketch import Hardware, _method, delayed, fill, layout, pipeline_of, set_constants
from certsyn.synth import Spec


def on_chain(spec, code: dict, size: int, late: int, path: Path, note: str) -> dict:
    """Compile the delayed program with Buffy and check the grid's certificate on its chain."""
    sketch = set_constants(spec.program.read_text(), {"B": size})
    text = delayed(sketch, fill(sketch, code), late)
    path.write_text("".join(f"// {s}\n" for s in note.splitlines()) + "\n" +
                    text[text.index("const B"):])
    grid = Grid(text, _method(sketch), "all")
    _, hi, V = grid.solve(grid.choose(), tol=1e-6)
    k = build(path)
    g, _, _ = verify(k.P, k.rewards["all"], grid.at_states(V, k))
    return {"states": k.n, "grid": float(hi / grid.rate), "chain": float(g / grid.rate)}


def finish(spec, size: int, hw: str, rows: dict) -> dict:
    """The best program over all delays, compiled and proved again on Buffy's chain."""
    late = min(rows, key=lambda n: rows[n]["proved"])
    note = (f"Written by certsyn from {spec.program.name} for queues of {size} packets and the "
            f"hardware \"{hw}\"\nof {SPEC.name}. Its decisions come {late} steps after it saw "
            f"the queues.")
    return on_chain(spec, {"SWITCH": rows[late]["code"], "REMEMBER": ""}, size, int(late),
                    RESULTS / f"xbar_late_{size}_{hw}.buffy", note)


def share(spec, done: dict, sizes, largest: int):
    """Every pipeline may use the programs found for the others. The loss of a program depends on
    its code and its delay, and its delay on its number of stages."""
    for size in map(str, sizes):
        found = [(int(n), r) for row in done[size].values() for n, r in row["late"].items()]
        for hw, row in done[size].items():
            pace, better = int(hw.removeprefix("pace")), False
            for n, r in found:
                mine = row["late"].get(str(n))
                if (-(-r["stages"] // pace) - 1 == n and mine
                        and r["proved"] < mine["proved"] * (1 - 1e-6)):
                    row["late"][str(n)] = mine | {k: r[k] for k in ("code", "proved", "stages")}
                    better = True
            if better:
                old, row["best"] = row["best"], int(min(row["late"],
                                                        key=lambda n: row["late"][n]["proved"]))
                if int(size) <= largest:
                    row["finished"] = finish(spec, int(size), hw, row["late"])
                r = row["late"][str(row["best"])]
                say(f"{size} packets, {pace} stages per step: {r['proved']:.5f}, {row['best']} "
                    f"late (was {old}), {r['stages']} stages: {r['code']}  {row.get('finished')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[6, 8, 12])
    ap.add_argument("--pace", type=int, nargs="+", default=[2, 3, 4, 6, 9])
    ap.add_argument("--late", type=int, default=3, help="the largest delay to try")
    ap.add_argument("--seconds", type=float, default=150, help="limit per search")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--chain", type=int, default=12, help="largest size also proved on the chain")
    ap.add_argument("--out", default="late_search.json")
    ap.add_argument("--share", action="store_true", help="only compare the recorded programs")
    a = ap.parse_args()
    spec, out = Spec.load(SPEC), RESULTS / a.out
    done = json.loads(out.read_text()) if out.exists() else {}
    if a.share:
        share(spec, done, a.sizes, a.chain)
        out.write_text(json.dumps(done, indent=1) + "\n")
        return
    for size in a.sizes:
        for pace in a.pace:
            hw, rows, t0 = f"pace{pace}", {}, time.time()
            most = -(-pipeline_of(spec, hw).stages // pace) - 1
            for late in range(min(a.late, most) + 1):
                r = search(spec, hw, {"B": size}, seconds=a.seconds, late=late, threads=a.threads)
                if not r.rows:
                    continue
                z = r.rows[0]
                la, _ = layout(fill(spec.program.read_text(), z["code"]), "xbar",
                               Hardware(stages=99, reads=4, registers=2, depth=4))
                rows[late] = {"code": z["code"]["SWITCH"], "proved": z["proved"],
                              "bound": r.bound, "stages": la.summary()["stages"],
                              "evaluated": len(r.rows), "scored": r.scored,
                              "seconds": round(r.seconds, 1)}
                say(f"{size} packets, {pace} stages per step, {late} late: {z['proved']:.5f} "
                    f"(none below {r.bound:.5f}), {rows[late]['stages']} stages: "
                    f"{z['code']['SWITCH']}  [{r.seconds:.0f} s]")
            late = min(rows, key=lambda n: rows[n]["proved"])
            row = {"late": rows, "best": late}
            if size <= a.chain:
                row["finished"] = finish(spec, size, hw, rows)
            say(f"  best: {late} late, {row.get('finished')}  [{time.time() - t0:.0f} s]")
            done.setdefault(str(size), {})[hw] = row
            out.write_text(json.dumps(done, indent=1) + "\n")
    done = json.loads(out.read_text())
    share(spec, done, a.sizes, a.chain)
    out.write_text(json.dumps(done, indent=1) + "\n")


if __name__ == "__main__":
    main()
