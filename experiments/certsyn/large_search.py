"""Search for the crossbar's condition at several queue sizes, guided by the best choices (guide.py).

    python experiments/certsyn/large_search.py [--sizes 6 8 12 16] [--hardware flags levels sums]

For every size and kind of hardware it records the best program of each number of comparisons,
the proved lower bound over every program, and the rule "change when there is nothing to send".
The best program is written to results/, compiled by Buffy, and proved again on the chain that
Buffy builds, with the verifier of certify.py.
"""

import argparse
import json
import time
from pathlib import Path

from certsyn.guide import search
from certsyn.grid import Grid
from certsyn.sketch import _method, fill, set_constants
from certsyn.certify import verify
from certsyn.model import build
from certsyn.synth import Spec

HERE = Path(__file__).resolve().parent
SPEC = HERE / "xbar_large_sketch.toml"
RESULTS = HERE / "results"
RULE = {"SWITCH": "own0q + own1q < 1", "REMEMBER": ""}


def say(s=""):
    print(s, flush=True)


def loss(spec, code: dict, size: int, tol: float = 1e-6) -> tuple[Grid, float]:
    text = set_constants(fill(spec.program.read_text(), code), {"B": size})
    grid = Grid(text, _method(spec.program.read_text()), "all")
    return grid, grid.solve(grid.choose(), tol=tol)[1] / grid.rate


def prove_on_chain(spec, code: dict, size: int, path: Path, note: str) -> dict:
    """Write the finished program, compile it with Buffy, and check the grid's certificate on
    the listed chain."""
    text = set_constants(fill(spec.program.read_text(), code), {"B": size})
    body = text[text.index("const B"):]
    path.write_text("".join(f"// {s}\n" for s in note.splitlines()) + "\n" + body)
    t0 = time.time()
    grid = Grid(text, _method(spec.program.read_text()), "all")
    _, hi, V = grid.solve(grid.choose(), tol=1e-6)
    k = build(path)
    F = grid.at_states(V, k)
    g, _, _ = verify(k.P, k.rewards["all"], F)
    return {"states": k.n, "grid": hi / grid.rate, "chain": g / grid.rate,
            "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[6, 8, 12, 16])
    ap.add_argument("--hardware", nargs="+", default=["flags", "levels", "sums"])
    ap.add_argument("--seconds", type=float, default=600, help="limit per search")
    ap.add_argument("--chain", type=int, default=16, help="largest size also proved on the chain")
    ap.add_argument("--out", default="large_search.json")
    a = ap.parse_args()
    spec, out = Spec.load(SPEC), RESULTS / a.out
    done = json.loads(out.read_text()) if out.exists() else {}
    for size in a.sizes:
        rule = loss(spec, RULE, size)[1]
        for hw in a.hardware:
            say(f"{size} packets, {hw}")
            r = search(spec, hw, {"B": size}, seconds=a.seconds, tol=1e-4, log=say)
            best = r.rows[0]
            row = {"bound": r.bound, "rule": rule, "scored": r.scored, "evaluated": len(r.rows),
                   "seconds": round(r.seconds, 1), "trace": r.trace,
                   "by_size": {n: {"code": z["code"]["SWITCH"], "proved": z["proved"]}
                               for n, z in r.by_size().items()}}
            if size <= a.chain:
                note = (f"Written by certsyn from {spec.program.name} for queues of {size} packets "
                        f"and the hardware \"{hw}\"\nof {SPEC.name}.")
                row["finished"] = prove_on_chain(
                    spec, best["code"], size, RESULTS / f"xbar_large_{size}_{hw}.buffy", note)
            for n, z in row["by_size"].items():
                say(f"  {n}: {z['proved']:.5g} = {z['proved'] / r.bound:.3f}x  {z['code']}")
            say(f"  rule {rule:.5g} = {rule / r.bound:.3f}x, {row.get('finished')}")
            done.setdefault(str(size), {})[hw] = row
            out.write_text(json.dumps(done, indent=1) + "\n")


if __name__ == "__main__":
    main()
