"""Check finished programs with the checker that Lean has verified (lean/Certificate.lean).

    python experiments/certsyn/exact_study.py [--sizes 6 8]

Every line has a finished Buffy program, or all programs of a sketch. Storm lists the chain with
exact fractions, certsyn writes the certificate in whole numbers, and the checker prints the
bound. Writes results/exact.json. Needs Lean 4 (elan installs the version in lean/lean-toolchain).
"""

import argparse
import json
import tempfile
import time
from fractions import Fraction
from pathlib import Path

from large_search import HERE, RESULTS, say

from certsyn.exact import certificate, check, checker, every_program, program
from certsyn.sketch import fill, set_constants
from certsyn.synth import Spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="*", default=[6, 8])
    a = ap.parse_args()
    rows = {}
    with tempfile.TemporaryDirectory(prefix="certsyn-") as tmp:
        tool = checker(Path(tmp))

        def run(group, name, chain, per, upper, **precision):
            t0 = time.time()
            c = chain()
            t1 = time.time()
            text, bound = certificate(c, per, upper, **precision)
            t2 = time.time()
            said = check(tool, text)
            if "REJECTED" in said or str(len(c.rows)) not in said:
                raise RuntimeError(f"{name}: {said}")
            rows.setdefault(group, {})[name] = r = {
                "states": len(c.rows), "transitions": c.stages, "bound": float(bound),
                "says": said.splitlines()[-1], "upper": upper, "megabytes": len(text) / 1e6,
                "listing": t1 - t0, "writing": t2 - t1, "checking": time.time() - t2}
            say(f"  {group}, {name}: {r['says']}  [{len(c.rows)} states, listed in "
                f"{t1 - t0:.1f} s, written in {t2 - t1:.1f} s, checked in {r['checking']:.2f} s]")

        def sketch(name, group, constants):
            spec = Spec.load(HERE / f"{name}.toml")
            text = set_constants(fill(spec.program.read_text(), spec.bound["fill"]), constants)
            per = Fraction(str(spec.costs[0].per))
            run(group, "every program", lambda: every_program(text, spec.bound["hole"]), per, False)
            return per

        def finished(group, name, file, per, reward="all", **precision):
            run(group, name, lambda: program((RESULTS / file).read_text(), reward), per, True,
                **precision)

        group = "4 packets, light"
        per = sketch("xbar_sketch", group, {})
        for name, file in (("lengths", "xbar_sketch_lengths"), ("flags", "xbar_sketch_flags"),
                           ("blind", "xbar_sketch_blind"), ("one bit", "xbar_memory_light_4_code"),
                           ("three bits", "xbar_memory_light_4_8")):
            finished(group, name, file + ".buffy", per)
        for size in a.sizes:
            group = f"{size} packets"
            per = sketch("xbar_large_sketch", group, {"B": size})
            for name in ("flags", "levels", "sums"):
                finished(group, name, f"xbar_large_{size}_{name}.buffy", per)
            for name, file in (("one bit", "code"), ("three bits", "8")):
                finished(group, name, f"xbar_memory_{size}_{file}.buffy", per)
        for group, file in (("edge switch", "edge_8x5.buffy"),
                            ("edge switch with a register", "edge_pace.buffy")):
            for flow, rate in (("drops0", "0.5"), ("drops1", "0.35")):
                finished(group, flow, file, Fraction(rate), flow, bits=56, tol=1e-15)
    (RESULTS / "exact.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
