"""certsyn command line.

  python -m certsyn synth  <spec.toml> [--out result.json]
      Search the spec's holes; print every candidate and the best certified one.

  python -m certsyn certify <spec.toml> [-D NAME=value ...]
      Certify the spec's costs for one assignment of the holes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .synth import Spec, evaluate, synthesise


def _consts(defs: list[str]) -> dict:
    out = {}
    for d in defs or []:
        k, v = d.split("=", 1)
        out[k] = v
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="certsyn")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth", help="search holes with certificates")
    s.add_argument("spec")
    s.add_argument("--out")
    c = sub.add_parser("certify", help="certify one hole assignment")
    c.add_argument("spec")
    c.add_argument("-D", action="append", default=[], metavar="NAME=value")
    args = ap.parse_args(argv)

    spec = Spec.load(args.spec)
    if args.cmd == "synth":
        res = synthesise(spec)
        print("best:", json.dumps(res["best"]))
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=1))
        return 0 if res["best"] and res["best"]["feasible"] else 1
    row = evaluate(spec, _consts(args.D))
    return 0 if row["feasible"] else 1


if __name__ == "__main__":
    sys.exit(main())
