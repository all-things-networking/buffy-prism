"""How little can any program lose on hardware that shows one bit per queue?

    python experiments/certsyn/window_study.py [--sizes 4 6 8 12] [--steps 6 6 5 4]

The bit says whether the queue holds at least t packets. The bound (window.py) holds for every
program for the crossbar of xbar_memory_sketch.buffy, with registers of any size. The programs of
memory_study.py are compared with it. With --light the crossbar has the traffic of
xbar_sketch.buffy, and the study adds hardware that shows nothing. Writes results/window.json.
"""

import argparse
import json
import time

from large_search import RESULTS, say
from memory_study import text

from certsyn.grid import Grid
from certsyn.window import Window

OUT = RESULTS / "window.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[4, 6, 8, 12])
    ap.add_argument("--steps", type=int, nargs="+", default=[6, 6, 5, 4], help="for t = 1")
    ap.add_argument("--others", type=int, default=3, help="steps for the other thresholds")
    ap.add_argument("--light", action="store_true")
    ap.add_argument("--seconds", type=float, default=400)
    a = ap.parse_args()
    for size, longest in zip(a.sizes, a.steps):
        g = Grid(text(size, 2, "coin == 1", "reg = 0;", light=a.light), "xbar", "all", "ANY")
        name, row = str(size) + (", light" if a.light else ""), {}
        row["sees every length"] = float(g.solve()[0] / g.rate)
        say(f"{size} packets: sees every length {row['sees every length']:.5f}")
        # A bit that says "at least size + 1 packets" shows nothing.
        for t in (1, size + 1) if a.light else range(1, max(size // 2, 1) + 1):
            last = 10 if t > size else longest if t == 1 else a.others
            for d in range(1, last + 1):
                t0 = time.time()
                w = Window(g, d, lambda length: int(length >= t))
                low, room = w.solve(seconds=a.seconds)
                row.setdefault("nothing" if t > size else f"at least {t}", {})[str(d)] = float(low)
                say(f"  bit: at least {t}, {d} steps: every program loses at least {low:.5f} "
                    f"(+ {room:.5f})  [{w.size} values, {time.time() - t0:.0f} s]")
        done = json.loads(OUT.read_text()) if OUT.exists() else {}      # other runs write too
        OUT.write_text(json.dumps(done | {name: row}, indent=1) + "\n")


if __name__ == "__main__":
    main()
