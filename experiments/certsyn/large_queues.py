"""Proofs for large queues, for programs that only ask which queues are empty (factored.py).

    python experiments/certsyn/large_queues.py             # grow the queues and prove each size
    python experiments/certsyn/large_queues.py --check     # check the saved proofs again (seconds)
    python experiments/certsyn/large_queues.py --pairs --sizes 12 16 24       # a smaller template

For each queue size it records the loss proved with a pair template, whose number of terms stays
the same, and what is known about the true loss: exact bounds from the full grid of lengths where
that is small enough, and a simulation written by hand, without Buffy or certsyn.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from certsyn.factored import Factored, Template, Trend, curves, prove, stretch
from certsyn.grid import Grid
from certsyn.sketch import set_constants

HERE = Path(__file__).resolve().parent
MODEL = HERE / "models" / "xbar_heavy.buffy"
OUT = HERE / "results" / "large_queues.json"
TRAFFIC = ((2, 0.3), (1, 0.5), (1, 0.28), (2, 0.1))        # v00, v11, v01, v10


def crossbar(cap: int) -> tuple[Factored, Grid]:
    text = set_constants(MODEL.read_text(), {"B": cap})
    return Factored(text, "xbar", "all"), Grid(text, "xbar", "all")


def library(decay: float):
    """The functions of one length. `decay` is how fast the loss falls per packet of queue."""
    return curves(up=[0.15 * decay, 0.5 * decay, decay, 2 * decay, 0.8], down=[0.15, 0.6])


def template(cap: int, decay: float, pairs: bool = False) -> Template:
    """All products over one or two queues, and unless `pairs`, products over three or four
    queues of the exponentials with the rates decay / 2 and decay."""
    return Template(crossbar(cap)[0], library(decay), core=() if pairs else (2, 3))


def simulate(job) -> float:
    """The crossbar by hand, 20,000 copies at once: the fraction of packets lost."""
    cap, seed, seconds = job
    rng, n, began = np.random.default_rng(seed), 20_000, time.time()
    q, cfg, wait = np.zeros((4, n), np.int32), np.zeros(n, bool), np.zeros(n, bool)
    lost, steps, warm = 0, 0, 60 * cap
    while time.time() - began < seconds or steps <= warm:
        for i, (size, p) in enumerate(TRAFFIC):
            x = q[i] + size * (rng.random(n, dtype=np.float32) < p)
            q[i] = np.minimum(x, cap)
            if steps >= warm:
                lost += int((x - q[i]).sum())
        idle = np.where(cfg, (q[2] == 0) & (q[3] == 0), (q[0] == 0) & (q[1] == 0))
        change, send = ~wait & idle, ~wait & ~idle
        for i in range(4):
            q[i] -= send & (cfg == (i >= 2)) & (q[i] > 0)
        cfg, wait = cfg ^ change, change
        steps += 1
    return lost / ((steps - warm) * n * sum(s * p for s, p in TRAFFIC))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--sizes", type=int, nargs="+", default=[8, 12, 16, 24, 32, 48])
    ap.add_argument("--exact", type=int, default=32, help="largest size solved on the grid")
    ap.add_argument("--seconds", type=float, default=240, help="limit per template proof")
    ap.add_argument("--simulate", type=float, default=12, help="seconds per simulation run")
    ap.add_argument("--pairs", action="store_true", help="no products over 3 or 4 queues")
    a = ap.parse_args()
    out_file = OUT.with_name("large_queues_pairs.json") if a.pairs else OUT
    if a.check:
        saved, done = np.load(out_file.with_suffix(".npz")), json.loads(out_file.read_text())
        for row in done["sizes"]:
            t, T = time.time(), template(row["size"], done["decay"], a.pairs)
            top, _ = T.check(saved[str(row["size"])])
            print(f"{row['size']:3d} packets: loss <= {top / T.chain.rate():.4g} "
                  f"(recorded {row['proved']:.4g}), checked in {time.time() - t:.1f} s")
        return
    trend, rng = Trend.of(crossbar, 12, 16), np.random.default_rng(0)
    out = {"model": MODEL.name, "decay": trend.decay, "sizes": []}
    proofs, last = {}, None
    for cap in a.sizes:
        T = template(cap, trend.decay, a.pairs)
        chain = T.chain
        first = stretch(last[1], last[0], cap, rng) if last else None
        pf = prove(T, trend.size_of(cap), trend.guess(cap), first,
                   seconds=a.seconds, log=lambda s: print("  " + s, flush=True))
        last, proofs[str(cap)] = (cap, pf.states), pf.a
        t = time.time()
        T.check(pf.a)
        row = {"size": cap, "proved": pf.cost / chain.rate(), "lp": pf.lp / chain.rate(),
               "terms": pf.template.K, "rounds": pf.rounds, "seconds": round(pf.seconds, 1),
               "check_seconds": round(time.time() - t, 2),
               "states": int(sum(chain.count(m) for m in chain.choices))}
        if cap <= a.exact:
            t = time.time()
            grid = crossbar(cap)[1]
            lo, hi, _ = grid.solve(grid.choose(), tol=1e-3)
            row |= {"exact": [lo / chain.rate(), hi / chain.rate()],
                    "exact_seconds": round(time.time() - t, 1)}
        if a.simulate:
            with ProcessPoolExecutor(3) as ex:
                runs = list(ex.map(simulate, [(cap, s, a.simulate) for s in range(6)]))
            row |= {"simulated": float(np.mean(runs)),
                    "standard_error": float(np.std(runs, ddof=1) / len(runs) ** 0.5)}
        out["sizes"].append(row)
        print(json.dumps(row), flush=True)
        out_file.write_text(json.dumps(out, indent=1) + "\n")
        np.savez_compressed(out_file.with_suffix(".npz"), **proofs)


if __name__ == "__main__":
    main()
