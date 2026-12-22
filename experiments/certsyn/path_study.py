"""Links in a row: the queue of the last link of a path, proved from one contract per scheduler and
compared with a simulator that shares no code with certsyn. Needs BUFFYC and a C compiler.

python path_study.py --simulate 60     seconds per run, one run for each of --seeds
python path_study.py                   the proofs, and results/paths.json
python path_study.py --only two ...    some of the networks"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src")]

from certsyn.compose import Link, Module, Upstream  # noqa: E402
from certsyn.model import build  # noqa: E402

OUT = HERE / "results" / "paths.json"
SIMS = HERE / "results" / "paths_simulated.json"
PROGRAMS = {"without a register": ("edge_8x5.buffy", "scan"),
            "with a register": ("edge_pace.buffy", "1,18,31,40")}
# For every link: switches of its own, packets per step, the link it feeds
NETWORKS = {"two in a row": [(8, 5, 1), (8, 10, -1)],
            "two in a row, 32 switches": [(16, 10, 1), (16, 20, -1)],
            "two first links": [(8, 5, 2), (8, 5, 2), (8, 15, -1)],
            "three in a row": [(8, 5, 1), (8, 10, 2), (8, 15, -1)]}


def module(program: str) -> Module:
    k = build(HERE / "results" / PROGRAMS[program][0])
    return Module(k.P, k.var("edge_sent"))


def last_link(m: Module, network, most: int = 80, horizon: int | None = None) -> Link:
    """The last link, fed by its own switches and the contracts of the links before it."""
    into = {i: {} for i in range(len(network))}
    for i, (switches, rate, to) in enumerate(network):
        feeds = [(m, switches)] + [(Upstream(list(f), r), n) for (f, r), n in into[i].items()]
        if to < 0:
            return Link(feeds, rate, most, horizon)
        key = tuple(feeds), rate                                   # equal links share one contract
        into[to][key] = into[to].get(key, 0) + 1
    raise ValueError("no last link")


def simulate(job) -> list:
    program, network, seconds, seed, exe = job
    args = [str(x) for link in NETWORKS[network] for x in link]
    text = subprocess.run([exe, PROGRAMS[program][1], str(seconds), str(seed), *args], check=True,
                          capture_output=True, text=True).stdout
    return [[int(x) for x in np.trim_zeros(np.array(line.split(), dtype=np.int64), "b")]
            for line in text.strip().split("\n")]


def tail(counts) -> np.ndarray:
    c = np.zeros(601)
    c[:len(counts)] = counts
    return c[::-1].cumsum()[::-1] / c.sum()


def prove(job) -> dict:
    program, network = job
    began = time.time()
    link = last_link(module(program), NETWORKS[network])
    return {"program": program, "network": network, "seconds": time.time() - began,
            "horizon": link.horizon, "high": [float(x) for x in link.high]}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--simulate", type=float)
    a.add_argument("--seeds", type=int, nargs="*", default=[1, 2])
    a.add_argument("--jobs", type=int, default=2)
    a.add_argument("--only", nargs="*", default=list(NETWORKS))
    a = a.parse_args()
    jobs = [(p, n) for n in a.only for p in PROGRAMS]
    if a.simulate:
        sims = json.loads(SIMS.read_text()) if SIMS.exists() else {}
        with tempfile.TemporaryDirectory() as d, ProcessPoolExecutor(a.jobs) as pool:
            exe = f"{d}/path_sim"
            subprocess.run(["cc", "-O3", "-o", exe, str(HERE / "path_sim.c")], check=True)
            runs = [(p, n, a.simulate, seed, exe) for p, n in jobs for seed in a.seeds]
            for (p, n, _, seed, _), r in zip(runs, pool.map(simulate, runs)):
                sims.setdefault(n, {}).setdefault(p, {})[str(seed)] = r
        SIMS.write_text(json.dumps(sims, separators=(",", ":")) + "\n")
        return
    sims, out = json.loads(SIMS.read_text()), json.loads(OUT.read_text()) if OUT.exists() else {}
    with ProcessPoolExecutor(a.jobs, max_tasks_per_child=1) as pool:
        for r in pool.map(prove, jobs):
            runs = sims[r["network"]][r["program"]].values()
            links = len(NETWORKS[r["network"]])
            each, steps = np.array([tail(x[links - 1]) for x in runs]), sum(sum(x[0]) for x in runs)
            true, high = each.mean(axis=0)[:len(r["high"])], np.array(r["high"])
            seen = [b for b in range(1, len(high)) if true[b] * steps > 100]
            r.update(steps=steps, simulated=[float(true[b]) for b in range(seen[-1] + 1)],
                     buffer=int((high <= 1e-6).argmax()), needed=int((true <= 1e-6).argmax()))
            out.setdefault(r["network"], {})[r["program"]] = r
            print(f"{r['network']}, {r['program']}: {r['seconds']:.0f} s, horizon {r['horizon']}, "
                  f"{steps:.1e} steps simulated; 1e-6 proved for {r['buffer']}, simulated {r['needed']}")
            print("   " + "  ".join(f"{b}: {true[b]:.1e} {high[b] / true[b]:.2f}x" for b in seen), flush=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
