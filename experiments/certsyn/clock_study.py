"""Switches that share a clock and take turns at a link.

    BUFFYC=/path/to/buffyc-mc python experiments/certsyn/clock_study.py

The sketch is edge_pace.buffy. The register counts the steps of a clock with `SLOTS` slots, and flow 0
may leave in some of the slots, or when its queue is long. Every switch starts its clock at another
slot. The study picks the slots and the queue length for the smallest buffer that is proved to be
enough at the link, within the same loss limits as network_study.py. The result goes to
results/clock.json and results/edge_clock.buffy.
"""

import argparse
import itertools
import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from large_search import RESULTS, say
from network_study import CHANCE, RATES, average, rank

from certsyn.compose import Link, Module
from certsyn.model import build

ROOT = Path(__file__).resolve().parent
MODEL, OUT, SLOTS = ROOT / "models" / "edge_pace.buffy", RESULTS / "clock.json", 8


def text(slots: tuple, long: int) -> str:
    """Flow 0 may leave in the given slots, or if it has at least `long` packets."""
    wait = " && ".join(f"reg != {s}" for s in range(SLOTS) if s not in slots)
    s = MODEL.read_text()
    s = s[s.index("const B"):].replace("(??SEND)", f"(({wait}) || backlog-p(ib0) >= {long})")
    return s.replace("??REMEMBER", "reg = reg < R ? reg + 1 : 0;").replace(
        "const R = 1;", f"const R = {SLOTS - 1};")


def link(m: Module, switches: int, rate: int) -> Link:
    """The switches' clocks are spread evenly over the slots."""
    return Link([(m, switches // SLOTS, z) for z in range(SLOTS)], rate, most=60, longer=3e-8)


def evaluate(job) -> dict:
    slots, long, sizes = job
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "edge.buffy"
        p.write_text(text(slots, long))
        k = build(p)
    out = {"slots": slots, "long": long, "states": k.n, "buffer": None, "chance": None,
           "loss": [average(k.P, k.rewards[r]) / a for r, a in RATES.items()],
           "wait": average(k.P, k.var("edge_ib0").astype(float)) / RATES["drops0"], "sizes": {}}
    if max(out["loss"]) > 1e-5:
        return out
    m = Module(k.P, k.var("edge_sent"), k.var("edge_reg"))
    for switches, rate in sizes:
        x = link(m, switches, rate)
        out["sizes"][switches] = {"rate": rate, "buffer": x.buffer(CHANCE),
                                  "needed": x.needed(CHANCE), "high": x.high[:21].tolist()}
    first = out["sizes"][sizes[0][0]]
    return out | {"buffer": first["buffer"], "chance": first["high"][min(first["buffer"], 20)]}


def simulate(job) -> np.ndarray:
    """All switches and the link, by hand: how often the link holds how many packets."""
    slots, long, switches, rate, seed, seconds = job
    rng, runs = np.random.default_rng(seed), 1500
    q, on = np.zeros((runs, switches), np.int16), np.zeros((runs, switches), bool)
    queue, seen, turn = np.zeros(runs, np.int64), np.zeros(100, np.int64), np.isin(range(SLOTS), slots)
    began, step = time.time(), 0
    while time.time() - began < seconds:
        r = rng.random((2, *q.shape), dtype=np.float32)
        on = r[0] < np.where(on, 0.8, 0.2)
        q = np.minimum(q + np.where(on, (r[1] < 0.6).astype(np.int16) + (r[1] < 0.3), r[1] < 0.1), 40)
        send = (q > 0) & (turn[(step + np.arange(switches)) % SLOTS] | (q >= long))
        q = q - send
        queue = np.maximum(queue + send.sum(axis=1) - rate, 0)
        step += 1
        if step > 1500:
            seen += np.bincount(np.minimum(queue, 99), minlength=100)
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--simulate", type=float, default=20, help="seconds per simulation")
    a = ap.parse_args()
    began, share = time.time(), 5                       # the link sends 5 packets per 8 switches
    # Five of eight slots, up to a rotation of the clock.
    kinds = sorted({min(tuple(sorted((s + z) % SLOTS for s in c)) for z in range(SLOTS))
                    for c in itertools.combinations(range(SLOTS), share)})
    seen = {}
    with ProcessPoolExecutor(a.jobs) as pool:
        def run(jobs):
            todo = [j for j in jobs if j not in seen]
            seen.update(zip(todo, pool.map(evaluate, [(*j, [(8, 5)]) for j in todo])))
            best = min(seen.values(), key=rank)
            say(f"  {len(seen)} programs, best: slots {best['slots']}, or {best['long']} packets: "
                f"buffer {best['buffer']}, losses {best['loss'][0]:.1e} {best['loss'][1]:.1e}, "
                f"wait {best['wait']:.1f}  [{time.time() - began:.0f} s]")
            return best
        best = run([(c, 38) for c in kinds])
        best = run([(best["slots"], n) for n in (34, 36, 37, 39, 40, 41)])
        best = run([(c, best["long"]) for c in kinds])
        done = evaluate((best["slots"], best["long"], [(8, 5), (16, 10), (32, 20)]))
        rows = {"tried": len(seen), "seconds": time.time() - began, "best": done,
                "all": list(seen.values())}
        for n, z in done["sizes"].items():
            h = sum(pool.map(simulate, [(done["slots"], done["long"], n, z["rate"], s, a.simulate)
                                        for s in range(a.jobs)]))
            tail = h[::-1].cumsum()[::-1] / h.sum()
            z["simulated"], z["samples"] = tail[:21].tolist(), int(h.sum())
            say(f"  {n} switches: buffer {z['buffer']} proved, at least {z['needed']}; simulated " +
                ", ".join(f"b {b}: {tail[b]:.1e} (at most {z['high'][b]:.1e})" for b in (1, 2, 3, 4)))
    (RESULTS / "edge_clock.buffy").write_text(
        "// Written by certsyn from edge_pace.buffy for switches that share a clock and a link.\n"
        "// Every switch starts with another value of the register.\n\n" +
        text(done["slots"], done["long"]))
    OUT.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
