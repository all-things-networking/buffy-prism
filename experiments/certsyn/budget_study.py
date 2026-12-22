"""Split a loss budget between the switches and the link they share.

    BUFFYC=/path/to/buffyc-mc python experiments/certsyn/budget_study.py [--jobs 4]

Flow 0 may lose at most 1 in 100,000 packets in the whole network, wherever it loses them, and flow 1
as many at its switch. The search moves the thresholds of the scheduler with a register
(pacing_study.py) to find the smallest link buffer for which this is proved. A program that sends
more evenly loses more packets at the switch and fewer at the link. The results go to
results/budget.json and results/edge_budget_*.buffy.
"""

import argparse
import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from large_search import RESULTS, say
from network_study import LOSS, RATES, average
from pacing_study import MODEL, OUT, SIZE, steps, text

from certsyn.compose import Link, Module, least_lost
from certsyn.model import build


def evaluate(job) -> dict:
    """The losses at the switch, and the smallest link buffer that keeps the total within the limit."""
    t, switches, rate = job
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "edge.buffy"
        p.write_text(text(steps(t), "sends in a row", len(t) - 1))
        k = build(p)
    first = [average(k.P, k.rewards[r]) / a for r, a in RATES.items()]
    out = {"thresholds": t, "switch": first, "buffer": None, "total": None,
           "wait": average(k.P, k.var("edge_ib0").astype(float)) / RATES["drops0"]}
    if max(first) > LOSS:
        return out
    link = Link([(Module(k.P, k.var("edge_sent")), switches)], rate, most=80, longer=3e-8)
    sent = switches * RATES["drops0"]                                   # packets of flow 0 per step
    total = [first[0] + link.lost(room) / sent for room in range(80 - switches)]
    room = next((r for r, x in enumerate(total) if x <= LOSS), None)
    # The total with one packet less says how far the next smaller buffer is.
    return out | {"buffer": room, "total": total[room or 0], "less": total[max((room or 0) - 1, 0)]}


def needed(n: int, rate: int) -> tuple[int, float]:
    """The smallest link buffer for which any independent programs without a period could keep the
    limit, and the least share of packets that they lose with it. Each switch may lose up to n times
    the limit if the others lose nothing."""
    sends = [RATES["drops0"] * (1 - n * LOSS)] * n
    share = [least_lost(sends, rate, room) / (n * RATES["drops0"]) for room in range(n + 1)]
    room = next(r for r, x in enumerate(share) if x <= LOSS)
    return room, share[room]


def rank(r: dict) -> tuple:
    return (r["buffer"] is None, r["buffer"] or 0, r.get("less") or max(r["switch"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=400, help="limit per network")
    a = ap.parse_args()
    out, start = {}, tuple(json.loads(OUT.read_text())["steps"]["thresholds"])
    with ProcessPoolExecutor(a.jobs) as pool:
        for n, rate in ((8, 5), (16, 10), (32, 20)):
            began, seen = time.time(), {}
            front = [start, *(tuple(r["thresholds"]) for r in out.values())]
            while todo := [t for t in dict.fromkeys(front) if t not in seen]:
                seen.update(zip(todo, pool.map(evaluate, [(t, n, rate) for t in todo])))
                best = sorted(seen, key=lambda t: rank(seen[t]))[:3]
                r = seen[best[0]]
                say(f"  {n} switches, {len(seen)} programs, best: at least {best[0]} packets: room "
                    f"for {r['buffer']}, total {r['total']:.2e}, one less {r['less']:.2e}, switch "
                    f"{r['switch'][0]:.2e} {r['switch'][1]:.1e}, wait {r['wait']:.1f}  "
                    f"[{time.time() - began:.0f} s]")
                if time.time() - began > a.seconds:
                    break
                front = [tuple(sorted(max(1, min(SIZE + 1, x + d * (i == j)))
                                      for j, x in enumerate(t)))
                         for t in best for i in range(len(t)) for d in (-3, -1, 1, 3)]
            out[n] = r | {"rate": rate, "tried": len(seen), "seconds": time.time() - began,
                          "fixed split": seen[start]["buffer"], "needed": needed(n, rate)}
            say(f"  {n} switches: every program needs room for at least {out[n]['needed'][0]}, and "
                f"then loses at least {out[n]['needed'][1]:.2e}")
            body = text(steps(best[0]), "sends in a row", len(best[0]) - 1)
            (RESULTS / f"edge_budget_{n}x{rate}.buffy").write_text(
                f"// Written by certsyn from {MODEL.name} for {n} switches that share a link of "
                f"{rate} packets per step.\n\n" + body[body.index("const B"):])
    (RESULTS / "budget.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
