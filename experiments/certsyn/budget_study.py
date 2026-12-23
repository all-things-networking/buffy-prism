"""Split a loss budget between the switches and the link they share.

    BUFFYC=/path/to/buffyc-mc python experiments/certsyn/budget_study.py [--jobs 4]

Flow 0 may lose at most 1 in 100,000 packets in the whole network, wherever it loses them, and flow 1
as many at its switch. The search moves the thresholds of the scheduler with a register
(pacing_study.py) to find the smallest link buffer for which this is proved. A program that sends
more evenly loses more packets at the switch and fewer at the link. The search uses the quick bound of
`Link.lost`. The finished programs are then evaluated with the sharper one, with less and with more
traffic than the model has (`--load` does only this). The results go to results/budget.json and
results/edge_budget_*.buffy.
"""

import argparse
import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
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


LOADS = (0.9, 0.95, 1.0, 1.02, 1.05, 1.1)
ARRIVALS = (("{0: 0.4, 1: 0.3, 2: 0.3}",
             lambda f: f"{{0: {1 - .6 * f:.6f}, 1: {.3 * f:.6f}, 2: {.3 * f:.6f}}}"),
            ("bernoulli(0.1)", lambda f: f"bernoulli({.1 * f:.6f})"),
            ("bernoulli(0.35)", lambda f: f"bernoulli({.35 * f:.6f})"))


def at_load(n, r: dict, f: float) -> tuple[list, Link, float]:
    """The losses at the switch, the link, and the packets of flow 0 per step, if both flows send f
    times the modelled traffic."""
    s = (RESULTS / r.get("file", f"edge_budget_{n}x{r['rate']}.buffy")).read_text()
    for old, new in ARRIVALS:
        if s.count(old) != 1:
            raise ValueError(f"expected one {old}")
        s = s.replace(old, new(f))
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "edge.buffy"
        p.write_text(s)
        k = build(p)
    first = [average(k.P, k.rewards[q]) / (a * f) for q, a in RATES.items()]
    link = Link([(Module(k.P, k.var("edge_sent")), int(n))], r["rate"], most=80, longer=1e-7)
    return first, link, int(n) * RATES["drops0"] * f


def under_load(job) -> list:
    """The losses of flow 0 (in all, at most) and flow 1 if both send f times the modelled traffic."""
    n, r, f = job
    first, link, sent = at_load(n, r, f)
    return [f, first[0] + link.lost(r["buffer"], 2) / sent, first[1]]


def any_scheduler(f: float, weight: float, serve0=None, tol: float = 2e-9,
                  behind: int = SIZE, places: int = SIZE) -> tuple[float, float]:
    """Bounds on the least long-run weight * (loss of flow 0) + (1 - weight) * (loss of flow 1) at
    one switch with f times the traffic, over all schedulers that serve at most one packet per step.

    This value iteration is written by hand and does not use the Buffy file. `serve0` fixes the
    scheduler instead, by a table over the two queue lengths. The packets of flow 0 that find `behind` or more
    packets before them count as lost. The p-th packet of a queue waits at least p - 1 steps, so with
    `behind` = W + 1 these are all lost or wait more than W steps at the switch, if the queue is first in, first
    out and the scheduler drops nothing. `places` is the size of the queue of flow 0."""
    one, one1 = (np.maximum(np.arange(n + 1) - 1, 0) for n in (places, SIZE))

    def arrive(law, size, room):
        """What a queue holds after the arrivals, and the packets it is expected to lose."""
        i = np.arange(size + 1)
        M, lost = np.zeros((size + 1, size + 1)), np.zeros(size + 1)
        for k, p in law.items():
            np.add.at(M, (i, np.minimum(i + k, size)), p)
            lost += p * np.minimum(k, np.maximum(i + k - room, 0))
        return M, lost
    calm, burst = (arrive(law, places, min(behind, places)) for law in ({0: 1 - .1 * f, 1: .1 * f}, {0: 1 - .6 * f, 1: .3 * f, 2: .3 * f}))
    M1, lost1 = arrive({0: 1 - .35 * f, 1: .35 * f}, SIZE, SIZE)
    cost = [weight * lost[:, None] / (RATES["drops0"] * f)
            + (1 - weight) * lost1[None, :] / (RATES["drops1"] * f) for _, lost in (calm, burst)]
    V = np.zeros((2, places + 1, SIZE + 1))
    for _ in range(20000):
        zero, first = V[:, one, :], V[:, :, one1]
        W = np.minimum(np.minimum(zero, first), V) if serve0 is None else np.where(serve0, zero, first)
        E = [cost[on] + M @ W[on] @ M1.T for on, (M, _) in enumerate((calm, burst))]
        T = np.stack([.8 * E[0] + .2 * E[1], .2 * E[0] + .8 * E[1]])      # the phase moves first
        low, high = float((T - V).min()), float((T - V).max())
        V = T - T[0, 0, 0]
        if high - low < tol:
            break
    return low, high


def loads(jobs: int):
    out = json.loads((RESULTS / "budget.json").read_text())
    everyone = [[f, max(any_scheduler(f, w)[0] for w in (.4, .5, .6, .7))] for f in LOADS]
    for f, x in everyone:
        say(f"  {f} times the traffic: every scheduler loses at least {x:.2e} of one flow")
    with ProcessPoolExecutor(jobs) as pool:
        for n, r in out.items():
            r["any scheduler"] = everyone
            r["loads"] = list(pool.map(under_load, [(n, r, f) for f in LOADS]))
            r["total"] = next(zero for f, zero, _ in r["loads"] if f == 1)
            for f, zero, one in r["loads"]:
                say(f"  {n} switches, {f} times the traffic: flow 0 at most {zero:.2e}, flow 1 {one:.2e}")
    (RESULTS / "budget.json").write_text(json.dumps(out, indent=1) + "\n")


def margin(a, f: float = 1.05):
    """Check the program for eight switches that is written for 5% more traffic, at every load.

    Its condition also reads the queue of flow 1. A random local search of 15 minutes over the six
    numbers of the condition found it, starting from the program for the modelled traffic."""
    code = f"( {steps((1, 17, 32, 34))} ) && ( q1 < 34 || q0 >= 36 )"
    body = text(code, "sends in a row", 3)
    file = "edge_budget_8x5_margin.buffy"
    (RESULTS / file).write_text(
        f"// Written by certsyn from {MODEL.name} for 8 switches that share a link of 5 packets per "
        f"step, for up to {f} times the traffic.\n\n" + body[body.index("const B"):])
    r = {"file": file, "code": code, "rate": 5}
    first, link, sent = at_load(8, r, f)
    r["buffer"], lost = link.room((LOSS - first[0]) * sent)
    say(f"  with a margin: room for {r['buffer']} at {f} times the traffic")
    with ProcessPoolExecutor(a.jobs) as pool:
        r["loads"] = sorted([[f, first[0] + lost / sent, first[1]],
                             *pool.map(under_load, [(8, r, x) for x in LOADS if x != f])])
    for x, zero, one in r["loads"]:
        say(f"  with a margin, {x} times the traffic: flow 0 at most {zero:.2e}, flow 1 {one:.2e}")
    (RESULTS / "budget_margin.json").write_text(json.dumps(r, indent=1) + "\n")


def needed(n: int, rate: int) -> tuple[int, float]:
    """The smallest link buffer for which any independent programs whose chains have no period could
    keep the limit in the long run, and the least share of packets that they lose with it.

    If switch i loses the share x_i of its packets, it sends p_i = a (1 - x_i) per step, for a rate of
    a. The network then loses at least the mean of the x_i plus f(p) / (n a), where f is `least_lost`.
    The slope of f in p_i is the chance that the other switches alone fill the link, which is below 1.
    So this bound grows with every x_i, and it is smallest for switches that lose nothing."""
    sends = [RATES["drops0"]] * n
    share = [least_lost(sends, rate, room) / (n * RATES["drops0"]) for room in range(n + 1)]
    room = next(r for r, x in enumerate(share) if x <= LOSS)
    return room, share[room]


def rank(r: dict) -> tuple:
    return (r["buffer"] is None, r["buffer"] or 0, r.get("less") or max(r["switch"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seconds", type=float, default=400, help="limit per network")
    ap.add_argument("--load", action="store_true", help="only less and more traffic")
    a = ap.parse_args()
    if a.load:
        return loads(a.jobs), margin(a)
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
                          "needed": needed(n, rate)}
            say(f"  {n} switches: every program needs room for at least {out[n]['needed'][0]}, and "
                f"then loses at least {out[n]['needed'][1]:.2e}")
            body = text(steps(best[0]), "sends in a row", len(best[0]) - 1)
            (RESULTS / f"edge_budget_{n}x{rate}.buffy").write_text(
                f"// Written by certsyn from {MODEL.name} for {n} switches that share a link of "
                f"{rate} packets per step.\n\n" + body[body.index("const B"):])
    (RESULTS / "budget.json").write_text(json.dumps(out, indent=1) + "\n")
    loads(a.jobs)
    margin(a)


if __name__ == "__main__":
    main()
