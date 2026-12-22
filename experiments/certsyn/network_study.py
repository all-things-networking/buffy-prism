"""Write the scheduler of the edge switches for the sake of the link they share.

    python experiments/certsyn/network_study.py [--switches 8] [--rate 5] [--jobs 4]

Every switch runs edge.buffy, and flow 0 of all of them goes to one link. The scheduler's condition
is searched. Both flows may lose at most 1 packet in 100,000 at each switch, and the link's buffer
is to be as small as possible, with P(link backlog >= buffer) <= 1e-6. All numbers are proved from
the contract of one switch (compose.py). Writes results/network.json and results/edge_*.buffy.
"""

import argparse
import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from large_search import RESULTS, say
from scipy.sparse.linalg import splu

from certsyn.certify import verify
from certsyn.compose import Link, Module, least
from certsyn.model import build

MODEL = RESULTS.parent / "models" / "edge.buffy"
OUT = RESULTS / "network.json"
CHANCE, LOSS = 1e-6, 1e-5
RATES = {"drops0": 0.5, "drops1": 0.35}            # packets per step of the two flows


def written(code: str) -> str:
    return code.replace("q0", "backlog-p(ib0)").replace("q1", "backlog-p(ib1)")


def compiled(code: str):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "edge.buffy"
        p.write_text(MODEL.read_text().replace("??SEE", written(code)))
        return build(p)


def average(P, cost) -> float:
    """A proved upper bound on the long-run average of a cost per state."""
    n = P.shape[0]
    A = (sp.identity(n, format="csc") - P).tolil()
    A[:, 0] = 1.0                                      # F(0) = 0, and the average in its place
    F = splu(A.tocsc()).solve(cost)
    F[0] = 0.0
    return float(verify(P, cost, F)[0])


def evaluate(job) -> dict:
    code, switches, rate = job
    k = compiled(code)
    out = {"code": code, "states": k.n,
           "loss": [average(k.P, k.rewards[r]) / a for r, a in RATES.items()]}
    m = Module(k.P, k.var("edge_sent"))
    link = Link([(m, switches)], rate, most=120)
    b = link.buffer(CHANCE)
    return out | {"merged": m.n, "buffer": b, "needed": link.needed(CHANCE),
                  "chance": float(link.high[b]) if b else None}


def first_round() -> list[str]:
    out = ["q1 >= 0", "q1 < 1"]
    out += [f"q1 < {k}" for k in (2, 3, 4, 6, 8, 12, 16, 24, 32, 36)]
    out += [f"q0 >= {k}" for k in (2, 4, 8, 12, 16, 20, 24, 30, 36)]
    out += [f"q1 < q0 + {k}" for k in (0, 2, 4, 8, 16, 24, 32)]
    out += [f"q0 >= q1 + {k}" for k in (2, 4, 8, 16, 24)]
    out += [f"q0 >= {a} {op} q1 < {b}" for op in ("||", "&&") for a in (4, 12, 20, 28)
            for b in (2, 4, 8, 16, 32)]
    return out


def neighbours(code: str) -> list[str]:
    """The same condition with one constant moved by 1 or 2."""
    words = code.split()
    out = []
    for i, w in enumerate(words):
        if w.isdigit():
            out += [" ".join([*words[:i], str(int(w) + s), *words[i + 1:]])
                    for s in (-2, -1, 1, 2) if int(w) + s >= 0]
    return out


def rank(r: dict):
    """Requirements first, then the buffer, then the chance to exceed it."""
    return max(max(r["loss"]) / LOSS, 1.0), r["buffer"] or np.inf, r["chance"] or 1.0


def simulate(job) -> np.ndarray:
    """All switches and the link, by hand: how often the link holds each number of packets."""
    code, switches, rate, seed, seconds = job
    first = eval("lambda q0, q1: " + _numpy(code))
    rng, runs = np.random.default_rng(seed), 1500
    q0 = np.zeros((runs, switches), np.int16)
    q1, on, link = q0.copy(), np.zeros(q0.shape, bool), np.zeros(runs, np.int64)
    seen, began, step = np.zeros(1000, np.int64), time.time(), 0
    while time.time() - began < seconds:
        r = rng.random((3, *q0.shape), dtype=np.float32)
        on = r[0] < np.where(on, 0.8, 0.2)
        q0 = np.minimum(q0 + np.where(on, (r[1] < 0.6).astype(np.int16) + (r[1] < 0.3),
                                      r[1] < 0.1), 40)
        q1 = np.minimum(q1 + (r[2] < 0.35), 40)
        send = (q0 > 0) & ((q1 == 0) | first(q0, q1))
        q0, q1 = q0 - send, q1 - (~send & (q1 > 0))
        link = np.maximum(link + send.sum(axis=1) - rate, 0)
        step += 1
        if step > 1500:
            seen += np.bincount(np.minimum(link, 999), minlength=1000)
    return seen


def _numpy(code: str) -> str:
    for op, sign in (("||", "|"), ("&&", "&")):
        if op in code:
            a, b = code.split(op)
            return f"({a}) {sign} ({b})"
    return code


def bounds(a) -> dict:
    """The buffer that independent programs need at least, for every program within the limits."""
    sends = RATES["drops0"] * (1 - LOSS)
    return {str(n): least([sends] * n, a.rate * n // a.switches, CHANCE)
            for n in sorted({a.switches, *a.more}) if a.rate * n % a.switches == 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--switches", type=int, default=8)
    ap.add_argument("--rate", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--more", type=int, nargs="+", default=[4, 16, 32])
    ap.add_argument("--simulate", type=float, default=20, help="seconds per simulation")
    a = ap.parse_args()
    began, seen = time.time(), {}
    with ProcessPoolExecutor(a.jobs) as pool:
        def run(codes):
            todo = [c for c in dict.fromkeys(codes) if c not in seen]
            seen.update(zip(todo, pool.map(evaluate, [(c, a.switches, a.rate) for c in todo])))
        run(first_round())
        while True:
            best = sorted(seen.values(), key=rank)[:3]
            say(f"  {len(seen)} conditions, best: " + "; ".join(
                f"{r['code']}: buffer {r['buffer']}, losses {r['loss'][0]:.1e} {r['loss'][1]:.1e}"
                for r in best) + f"  [{time.time() - began:.0f} s]")
            before = len(seen)
            run([c for r in best for c in neighbours(r["code"])])
            if len(seen) == before:
                break
        rows = {"switches": a.switches, "rate": a.rate, "seconds": time.time() - began,
                "tried": len(seen), "programs": {}, "all": list(seen.values())}
        paced = RESULTS / "edge_pace.buffy"        # from pacing_study.py
        for name, code in (("synthesised", best[0]["code"]), ("flow 0 first", "q1 >= 0"),
                           ("flow 1 first", "q1 < 1"), *[("with a register", "")] * paced.exists()):
            k = compiled(code) if code else build(paced)
            m, sizes = Module(k.P, k.var("edge_sent")), {}
            waits = [average(k.P, k.var(q).astype(float)) / a for q, a in
                     (("edge_ib0", RATES["drops0"]), ("edge_ib1", RATES["drops1"]))]
            say(f"  {name}: a packet waits {waits[0]:.1f} steps on average (flow 0), "
                f"{waits[1]:.1f} (flow 1)")
            for n in sorted({a.switches, *a.more}):
                rate = a.rate * n / a.switches
                if rate != int(rate):
                    continue
                t0 = time.time()
                link = Link([(m, n)], int(rate), most=120)
                std = link.standard(np.arange(2000)) <= CHANCE
                sizes[n] = {"rate": int(rate), "buffer": link.buffer(CHANCE),
                            "needed": link.needed(CHANCE), "standard": int(std.argmax()),
                            "states": f"{float(k.n) ** n:.1e}", "seconds": time.time() - t0,
                            "high": link.high[:101].tolist(), "low": link.low[:101].tolist()}
                say(f"  {name}, {n} switches: buffer {sizes[n]['buffer']} proved, at least "
                    f"{sizes[n]['needed']}, standard bound {sizes[n]['standard']}  "
                    f"[{sizes[n]['seconds']:.0f} s]")
            if not code:
                rows["programs"][name] = {"states": k.n, "merged": m.n, "sizes": sizes,
                                          "waits": waits}
                continue
            h = sum(pool.map(simulate, [(code, a.switches, a.rate, s, a.simulate)
                                        for s in range(a.jobs)]))
            tail = h[::-1].cumsum()[::-1] / h.sum()
            rows["programs"][name] = seen[code] | {
                "sizes": sizes, "simulated": tail[:101].tolist(), "samples": int(h.sum()),
                "waits": waits}
            say("  simulated: " + ", ".join(
                f"b {b}: {tail[b]:.1e} (proved {sizes[a.switches]['low'][b]:.1e} to "
                f"{sizes[a.switches]['high'][b]:.1e})" for b in (10, 20, 30, 40)))
    # One contract per program is enough for a link that is shared by switches of several kinds.
    parts = [Module(k.P, k.var("edge_sent")) for k in map(compiled, (best[0]["code"], "q1 >= 0"))]
    link = Link([(m, a.switches // 2) for m in parts], a.rate, most=120)
    rows["mixed"] = {"buffer": link.buffer(CHANCE), "needed": link.needed(CHANCE)}
    say(f"  half of the switches with each program: {rows['mixed']}")
    rows["least"] = bounds(a)
    text = MODEL.read_text().replace("??SEE", written(best[0]["code"]))
    (RESULTS / f"edge_{a.switches}x{a.rate}.buffy").write_text(
        f"// Written by certsyn from {MODEL.name} for {a.switches} switches that share a link of "
        f"{a.rate} packets per step.\n\n" + text[text.index("const B"):])
    OUT.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
