"""Admission rules for a shared buffer with many ports: proofs without listing the states.

    python experiments/certsyn/ports_study.py [--sizes 3x8 4x12 6x20 8x32] [--seconds 600]

For each number of ports and buffer size: the best of about 40 rules by simulation, a proved
upper bound on the loss of that rule, and a proved lower bound on the loss of every rule. For up
to 4 ports, Buffy compiles models/ports.buffy with the rule, and both proofs are checked again on
the chain that Buffy builds.
"""

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from math import comb
from pathlib import Path

import numpy as np

from certsyn.certify import verify
from certsyn.model import build
from certsyn.ports import Ports
from certsyn.sketch import set_constants

HERE = Path(__file__).resolve().parent
MODEL = HERE / "models" / "ports.buffy"
RESULTS = HERE / "results"


def say(s=""):
    print(s, flush=True)


def rules(M: int) -> dict:
    """Dynamic Thresholds, fixed limits, and rules own + c * s < T, as (code, function)."""
    out = {f"own < {a} * (M - s)": lambda x, s, a=a: x < a * (M - s) for a in (1, 2, 3, 4, 6, 8, 16)}
    out |= {f"own < {K}": lambda x, s, K=K: x < K for K in (M // 3, M // 2, 2 * M // 3, M)}
    for c in (1, 2, 4, 8):
        for T in sorted({c * M + M // 8 + d * max(1, c * M // 32) for d in range(-6, 3)}):
            out[f"own + {c} * s < {T}"] = lambda x, s, c=c, T=T: x + c * s < T
    return out


def best_rule(p: Ports, threads: int):
    """The rule with the least simulated loss: a first pass over all, a longer one over five."""
    every = rules(p.M)
    with ThreadPoolExecutor(threads) as pool:
        for runs, steps, keep in ((800, 6000, 5), (2000, 20_000, 1)):
            got = list(pool.map(lambda z: (p.simulate(p.rule(z[1]), runs, steps, seed=1)[0][0],
                                          z[0]),
                                every.items()))
            every = {name: every[name] for _, name in sorted(got)[:keep]}
    return next(iter(every.items()))


def on_chain(p: Ports, code: str, proofs: dict) -> dict:
    """Both proofs on the chain Buffy builds, with the same F. The chain makes one of the
    switch's events per step, and the reward of a state is the chance that the coming step loses
    a packet. `scale` turns losses per step into fractions of the packets offered."""
    text = set_constants(MODEL.read_text(), {"N": p.N, "M": p.M})
    text = text.replace("backlog-p(q[k]) < ALPHA * (M - s)",
                        re.sub(r"\bown\b", "backlog-p(q[k])", code))
    path = RESULTS / f"ports_{p.N}x{p.M}.buffy"
    path.write_text(text)
    k = build(path)
    P = np.stack([k.var(f"sw_on_{i}") for i in range(p.N)], axis=1).astype(int)
    X = np.stack([k.var(f"sw_q_{i}") for i in range(p.N)], axis=1).astype(int)
    lost, kind = k.rewards["lost"], p.kinds[0]
    scale = p.N * (max(kind.arrive) + kind.send + max(kind.up, kind.down)) / p.offered[0]
    F = {n: p.value(v, P, X) for n, v in proofs.items()}
    high = verify(k.P, lost, F["upper"])[0]
    low = -verify(k.P, -lost, -F["lower"])[0]
    pi, step = np.full(k.n, 1 / k.n), 1.0              # the rule's loss, by iteration
    while step > 1e-13:
        new = pi @ k.P
        pi, step = new, float(np.abs(new - pi).max())
    return {"states": k.n, "loss": float(pi @ lost * scale), "upper": float(high * scale),
            "lower": float(low * scale)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["3x8", "4x12", "6x20", "8x32"])
    ap.add_argument("--seconds", type=float, default=600, help="limit per proof")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--rule", help="use this rule and skip the simulation of rules")
    ap.add_argument("--out", default="ports.json")
    a = ap.parse_args()
    out = RESULTS / a.out
    done = json.loads(out.read_text()) if out.exists() else {}
    for size in a.sizes:
        N, M = map(int, size.split("x"))
        p, t0 = Ports(N, M, degree=4, rich=True), time.time()
        code, f = (a.rule, rules(M)[a.rule]) if a.rule else best_rule(p, a.threads)
        admit = p.rule(f)
        (loss,), (error,), states = p.simulate(admit, 2000, 20_000, keep=3000)
        load = p.offered[0]
        count = 2 ** N * comb(M + N, N)
        say(f"{N} ports, {M} packets, {count:.3g} states: best rule {code}, simulated loss "
            f"{loss / load:.5f} +- {error / load:.5f}  [{time.time() - t0:.0f} s]")
        row = {"rule": code, "states": count, "simulated": loss / load,
               "error": error / load}
        proofs = {}
        for name, rule in (("upper", admit), ("lower", None)):
            t = time.time()
            bound, proofs[name] = p.prove(loss, states, rule, seconds=a.seconds,
                                          threads=a.threads, like=admit, log=say)
            row[name], row[f"{name} seconds"] = bound / load, round(time.time() - t)
            say(f"  {name}: {row[name]:.5f} = {bound / loss:.3f}x  [{time.time() - t:.0f} s]")
        if N <= 4:
            row["chain"] = on_chain(p, code, proofs)
            say(f"  on Buffy's chain: {row['chain']}")
        done[size] = row
        out.write_text(json.dumps(done, indent=1) + "\n")
        np.savez_compressed(RESULTS / f"ports_{size}.npz", **proofs)


if __name__ == "__main__":
    main()
