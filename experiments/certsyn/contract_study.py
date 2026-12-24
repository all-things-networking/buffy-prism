"""Networks proved from contracts (src/certsyn/contracts.py): how much larger the bounds are than those for given
programs, which programs can replace each other, and streams that meet again. Needs BUFFYC.

python contract_study.py                 all parts, and results/contracts.json
python contract_study.py --only paths    some of them: paths, replace, clock, again"""

import argparse
import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from functools import reduce
from itertools import product
from pathlib import Path

import numpy as np

from path_study import HERE, NETWORKS, PROGRAMS

from certsyn.contracts import backlog, copies, interface, join, output, program, waits
from certsyn.model import build

RESULTS = HERE / "results"
OUT = RESULTS / "contracts.json"
CHANCE = 1e-6
RECORDED = "pace", "budget_8x5", "budget_8x5_margin", "budget_16x10", "budget_32x20", "deadline_3", "deadline_6", "8x5"
# The scheduler with a register sends the next packet in a row only if so many are waiting.
THRESHOLDS = (14, 18, 20, 24), (28, 32, 36), (34, 40)
EXAMPLES = tuple(product((14, 20), (28, 36), (34, 40)))             # the programs that the interface is made from


def describe(source: str):
    """The interface of a scheduler, for the packets of flow 0."""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "edge.buffy"
        p.write_text(source)
        k = build(p)
    return interface(k.P, "edge", k.var("edge_ib0"), k.var("edge_sent"), k.rewards["drops0"])


def code(name: str) -> str:
    return (RESULTS / f"edge_{name}.buffy").read_text()


def variant(thresholds) -> str:
    s = code("pace")
    for old, new in zip((18, 31, 40), thresholds):
        if s.count(f"backlog-p(ib0) >= {old} ") != 1:
            raise ValueError(f"expected one threshold of {old}")
        s = s.replace(f"backlog-p(ib0) >= {old} ", f"backlog-p(ib0) >= {new} new ")
    return s.replace(" new ", " ")


def feeds(net, link: int, c, skip: int | None = None) -> list:
    """The streams that come to a link, if every scheduler has the contract c."""
    return [copies(c, net[link][0], f"switch {link}.")] * (net[link][0] > 0) + [
        output(join(*feeds(net, i, c)), rate) for i, (_, rate, to) in enumerate(net) if to == link and i != skip]


def network(net, I) -> dict:
    """What the last link holds, and how long the packets from the first link wait in total."""
    began = time.time()
    high = backlog(join(*feeds(net, len(net) - 1, I.sends)), net[-1][1])
    path, link, came = [], 0, None
    while link >= 0:
        path.append((feeds(net, link, I.sends, came) if link else [], net[link][1]))
        came, link = link, net[link][2]
    late = waits(I, net[0][0], path)
    return {"high": high.tolist(), "buffer": first(high), "late": late.tolist(), "wait": first(late),
            "seconds": time.time() - began}


def first(bounds) -> int | None:
    """The first place where the bound is small enough."""
    return int((bounds <= CHANCE).argmax()) if (bounds <= CHANCE).any() else None


def paths(pool) -> dict:
    known, waited = (json.loads((RESULTS / f).read_text()) for f in ("paths.json", "delays.json"))
    out = {}
    names = [PROGRAMS[p][0].removeprefix("edge_").removesuffix(".buffy") for p in PROGRAMS]
    for p, I in zip(PROGRAMS, pool.map(describe, map(code, names))):
        for name, net in NETWORKS.items():
            r, true = network(net, I), known[name][p]["simulated"]
            old = {"buffer": [known[name][p]["buffer"], known[name][p]["needed"]],
                   "wait": waited[name][p]["within"]["total"][str(CHANCE)]}
            r["ratio"] = max(r["high"][b] / true[b] for b in range(1, len(true)) if true[b] >= CHANCE)
            out.setdefault(name, {})[p] = r | {"given": old}
            print(f"{name}, {p}: buffer {r['buffer']}, for the given program {old['buffer'][0]}, simulated "
                  f"{old['buffer'][1]}; wait {r['wait']}, {old['wait'][0]}, {old['wait'][1]}; chances at most "
                  f"{r['ratio']:.1f} times the simulated ones; {r['seconds']:.1f} s", flush=True)
    return out


def replace(pool) -> dict:
    """One interface for many schedulers, and one proof per network for all of them."""
    all_of = list(product(*THRESHOLDS))
    found = dict(zip(all_of, pool.map(describe, map(variant, all_of))))
    whole = reduce(lambda a, b: a | b, (found[t] for t in EXAMPLES)).loosened()
    others = dict(zip(RECORDED, pool.map(describe, map(code, RECORDED))))
    out = {"networks": {n: network(net, whole) for n, net in NETWORKS.items()}, "lost": whole.lost, "fits": {}}
    for name, I in [(str(t), I) for t, I in found.items() if t not in EXAMPLES] + list(others.items()):
        parts = {"sends": I.sends <= whole.sends, "sent": I.sent >= whole.sent, "lost": I.lost <= whole.lost,
                 "waits": bool((I.waits <= whole.waits).all())}
        out["fits"][name] = [k for k, ok in parts.items() if not ok]
    if not all(found[t] <= whole for t in EXAMPLES):
        raise AssertionError("an example does not fit")
    print("one interface for", len(EXAMPLES), "schedulers:",
          {n: (r["buffer"], r["wait"]) for n, r in out["networks"].items()}, f"lost {whole.lost:.1e}")
    print("others that fit:", [n for n, why in out["fits"].items() if not why])
    print("others that do not:", {n: why for n, why in out["fits"].items() if why}, flush=True)
    return out


def clock(pool) -> dict:
    """Schedulers that share a clock have a period. Their contract covers every step of it."""
    k = build(RESULTS / "edge_clock.buffy")
    c, out = program(k.P, k.var("edge_sent"), "edge"), {}
    for name, net in NETWORKS.items():
        high = backlog(join(*feeds(net, len(net) - 1, c)), net[-1][1])
        out[name] = {"high": high.tolist(), "buffer": first(high)}
        print(f"{name}, with a clock: buffer {out[name]['buffer']}", flush=True)
    return out


def again(pool) -> dict:
    """Two outputs of the same eight crossbars pass a link each, and then share a link."""
    from floors_study import recording
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "xbar.buffy"
        p.write_text(recording((RESULTS / "xbar_pipe_sketch_stages8.buffy").read_text()))
        k = build(p)
    a, b = (output(copies(program(k.P, k.var(f"xbar_sent{j}"), "xbar"), 8, "switch "), 5) for j in (0, 1))
    out = {}
    for rate in (8, 9):
        same, other = (backlog(join(a, x), rate, 400) for x in (b, b.of("other switches")))
        out[str(rate)] = {"same": first(same), "other": first(other)}
        print(f"link of {rate}: buffer {first(same)} if the streams come from the same crossbars, "
              f"{first(other)} if not", flush=True)
    return out


PARTS = {"paths": paths, "replace": replace, "clock": clock, "again": again}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--jobs", type=int, default=1)
    a.add_argument("--only", nargs="*", default=list(PARTS), choices=list(PARTS))
    a = a.parse_args()
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    with ProcessPoolExecutor(a.jobs) as pool:
        for part in a.only:
            out[part] = PARTS[part](pool)
            OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
