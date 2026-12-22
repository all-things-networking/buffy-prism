"""How long packets wait on a path: at their scheduler, at the links after it, and in total. Proved from
one contract per scheduler, and compared with the simulations of path_study.py. Needs BUFFYC.

python delay_study.py                  all networks of path_study.py, and results/delays.json
python delay_study.py --only two ...   some of them"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from path_study import HERE, NETWORKS, PROGRAMS, SIMS, tail

from certsyn import delay
from certsyn.compose import Module, Upstream
from certsyn.model import build

OUT = HERE / "results" / "delays.json"
MOST = 160
PLACES = "switch", "links", "total"


def along(m: Module, network) -> list:
    """The links that a packet from the first link passes, with the traffic that joins it at each."""
    link, came, path = 0, None, []
    while link >= 0:
        switches, rate, to = network[link]
        joins = [] if link == 0 else [(m, switches)]
        joins += [(Upstream([(m, n)], r), 1) for i, (n, r, t) in enumerate(network) if t == link and i != came]
        path.append((joins, rate))
        link, came = to, link
    return path


def prove(job) -> dict:
    program, network = job
    began = time.time()
    k = build(HERE / "results" / PROGRAMS[program][0])
    sent = k.var("edge_sent")
    m = Module(k.P, sent)
    at = delay.switch(k.P, k.var("edge_ib0"), sent, MOST)
    on = delay.links(m, NETWORKS[network][0][0], along(m, NETWORKS[network]), MOST)
    high = {"switch": at[0], "links": on[0], "total": delay.total(at, on)}
    return {"program": program, "network": network, "seconds": time.time() - began,
            "high": {p: [float(x) for x in v] for p, v in high.items()}, "whatever": [float(x) for x in on[1]]}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--jobs", type=int, default=1)
    a.add_argument("--only", nargs="*", default=list(NETWORKS))
    a = a.parse_args()
    sims, out = json.loads(SIMS.read_text()), json.loads(OUT.read_text()) if OUT.exists() else {}
    with ProcessPoolExecutor(a.jobs, max_tasks_per_child=1) as pool:
        for r in pool.map(prove, [(p, n) for n in a.only for p in PROGRAMS]):
            runs = list(sims[r["network"]][r["program"]].values())
            links = len(NETWORKS[r["network"]])
            r["packets"] = sum(sum(x[links]) for x in runs)
            r["simulated"], r["within"] = {}, {}
            print(f"{r['network']}, {r['program']}: {r['seconds']:.0f} s, {r['packets']:.1e} packets simulated")
            for i, place in enumerate(PLACES):
                counts = np.zeros(601)
                for x in runs:
                    counts[:len(x[links + i])] += x[links + i]
                true, high = tail(counts)[1:], np.array(r["high"][place])         # [w]: more than w steps
                seen = [w for w in range(MOST) if true[w] * r["packets"] > 1000]
                r["simulated"][place] = [float(true[w]) for w in range(len(seen))]
                # the longest wait of all but a share p of the packets, proved and simulated
                r["within"][place] = {str(p): [int((high <= p).argmax()), int((true <= p).argmax())]
                                      for p in (1e-2, 1e-4, 1e-6)}
                worst = max((high[w] / true[w], w) for w in seen if true[w] >= 1e-6)
                show = seen if len(seen) < 9 else seen[::10]
                print(f"   {place:6} {r['within'][place]}, at most {worst[0]:.2f}x (at {worst[1]}):  " +
                      "  ".join(f">{w}: {true[w]:.1e} {high[w] / true[w]:.2f}x" for w in show), flush=True)
            out.setdefault(r["network"], {})[r["program"]] = r
            OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
