"""Lower bounds for whole networks (certsyn.floors) next to proved upper bounds for finished programs.

    BUFFYC=/path/to/buffyc-mc python experiments/certsyn/floors_study.py [--jobs 2]
    python experiments/certsyn/floors_study.py --simulate SECONDS [--jobs 4] [--seed 1]     adds one run per job

1. Buffers. Edge switches send to links in a row or in a tree (NETWORKS in path_study.py). In the whole network
   at most 1 in 100,000 packets of flow 0 may be lost. The study finds the least room that every link needs,
   for all independent programs whose chains have no period. (Programs that take turns can do with less.)
   It proves that these rooms are enough for a finished program.
2. Queues. How often the last link holds b packets, for the program with a register of path_study.py
   and links with unlimited space.
3. Types. Eight crossbars share two links (xbar_network.toml). A bound for the crossbar alone allows
   programs that act one step late, and the bound for the network does not.
4. Networks that are refused, because their parts are not independent.

--simulate runs network_sim.c for the finished programs of part 1 and needs the results of the first
command. Both write to results/floors.json.
"""

import argparse
import json
import re
import subprocess
import tempfile
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from large_search import RESULTS, say
from network_study import LOSS, RATES, average
from path_study import NETWORKS, OUT as PATHS, PROGRAMS

from certsyn import compose, floors
from certsyn.model import build

HERE = Path(__file__).parent
FINISHED = {"two in a row": ("edge_budget_8x5.buffy", "1,20,32,36"),
            "two in a row, 32 switches": ("edge_budget_16x10.buffy", "1,15,24,28"),
            "two first links": ("edge_budget_8x5.buffy", "1,20,32,36"),
            "three in a row": ("edge_budget_8x5.buffy", "1,20,32,36")}
OFFERED = 0.8                                             # packets per step at one crossbar
XBARS = {"in time": "stages8", "one step late": "pace3"}  # the best finished programs


def edges(network, rooms=None, sent=RATES["drops0"]) -> floors.Network:
    """A network of path_study.py. Nothing is assumed about the switches, not even that they lose packets.
    `sent` is for one program: the packets that it sends per step."""
    n = len(network)
    return floors.Network(
        [floors.Module(f"s{i}", {"up": sent}, count=k) for i, (k, _, _) in enumerate(network)],
        [floors.Link(f"l{i}", rate, (f"s{i}.up", *(f"l{j}" for j in range(n) if network[j][2] == i)),
                     rooms and rooms[i]) for i, (_, rate, _) in enumerate(network)])


def enough(job) -> dict:
    """An upper bound on the loss of flow 0 in the whole network, for links with these rooms.

    With limited room every link holds, sends and passes on at most what it would with unlimited
    space, in every step. It loses q + A - rate - room packets, which is at most what the
    unlimited link holds in excess of the room, so `Link.lost` applies to every link."""
    name, rooms = job
    began, network = time.time(), NETWORKS[name]
    k = build(RESULTS / FINISHED[name][0])
    m, into, lost = compose.Module(k.P, k.var("edge_sent")), {i: {} for i in range(len(network))}, []
    first = [average(k.P, k.rewards[r]) / a for r, a in RATES.items()]
    sent = sum(n for n, _, _ in network) * RATES["drops0"]
    for i, (switches, rate, to) in enumerate(network):
        feeds = [(m, switches)] + [(compose.Upstream(list(f), r), n) for (f, r), n in into[i].items()]
        link = compose.Link(feeds, rate, 80, None if len(feeds) == 1 else 250 if sent <= 8 else 125)
        lost.append(link.lost(rooms[i], 2 if len(feeds) == 1 else 0) / sent)
        if to >= 0:
            key = tuple(feeds), rate
            into[to][key] = into[to].get(key, 0) + 1
    return {"switches": first, "links": lost, "total": first[0] + sum(lost), "seconds": time.time() - began}


def buffers(jobs: int) -> dict:
    out = {}
    for name, network in NETWORKS.items():
        net, sent = edges(network), sum(n for n, _, _ in network) * RATES["drops0"]
        rooms = list(net.least_rooms(LOSS * sent).values())
        less = [net.loss({f"l{j}": r - 1 for j, r in enumerate(rooms) if j == i}) / sent for i in range(len(rooms))]
        out[name] = {"rooms": rooms, "one_less": less, "least_loss": edges(network, rooms).loss() / sent}
    with ProcessPoolExecutor(jobs) as pool:
        for name, up in zip(out, pool.map(enough, [(n, r["rooms"]) for n, r in out.items()])):
            out[name]["finished"] = up | {"program": FINISHED[name][0]}
            r = out[name]
            say(f"  {name}: rooms {r['rooms']} are needed (with one packet less, a loss of at least "
                f"{min(r['one_less']):.2e}) and enough ({r['least_loss']:.3e} to {up['total']:.3e})")
    return out


def simulate(result: dict, seconds: float, seeds: range):
    """Adds runs of network_sim.c to the recorded ones, one per seed."""
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["cc", "-O3", "-o", f"{d}/sim", str(HERE / "network_sim.c")], check=True)
        for name, r in result["buffers"].items():
            links = [str(x) for (n, c, to), k in zip(NETWORKS[name], r["rooms"]) for x in (n, c, k, to)]
            runs = [subprocess.Popen([f"{d}/sim", FINISHED[name][1], str(seconds), str(seed), *links],
                                     stdout=subprocess.PIPE, text=True) for seed in seeds]
            rows = {seed: [int(x) for x in p.communicate()[0].split()] for seed, p in zip(seeds, runs)}
            r["simulated"] = summary({x[0]: x[1:] for x in r.get("simulated", {}).get("runs", [])} | rows)
            say(f"  {name}: simulated {r['simulated']['total']:.3e} (standard error {r['simulated']['error']:.0e}), "
                f"proved {r['least_loss']:.3e} to {r['finished']['total']:.3e}")


def summary(rows: dict) -> dict:
    """All runs together. `runs` has the seed, the steps, the packets that came, and those lost at the
    switches and at every link. The standard error comes from the spread between the runs."""
    came, lost = sum(x[1] for x in rows.values()), sum(sum(x[2:]) for x in rows.values())
    spread = sum((sum(x[2:]) - x[1] * lost / came) ** 2 / x[1] for x in rows.values()) / (len(rows) - 1)
    return {"total": lost / came, "error": (spread / came) ** .5, "packets": came,
            "links": [sum(x) / came for x in list(zip(*rows.values()))[3:]],
            "runs": [[seed, *x] for seed, x in sorted(rows.items())]}


def queues() -> dict:
    """The last link, for the recorded bounds of path_study.py."""
    recorded, out = json.loads(PATHS.read_text()), {}
    k = build(RESULTS / PROGRAMS["with a register"][0])
    sent = RATES["drops0"] - average(k.P, k.rewards["drops0"])
    for name, network in NETWORKS.items():
        high = recorded[name]["with a register"]["high"]
        net, last, b, rows = edges(network, sent=sent), f"l{len(network) - 1}", 1, []
        while (low := net.holds(last, b)) > 0:
            rows.append([b, low, high[b]])
            b += 1
        out[name] = {"holds": rows, "ratio": max(h / l for _, l, h in rows), "beyond": high[b]}
        say(f"  {name}: up to {b - 1} packets, the bounds differ by a factor of at most {out[name]['ratio']:.3f}, "
            f"and {b} are held in at most {high[b]:.1e} of the steps")
    return out


def recording(text: str) -> str:
    """The program with two registers that say whether a packet left on each output."""
    moves = re.findall(r"if \((.+)\) \{ move-p\((\w+), (\w+), 1\); \}", text)
    mark = re.search(r"\n    // sending.*\n", text)
    if len(moves) != 4 or not mark:
        raise ValueError("expected four moves at the end")
    code = "".join(f"    sent{o} = (" + " || ".join(f"(({g}) && backlog-p({q}) > 0)" for g, q, p in moves
                                                    if p == f"out{o}") + ") ? 1 : 0;\n" for o in (0, 1))
    text = text[:mark.start() + 1] + code + text[mark.start() + 1:]
    start = text.index("{", text.index("xbar(buffer")) + 1
    return text[:start] + "\n    global int<0..1> sent0 = 0;\n    global int<0..1> sent1 = 0;" + text[start:]


def crossbars(job) -> dict:
    """An upper bound on the share of packets lost by eight crossbars with this program and the two links."""
    name, table = job
    began = time.time()
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "xbar.buffy"
        p.write_text(recording((RESULTS / f"xbar_pipe_sketch_{name}.buffy").read_text()))
        k = build(p)
    count, own, lost = table["module"]["xbar"]["count"], average(k.P, k.rewards["all"]), []
    for j, l in enumerate(table["link"].values()):
        m = compose.Module(k.P, k.var(f"xbar_sent{j}"))
        lost.append(compose.Link([(m, count)], l["rate"], 60).lost(l["room"], 2))
    sent = [average(k.P, k.var(f"xbar_sent{j}").astype(float)) for j in (0, 1)]
    if abs(sum(sent) + own - OFFERED) > 1e-6:
        raise ValueError("packets are missing")
    return {"crossbar": own / OFFERED, "links": [x / (count * OFFERED) for x in lost],
            "total": own / OFFERED + sum(lost) / (count * OFFERED), "seconds": time.time() - began}


def types(jobs: int) -> dict:
    table = tomllib.loads((HERE / "xbar_network.toml").read_text())
    holes = json.loads((RESULTS / "types.json").read_text())["hole_types"]["types"]
    out = {"types": {}, "finished": {}}
    for name, h in holes.items():
        table["module"]["xbar"]["floor"] = h["floor"] * OFFERED
        net = floors.read(table)
        out["types"][name] = {"alone": h["floor"], "network": net.loss() / net.offered()}
    with ProcessPoolExecutor(jobs) as pool:
        for label, up in zip(XBARS, pool.map(crossbars, [(x, table) for x in XBARS.values()])):
            out["finished"][label] = up | {"program": f"xbar_pipe_sketch_{XBARS[label]}.buffy"}
            say(f"  the program that acts {label} loses at most {100 * up['total']:.3f}% in the network")
    # A limit that the program in time keeps, and that a crossbar one step late could keep alone
    limit = out["limit"] = 0.032
    for name, t in out["types"].items():
        t["alone_allowed"], t["network_allowed"] = t["alone"] <= limit, t["network"] <= limit
        say(f"  {name}: at least {100 * t['alone']:.3f}% alone, {100 * t['network']:.3f}% in the network"
            + ("" if t["network_allowed"] else ", rejected" + (" only by the network" if t["alone_allowed"] else "")))
    return out


def refused() -> dict:
    table = tomllib.loads((HERE / "xbar_network.toml").read_text())
    meet = {**table, "link": {**table["link"], "z": {"rate": 8, "takes": ["x", "y"]}}}
    clock = {**table, "module": {"xbar": {**table["module"]["xbar"], "clock": "slots"}}}
    out = {"both outputs meet again": floors.read(meet).problems, "a common clock": floors.read(clock).problems}
    for name, p in out.items():
        say(f"  {name}: {p[0]}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--simulate", type=float, default=0)
    ap.add_argument("--seed", type=int, default=1, help="of the first run")
    a = ap.parse_args()
    old = RESULTS / "floors.json"
    if a.simulate:
        result = json.loads(old.read_text())
        simulate(result, a.simulate, range(a.seed, a.seed + a.jobs))
    else:
        result = {"buffers": buffers(a.jobs), "queues": queues(), "types": types(a.jobs), "refused": refused()}
        for name, r in (json.loads(old.read_text())["buffers"] if old.exists() else {}).items():
            if r["rooms"] == result["buffers"][name]["rooms"] and "simulated" in r:
                result["buffers"][name]["simulated"] = r["simulated"]
    old.write_text(json.dumps(result, indent=1) + "\n")
