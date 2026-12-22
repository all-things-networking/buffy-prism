"""The loss of flow 0 in a whole network, at the switches and at the link they share.

    BUFFYC=/path/to/buffyc-mc python experiments/certsyn/network_loss.py

Takes the programs that network_study.py, pacing_study.py and clock_study.py have written, and finds
the smallest link buffer for which flow 0 is proved to lose at most 1 in 100,000 packets in all. The
result goes to results/network_loss.json.
"""

import json

from large_search import RESULTS, say
from network_study import LOSS, RATES, average

from certsyn.compose import Link, Module
from certsyn.model import build

PROGRAMS = {"without a register": "edge_8x5", "with a register": "edge_pace", "with a clock": "edge_clock"}


def main():
    out = {}
    for name, file in PROGRAMS.items():
        k = build(RESULTS / f"{file}.buffy")
        first = [average(k.P, k.rewards[r]) / a for r, a in RATES.items()]
        clock = k.var("edge_reg") if name == "with a clock" else None
        m = Module(k.P, k.var("edge_sent"), clock)
        out[name] = {"switch": first, "sizes": {}}
        for n, rate in ((8, 5), (16, 10), (32, 20)):
            parts = [(m, n // m.phases, z) for z in range(m.phases)]
            link = Link(parts, rate, most=80, longer=3e-8)
            sent = n * RATES["drops0"]                              # packets of flow 0 per step
            total = [first[0] + link.lost(room) / sent for room in range(80 - n)]
            room = next((r for r, x in enumerate(total) if x <= LOSS), None)
            out[name]["sizes"][n] = {"rate": rate, "buffer": room, "total": total}
            say(f"  {name}, {n} switches: {first[0]:.2e} at the switch, " + (
                f"{total[room]:.2e} in all with {room} packets at the link" if room is not None
                else f"at least {min(total):.2e} in all"))
    (RESULTS / "network_loss.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
