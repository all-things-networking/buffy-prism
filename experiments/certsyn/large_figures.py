"""Figures for docs/notes/certsyn-larger-queues.md, from the recorded results.

    python experiments/certsyn/large_figures.py
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from figures import AQUA, BLUE, INK2, ORANGE, plt, save  # noqa: E402

RESULTS = HERE / "results"


def crossbar():
    """Proved loss of the best rule per kind of hardware, as a multiple of the lower bound."""
    data = json.loads((RESULTS / "large_search.json").read_text())
    sizes = sorted(map(int, data))
    fig, ax = plt.subplots(figsize=(6.4, 3.5))

    def line(y, color, name, **style):
        ax.plot(sizes, y, color=color, marker="o", label=name, clip_on=False, **style)
        ax.annotate(f"{y[-1]:.2f}", (sizes[-1], y[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", color=INK2)
    line([data[str(M)]["flags"]["rule"] / data[str(M)]["flags"]["bound"] for M in sizes], INK2,
         "fixed rule: nothing to send", ls=(0, (4, 2)))
    for name, color, label in (("flags", ORANGE, "searched: empty or not"),
                               ("levels", AQUA, "searched: single lengths"),
                               ("sums", BLUE, "searched: lengths, sums, maxima")):
        line([min(r["proved"] for r in data[str(M)][name]["by_size"].values())
              / data[str(M)][name]["bound"] for M in sizes], color, label)
    ax.axhline(1, color=INK2, lw=0.8)
    ax.text(sizes[0], 0.985, "no program below this line", color=INK2, va="top", fontsize=8.5)
    ax.set(xlabel="Packets per queue", ylabel="Proved loss / lower bound", xticks=sizes,
           ylim=(0.85, 2.6))
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "large_crossbar.png")


def admission():
    """Loss of the bursty port, with the other two ports held to 2%."""
    data = json.loads((RESULTS / "admission.json").read_text())
    sizes = sorted(map(int, data))
    ours = [100 * min(t["proved"][0] for h in ("switch", "queues")
                      for t in data[str(M)][h]["tops"].values()) for M in sizes]
    known = [data[str(M)]["known"]["Dynamic Thresholds, alpha per port"] for M in sizes]
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    ax.plot([M for M, k in zip(sizes, known) if k], [100 * k["losses"][0] for k in known if k],
            color=ORANGE, marker="o", label="Dynamic Thresholds, best alpha per port")
    ax.plot(sizes, ours, color=BLUE, marker="o", label="synthesised rule")
    ax.plot(sizes, [100 * data[str(M)]["bound"] for M in sizes], color=INK2, lw=1.2,
            ls=(0, (4, 2)), label="lower bound for every rule")
    ax.set(xlabel="Buffer size (packets)", ylabel="Loss of the bursty port (%)", xticks=sizes,
           ylim=(0, 28))
    ax.legend(loc="upper right")
    fig.tight_layout()
    save(fig, "large_admission.png")


def link():
    """How much the shared link holds, for three schedulers of the switches: proved and simulated."""
    plain = json.loads((RESULTS / "network.json").read_text())
    paced = json.loads((RESULTS / "pacing.json").read_text())
    first = plain["programs"]["flow 0 first"]
    first = first | {"high": first["sizes"][str(plain["switches"])]["high"]}
    best = min((r for m, r in paced["best"].items() if m != "nothing"),
               key=lambda r: (r["buffer"], r["chance"]))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for r, color, name in ((first, ORANGE, "flow 0 first"),
                           (paced["best"]["nothing"], AQUA, "synthesised, no register"),
                           (best, BLUE, "synthesised, with a register")):
        b = [i for i in range(1, 61) if r["high"][i] > 3e-9]
        ax.plot(b, [r["high"][i] for i in b], color=color, label=name)
        some = [i for i in b[::1 if r is best else 3] if r["simulated"][i] > 2e-6]   # rarer is noisy
        ax.plot(some, [r["simulated"][i] for i in some], color=color, marker="o", ls="", ms=5)
    ax.axhline(1e-6, color=INK2, lw=0.8)
    ax.text(16, 1.25e-6, "one in a million", color=INK2, ha="center", fontsize=8.5)
    ax.plot([], [], color=INK2, label="proved bound")
    ax.plot([], [], color=INK2, marker="o", ls="", ms=5, label="simulated")
    ax.set(xlabel="Packets waiting for the link (b)", ylabel="Chance of at least b packets",
           yscale="log", xlim=(0, 60), ylim=(3e-9, 1))
    ax.legend(loc="upper right")
    fig.tight_layout()
    save(fig, "shared_link.png")


if __name__ == "__main__":
    crossbar()
    admission()
    link()
