"""How far the proved losses of the shared link are from the true ones.

    BUFFYC=/path/to/buffyc-mc python experiments/certsyn/loss_check.py

`Link.lost` leaves out some of the conditions for a loss, so its bound can be above the true loss. This
script brackets the true loss in another way. The exact joint law of the link's arrivals in the last few steps gives
the loss at the end of them for a link that starts empty and for one that starts full. The loss grows
with what the link holds at the start, so the truth lies between the two. This uses plain floating
point and only works for a few steps. The result goes to results/loss_check.json.
"""

import json

import numpy as np
from large_search import RESULTS, say
from network_study import RATES, average

from certsyn.compose import Module
from certsyn.model import build

SIZES = {8: (5, 7), 16: (10, 5), 32: (20, 4)}                 # switches: link rate, steps
CASES = (("edge_budget_8x5", {8: (2, 3)}), ("edge_budget_16x10", {16: (4, 5)}),
         ("edge_budget_32x20", {32: (5, 6)}),
         ("edge_pace", {8: (2, 3, 4, 5, 6), 16: (5, 6), 32: (7, 8)}),
         ("edge_clock", {8: (0, 1, 2), 16: (0, 1), 32: (0,)}))


def arrivals(m: Module, n: int, w: int, phase: int = 0) -> np.ndarray:
    """[a_1, ..., a_w]: the chance that n programs send a_1, ..., a_w packets in w steps in a row.
    Programs with a clock start at every slot equally often, and `phase` moves all of them on."""
    size, axes, out = (n + 1,) * w, tuple(range(w)), 1.0
    T, sends = m.P.T.tocsr(), [(m.sent == j)[:, None] for j in (0, 1)]
    for ahead in range(m.phases):
        V = m._start(phase + ahead)[:, None]
        for step in range(w):
            V = V if step == 0 else T @ V
            V = np.stack([V * s for s in sends], axis=2).reshape(m.n, -1)
        out = out * np.fft.rfftn(V.sum(axis=0).reshape((2,) * w), size, axes) ** (n // m.phases)
    return np.maximum(np.fft.irfftn(out, size, axes), 0)


def between(law: np.ndarray, rate: int, room: int) -> tuple[float, float]:
    """The packets lost per step at a link that keeps `room` packets, at least and at most."""
    w, out = law.ndim, []
    for q in (0, room):
        for t in range(w):
            a = np.arange(len(law), dtype=np.int16).reshape([-1 if i == t else 1 for i in range(w)])
            over = q + a - rate
            q = np.clip(over, 0, room)
        out.append(float((law * np.maximum(over - room, 0)).sum()))
    return tuple(out)


def main():
    out = {}
    for file, sizes in CASES:
        k = build(RESULTS / f"{file}.buffy")
        clock = k.var("edge_reg") if file == "edge_clock" else None
        m = Module(k.P, k.var("edge_sent"), clock)
        switch = average(k.P, k.rewards["drops0"]) / RATES["drops0"]
        out[file] = {"switch": switch, "sizes": {}}
        for n, rooms in sizes.items():
            rate, w = SIZES[n]
            law, sent = arrivals(m, n, w), n * RATES["drops0"]
            total = {K: [switch + x / sent for x in between(law, rate, K)] for K in rooms}
            out[file]["sizes"][n] = {"rate": rate, "steps": w, "total": total}
            for K, (lo, hi) in total.items():
                say(f"  {file}, {n} switches, room for {K}: flow 0 loses {lo:.3e} to {hi:.3e} in all")
    (RESULTS / "loss_check.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
