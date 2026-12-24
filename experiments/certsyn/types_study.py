"""What the types of views.py accept and reject.

    python experiments/certsyn/types_study.py [--seconds 20]

1. The recorded pipeline programs: stages, delay, reads and register limits, found by the types alone.
2. A claim that cannot be built: the crossbar's 8-stage rule on a pipeline of 4 stages per step.
3. Lower bounds ("floors") for what a decision sees and how late it acts, and the hole types that
   one of them rejects.
4. A sketch that looks at the queues itself, where a floor must not carry over to another delay.

Writes results/types.json.
"""

import argparse
import json
import tomllib
from pathlib import Path

from certsyn.grid import Grid
from certsyn.pipeline import Hardware, emit, layout
from certsyn.sketch import delayed, fill
from certsyn.synth import Spec
from certsyn.views import (Floor, answer, blind, check, infer, later, least_delay, reject, show,
                           view)
from certsyn.window import Window

HERE = Path(__file__).parent
RESULTS = HERE / "results"
LIMIT = 0.03
SEES = {"length": lambda x: x, "nonempty": lambda x: min(x, 1), "atleast2": lambda x: int(x > 1),
        "nothing": lambda x: 0}


def hardware(spec: str, name: str) -> Hardware:
    d = tomllib.loads((HERE / f"{spec}.toml").read_text())["hardware"][name]
    return Hardware(**{k: v for k, v in d.items() if k in Hardware.__dataclass_fields__})


def recorded() -> dict:
    out = {}
    for spec, method in (("xbar_pipe_sketch", "xbar"), ("sched_port_sketch", "sched")):
        for name, row in json.loads((RESULTS / f"{spec}.json").read_text())["hardware"].items():
            text, hw = (RESULTS / f"{spec}_{name}.buffy").read_text(), hardware(spec, name)
            t, p = infer(text, method), row["finished"]["pipeline"]
            late = row.get("delay") or 0
            mine = {"stages": t.stages, "reads": t.ports,
                    "registers_together": max(map(len, t.groups), default=0),
                    "update_depth": max(t.chain.values(), default=0), "delay": least_delay(t, hw)}
            out[f"{spec} {name}"] = mine | {
                "as_recorded": mine == {k: p[k] for k in mine if k != "delay"} | {"delay": late},
                "problems": check(text, method, hw, late), "sees": show(t.acting())}
    return out


def claims() -> dict:
    """The crossbar's rules for 8 and for 4 stages, on a pipeline of 4 stages per step."""
    rows = json.loads((RESULTS / "xbar_pipe_sketch.json").read_text())["hardware"]
    sketch, hw = (HERE / "models/xbar_pipe_sketch.buffy").read_text(), Hardware(depth=4, pace=4)
    out = {}
    for name in ("stages8", "stages4"):
        text = fill(sketch, rows[name]["code"])
        la, _ = layout(text, "xbar", Hardware(depth=4))
        for late in (0, 1):
            out[f"{name}, {late} late"] = check(emit(text, "xbar", la, late), "xbar", hw, late)
    return out


def floors(spec: Spec, method: str, windows=(1, 2, 3, 4), delays=(0, 1, 2), kinds=tuple(SEES),
           seconds: float = 20) -> list[Floor]:
    """The proved bounds of grid.py (every length) and window.py (a label of every length now, and
    the lengths some steps later), for each delay. Their views are those at the moment of acting."""
    sketch, out = spec.program.read_text(), []
    for late in delays:
        g = Grid(delayed(sketch, fill(sketch, spec.bound["fill"]), late, [spec.bound["hole"]]),
                 method, "all", spec.bound["hole"])
        name = f"{spec.program.stem}"
        if "length" in kinds:
            out.append(Floor.of(name, late, view(g.queues, length=late), g.solve()[0] / g.rate, "grid"))
        for kind in kinds:
            if kind == "length":
                continue
            for d in windows:
                w = later(view(g.queues, length=d, **({} if kind == "nothing" else {kind: 0})), late)
                out.append(Floor.of(name, late, w, Window(g, d, SEES[kind]).solve(seconds=seconds)[0],
                                    f"window {d}"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20)
    a = ap.parse_args()
    res = {"recorded": recorded(), "claims": claims()}
    for k, r in res["recorded"].items():
        print(f"{k:42s} {r['stages']} stages, {r['delay']} late, {r['reads']} reads "
              f"{'as recorded' if r['as_recorded'] and not r['problems'] else 'DIFFERENT'} | {r['sees']}")
    for k, r in res["claims"].items():
        print(f"{k}: {'; '.join(r) or 'accepted'}")

    spec = Spec.load(HERE / "xbar_pipe_sketch.toml")
    sketch = spec.program.read_text()
    all_ = floors(spec, "xbar", seconds=a.seconds)
    is_blind = blind(sketch, spec.bound["fill"], spec.bound["hole"], "xbar")
    one = [f for f in all_ if f.delay == 1 and f.proof == "grid"]
    queues = ["v00", "v11", "v01", "v10"]
    table = {}
    for kind in SEES:
        for late in (0, 1, 2):
            w = {} if kind == "nothing" else view(queues, **{kind: late})
            hit = reject(one, "xbar_pipe_sketch", late, w, LIMIT, is_blind)
            own = max(f.value for f in all_ if f.covers("xbar_pipe_sketch", late, w, is_blind))
            table[f"{kind}, {late} late"] = {"rejected_by_one_floor": hit is not None, "floor": own}
            print(f"sees {kind:9s} {late} late: floor {100 * own:.3f}%  "
                  f"{'rejected by ' + format(100 * hit.value, '.3f') + '%' if hit else 'open'}")
    res["floors"] = [{"delay": f.delay, "sees": show(dict(f.sees)), "floor": f.value, "proof": f.proof}
                     for f in all_]
    res["hole_types"] = {"limit": LIMIT, "one_floor": one[0].value, "sketch_is_blind": is_blind, "types": table}

    peek = Spec.load(HERE / "peek_sketch.toml")
    text = peek.program.read_text()
    rows = floors(peek, "link", delays=(0, 1), kinds=("length",))
    seen = blind(text, peek.bound["fill"], "ANY", "link")
    wrong = reject(rows[:1], "peek_sketch", 1, dict(rows[1].sees), 0.06, seen)
    res["peek"] = {"sketch_is_blind": seen, "in_time": rows[0].value, "one_late": rows[1].value,
                   "carried_over": wrong is not None}
    print(f"sketch that looks itself: {100 * rows[0].value:.3f}% in time, {100 * rows[1].value:.3f}% one "
          f"step late; carried over: {wrong is not None}")
    code = json.loads((RESULTS / "xbar_pipe_sketch.json").read_text())["hardware"]["stages8"]["code"]
    print("the 8-stage condition sees", show(answer(sketch, code, "SWITCH", "xbar", ("ANY",))))
    (RESULTS / "types.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
