"""Tests of the pipeline model (pipeline.py): python tests/test_pipeline.py (or pytest, if
installed). Tests that compile Buffy programs are skipped if buffyc-mc is not available."""

import copy
import random
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from certsyn.analysis import stationary  # noqa: E402
from certsyn.model import build, find_compiler  # noqa: E402
from certsyn.pipeline import Hardware, Unsupported, check, emit, layout, same_chain  # noqa: E402
from certsyn.sketch import (comparison, comparisons, completions, fill, fits,  # noqa: E402
                            join, set_constants)
from certsyn.synth import Spec  # noqa: E402

HERE = ROOT / "experiments" / "certsyn"
PAIR = Hardware(registers=2, depth=4)

NET = """
network {
    capacity m.a = 3;
    capacity m.b = 3;
    traffic m.a ~ bernoulli(0.4);
    traffic m.b ~ bernoulli(0.3);
}
reward lost: drops-p(m.a) + drops-p(m.b);
"""


def _program(body: str) -> str:
    return "const K = 2;\nm(buffer a, buffer b, buffer out) {\n" + body + "\n}\n" + NET


def _compiler() -> bool:
    try:
        find_compiler()
        return True
    except FileNotFoundError as e:
        print("  skipped:", e)
        return False


def _why(body: str, hw: Hardware) -> str:
    la, why = layout(_program(body), "m", hw)
    return "" if la else "; ".join(why)


def test_operations_take_one_stage_each():
    body = """local bool x;
    x = backlog-p(a) + 1 < backlog-p(b);
    if (x) { move-p(b, out, 1); } else { move-p(a, out, 1); }"""
    la, _ = layout(_program(body), "m", Hardware())
    assert la.stages == 3 and len(la.ports) == 2           # read, add, compare
    assert "4 stages" not in _why(body, Hardware(stages=3))
    assert _why(body, Hardware(stages=2)) == "3 stages"
    assert "2 queue lengths" in _why(body, Hardware(reads=1))
    # Whether a queue is empty is known without a read.
    la, _ = layout(_program("if (backlog-p(a) > 0) { move-p(a, out, 1); }"), "m", Hardware())
    assert not la.ports and la.stages == 0


def test_a_register_is_used_in_one_stage():
    # x (0 to 3) chooses what is compared, and the comparison decides how x changes: the
    # comparison has to happen inside the update of x.
    body = """global int<0..3> x = 0;
    local int n;
    n = x > 1 ? backlog-p(a) : backlog-p(b);
    if (n > 1) { x = x < 3 ? x + 1 : 0; move-p(a, out, 1); } else { move-p(b, out, 1); }"""
    la, why = layout(_program(body), "m", Hardware(depth=9))
    assert la is not None, why
    assert la.summary()["update_depth"] == 4
    assert "chains 4 operations" in _why(body, Hardware(depth=3))
    # One port cannot serve both reads: its address would need x before x's own stage.
    assert "2 queue lengths" in _why(body, Hardware(depth=9, reads=1))


def test_one_bit_registers_are_handled_by_computing_both_cases():
    body = """global int<0..1> x = 0;
    local int n;
    n = x == 1 ? backlog-p(a) : backlog-p(b);
    if (n > 1) { x = 1 - x; } else if (x == 1) { move-p(a, out, 1); } else { move-p(b, out, 1); }"""
    la, _ = layout(_program(body), "m", Hardware(depth=2))
    assert la.copies == ("x",) and la.summary()["update_depth"] <= 2


def test_an_alternating_read_needs_one_port():
    body = """global int<0..1> turn = 0;
    local int n;
    n = turn == 1 ? backlog-p(a) : backlog-p(b);
    if (n > 1) { move-p(a, out, 1); } else { move-p(b, out, 1); }
    turn = 1 - turn;"""
    la, _ = layout(_program(body), "m", Hardware(reads=1))
    assert len(la.ports) == 1 and la.read_stage == 2       # the bit first, then the read


def test_check_finds_broken_layouts():
    spec = Spec.load(HERE / "xbar_pipe_sketch.toml")
    cond = comparison(spec, "{mine} + {k} < {other}", 3)
    text = fill(spec.program.read_text(), completions(spec, "SWITCH", cond, None)[0]["code"])
    la, _ = layout(text, "xbar", PAIR)
    assert check(la, PAIR) == []
    moved = 0
    for i in list(la.stage):
        if la.stage[i] >= 1 and la.graph.args(i):
            bad = copy.copy(la)
            bad.stage = {**la.stage, i: min(la.stage[a] for a in la.graph.args(i)) - 1}
            assert check(bad, PAIR), la.graph.nodes[i]
            moved += 1
    assert moved > 15
    bad = copy.copy(la)
    bad.ports = la.ports[1:]
    assert check(bad, PAIR)
    assert check(la, Hardware(stages=la.stages - 1, registers=2, depth=4))
    assert check(la, Hardware(registers=1, depth=4))
    assert check(la, Hardware(registers=2, depth=1))


def test_width_spreads_operations_over_stages():
    spec = Spec.load(HERE / "xbar_pipe_sketch.toml")
    cond = comparison(spec, "{mine} + {k} < {other}", 3)
    text = fill(spec.program.read_text(), completions(spec, "SWITCH", cond, None)[0]["code"])
    wide, _ = layout(text, "xbar", PAIR)
    slim, _ = layout(text, "xbar", Hardware(registers=2, depth=4, per_stage=1))
    assert slim.stages > wide.stages and check(slim, Hardware(per_stage=1, registers=2, depth=4)) == []
    assert check(wide, Hardware(per_stage=1, registers=2, depth=4))


def test_unsupported_code_is_refused():
    for body in ("global int<0..3>[2] x;", "move-p(a, out, 1); if (backlog-p(a) > 1) { move-p(b, out, 1); }",
                 "y = 1;", "local int n; n = backlog-p(a |> flow == 1);"):
        try:
            layout(_program(body), "m", Hardware())
        except Unsupported:
            continue
        raise AssertionError(body)


def test_staged_programs_have_the_same_chain():
    if not _compiler():
        return
    with tempfile.TemporaryDirectory() as tmp:
        spec = Spec.load(HERE / "xbar_pipe_sketch.toml")
        small = set_constants(spec.program.read_text(), {"B": 2})
        port = Spec.load(HERE / "sched_port_sketch.toml")
        short = set_constants(port.program.read_text(), {"B": 6, "PT": 0.9})
        cases = []
        for c in comparisons(spec, "SWITCH", None)[::9]:
            c = join(c, comparison(spec, "{otherq} > {k}", 0), "&&")
            cases += [(small, "xbar", x["code"]) for x in completions(spec, "SWITCH", c, None)]
        for c in comparisons(port, "SHAPE", None)[::4]:
            cases += [(short, "sched", x["code"]) for x in completions(port, "SHAPE", c, None)]
        styles = set()
        for n, (sketch, name, code) in enumerate(cases):
            text = fill(sketch, code)
            plain, staged = Path(tmp) / f"p{n}.buffy", Path(tmp) / f"s{n}.buffy"
            plain.write_text(text)
            k = build(plain)
            done = set()
            for hw in (Hardware(registers=3, depth=9), Hardware(registers=3, depth=4),
                       Hardware(registers=2, depth=9, reads=1, per_stage=2)):
                la, _ = layout(text, name, hw)
                out = emit(text, name, la) if la else None
                if la and out not in done:
                    done.add(out)
                    staged.write_text(out)
                    assert same_chain(k, build(staged)), (code, hw)
                    styles.add((la.copies, len(la.ports), la.stages))
        print(f"  {len(cases)} programs, {len(styles)} kinds of layout")
        assert len(styles) >= 8
        # The comparison notices a program that behaves differently.
        a, b = Path(tmp) / "a.buffy", Path(tmp) / "b.buffy"
        a.write_text(_program("if (backlog-p(a) > 1) { move-p(a, out, 1); } else { move-p(b, out, 1); }"))
        b.write_text(_program("if (backlog-p(a) > 0) { move-p(a, out, 1); } else { move-p(b, out, 1); }"))
        assert not same_chain(build(a), build(b))


def _simulate_one_read(k, j, pf, steps, seed, B=12, at=5):
    """The scheduler that takes turns reading, written by hand: how often queue 0 holds at
    least `at` packets at the start of a step."""
    rng = random.Random(seed)
    on = q0 = q1 = turn = last = hits = 0
    for _ in range(steps):
        hits += q0 >= at
        u = rng.random()
        q0 = min(B, q0 + ((u < 0.6) + (u < 0.3) if on else u < 0.1))
        q1 = min(B, q1 + (rng.random() < 0.35))
        now = q1 < j if turn else q0 >= k
        first = now or last or rng.random() < pf
        if q0 and (not q1 or first):
            q0 -= 1
        elif q1:
            q1 -= 1
        last, turn = now, 1 - turn
        on = rng.random() < (0.8 if on else 0.2)
    return hits / steps


def test_one_read_scheduler_matches_a_hand_written_simulator():
    if not _compiler():
        return
    spec = Spec.load(HERE / "sched_port_sketch.toml")
    shape = next(c for c in comparisons(spec, "SHAPE", None)
                 if "last" in c.reads and "||" in str(c.code)).parts[0][0]
    code = completions(spec, "SHAPE", comparison(spec, shape, (("k", 2), ("j", 7))), None)[0]["code"]
    text = set_constants(fill(spec.program.read_text(), code), {"B": 12, "PT": 1, "PF": 0.3})
    la, why = layout(text, "sched", Hardware(reads=1, memory=2, depth=4))
    assert la, why
    assert layout(text, "sched", Hardware(memory=1))[1] == ["2 registers in total"]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "one.buffy"
        path.write_text(emit(text, "sched", la))
        k = build(path)
    pi, _ = stationary(k.P)
    exact = float(pi @ (k.var("sched_ib0") >= 5))
    runs = [_simulate_one_read(2, 7, 0.3, 300_000, s) for s in range(4)]
    mean, err = np.mean(runs), np.std(runs, ddof=1) / 2
    print(f"  computed {exact:.5f}, simulated {mean:.5f} +- {err:.5f}")
    assert abs(mean - exact) < 5 * err + 0.01 * exact and err < 0.05 * exact


def test_hardware_filters_the_grammar():
    spec = Spec.load(HERE / "xbar_pipe_sketch.toml")
    timer = comparison(spec, "{reg} >= ({cfg} == 1 ? {k} : {k} + 2)", 3)
    styles = [x["code"]["BUSY"] for x in completions(spec, "SWITCH", timer, "stages3")
              if fits(spec, x["code"], "stages3")]
    assert styles == ["reg < D - 1"]               # one register for both uses
    diff = completions(spec, "SWITCH", comparison(spec, "{mine} + {k} < {other}", 3), None)[0]
    assert fits(spec, diff["code"], "stages8") and not fits(spec, diff["code"], "stages4")
    assert not fits(spec, diff["code"], "reads2")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name, flush=True)
