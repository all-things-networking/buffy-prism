"""Tests of code holes (sketch.py) and of the lower bound over all programs (bound.py):
python tests/test_sketch.py (or pytest, if installed).

Tests that compile Buffy programs are skipped if buffyc-mc is not available.
"""

import random
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from certsyn.bound import any_program, check, decision_process  # noqa: E402
from certsyn.model import find_compiler  # noqa: E402
from certsyn.sketch import (_evaluate, comparison, comparisons, completions,  # noqa: E402
                            fill, finish, join, nudge, set_constants, value)
from certsyn.synth import Spec  # noqa: E402

HERE = ROOT / "experiments" / "certsyn"


def _compiler() -> bool:
    try:
        find_compiler()
        return True
    except FileNotFoundError as e:
        print("  skipped:", e)
        return False


def _crossbar(folder: Path, B: int = 2) -> Spec:
    """The crossbar sketch with shorter queues, so that it builds fast."""
    spec = Spec.load(HERE / "xbar_sketch.toml")
    text = set_constants(spec.program.read_text(), {"B": B})
    spec.program = folder / "small.buffy"
    spec.program.write_text(text)
    return spec


def _raises(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return True
    return False


def test_fill_and_constants():
    text = "// ??A is a gap\nconst K = 3;   // size\nif (??A) { ??B }\n"
    out = fill(text, {"A": "x < K", "B": "y = 1;"})
    assert out == "// ??A is a gap\nconst K = 3;   // size\nif (x < K) { y = 1; }\n"
    assert _raises(fill, text, {"A": "x < K"})
    assert "const K = 0.25;" in set_constants(text, {"K": 0.25})
    assert _raises(set_constants, text, {"MISSING": 1})


def test_grammar_only_reads_what_the_hardware_offers():
    spec = Spec.load(HERE / "xbar_sketch.toml")
    for hw, offers in (("lengths", {"lengths", "flags"}), ("flags", {"flags"}), ("blind", set())):
        found = comparisons(spec, "SWITCH", hw)
        assert found
        for c in found:
            for s in c.reads:
                assert spec.symbols[s].get("reads") in offers | {None}
    assert _raises(comparison, spec, "{mine} < backlog", 1)          # not a declared symbol
    assert _raises(comparison, spec, "{queue} < {k}", 1)
    # The register statement that reads the queues' flags is not offered to blind hardware.
    c = comparison(spec, "{reg} >= {k}", 3)
    assert len(completions(spec, "SWITCH", c, "flags")) == 2
    assert len(completions(spec, "SWITCH", c, "blind")) == 1
    # A condition that does not read the register leaves it alone.
    c = comparison(spec, "{mine} < {k}", 1)
    assert [x["code"]["REMEMBER"] for x in completions(spec, "SWITCH", c, "lengths")] == [""]


def test_conditions_join_and_move():
    spec = Spec.load(HERE / "sched_sketch.toml")
    a, b = comparison(spec, "{q0} < {k}", 5), comparison(spec, "{q1} < {q0} + {k}", 9)
    c = join(a, b, "||")
    assert c.comparisons == 2 and c.reads == {"q0", "q1"}
    x = {"sched_ib0": np.array([4, 6, 6]), "sched_ib1": np.array([39, 14, 15])}
    assert list(eval(c.state, {}, x)) == [True, True, False]
    moved = [n.parts for n in nudge(spec, c, 2)]
    assert len(moved) == 4 and (("{q0} < {k}", 3), ("{q1} < {q0} + {k}", 9)) in moved


def _simulate_crossbar(switch, remember, steps, seed, B=2, D=2, R=6, late=0):
    """The crossbar of xbar_sketch.buffy written by hand: the fraction of packets lost. The
    program's decision to send is carried out `late` steps after it is made."""
    rng = random.Random(seed)
    q = {"00": 0, "11": 0, "01": 0, "10": 0}
    serves = (("00", "11"), ("01", "10"))
    burst = {"00": (2, .15), "11": (1, .25), "01": (1, .15), "10": (2, .05)}
    cfg = wait = reg = lost = came = 0
    under_way = [()] * late
    for _ in range(steps):
        for f, (size, p) in burst.items():
            if rng.random() < p:
                came += size
                kept = min(B - q[f], size)
                lost += size - kept
                q[f] += kept
        mine, other = serves[cfg], serves[1 - cfg]
        v = {"mine": sum(q[f] for f in mine), "other": sum(q[f] for f in other),
             "mineq": sum(q[f] > 0 for f in mine), "otherq": sum(q[f] > 0 for f in other),
             "cfg": cfg, "reg": reg}
        send = ()
        if wait > 0:
            wait -= 1
        elif switch(v):
            cfg, wait, reg = 1 - cfg, D - 1, 0
        else:
            send = mine
            reg = remember(v, R)
        under_way.append(send)
        for f in under_way.pop(0):
            q[f] = max(q[f] - 1, 0)
    return lost / came


def test_crossbar_matches_a_hand_written_simulator():
    if not _compiler():
        return
    count, keep = (lambda v, R: min(v["reg"] + 1, R)), (lambda v, R: v["reg"])
    idle = lambda v, R: min(v["reg"] + 1, R) if v["mineq"] < 2 else 0      # noqa: E731
    cases = [
        ("{mine} + {k} < {other}", 1, lambda v: v["mine"] + 1 < v["other"], 0, keep),
        ("{reg} >= {k} + 2 * {cfg}", 2, lambda v: v["reg"] >= 2 + 2 * v["cfg"], 0, count),
        ("{reg} >= {k}", 3, lambda v: v["reg"] >= 3, 1, idle),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        spec = _crossbar(Path(tmp))
        for form, k, switch, pick, remember in cases:
            cand = completions(spec, "SWITCH", comparison(spec, form, k), None)[pick]
            row = _evaluate((spec, cand))
            assert not row.get("error"), row["error"]
            runs = [_simulate_crossbar(switch, remember, 200_000, s) for s in range(4)]
            mean, err = np.mean(runs), np.std(runs, ddof=1) / 2
            print(f"  {form:26s} proved {row['proved']['loss']:.4f}, simulated {mean:.4f} "
                  f"+- {err:.4f}")
            assert abs(mean - row["proved"]["loss"]) < 6 * err + 0.002


def test_lower_bound_holds_for_every_program_tried():
    if not _compiler():
        return
    with tempfile.TemporaryDirectory() as tmp:
        spec = _crossbar(Path(tmp))
        b = any_program(spec)["bound"]
        lengths = [c for c in comparisons(spec, "SWITCH", "lengths")]
        rows = [_evaluate((spec, x)) for c in lengths[::4]
                for x in completions(spec, "SWITCH", c, "lengths")]
        vals = [value(spec, r) for r in rows if not r.get("error")]
        assert len(vals) >= 10
        print(f"  bound {b:.4f}, best of {len(vals)} programs {min(vals):.4f}")
        assert 0 < b <= min(vals)
        # The checker turns any function into a valid bound: a wrong one only gives a weaker one.
        prog = Path(tmp) / "free.buffy"
        prog.write_text(fill(spec.program.read_text(), spec.bound["fill"]))
        d = decision_process(prog, "ANY", spec)
        cost = d.c["loss"]
        rng = np.random.default_rng(0)
        for size in (0.0, 0.01, 1.0):
            g = check(d, cost, size * rng.random(len(cost[0]))) * d.stages / 0.8
            assert g <= b


def test_finished_program_is_standalone_and_proved():
    if not _compiler():
        return
    with tempfile.TemporaryDirectory() as tmp:
        spec = _crossbar(Path(tmp))
        cand = completions(spec, "SWITCH", comparison(spec, "{reg} >= {k}", 3), "blind")[0]
        row = _evaluate((spec, cand))
        out = Path(tmp) / "done.buffy"
        f = finish(spec, row, out, "Written by certsyn.")
        text = "\n".join(s.split("//")[0] for s in out.read_text().splitlines())
        assert "??" not in text and "reg >= 3" in text
        assert abs(f["proved"]["loss"] - row["proved"]["loss"]) < 1e-9
        assert f["computed"]["loss"] <= f["proved"]["loss"] <= f["computed"]["loss"] * (1 + 1e-6)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
