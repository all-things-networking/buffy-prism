"""Tests of the types in views.py, against histories, the layout pass and false claims:
python tests/test_views.py [NAME ...] (or pytest, if installed)."""

import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from certsyn.pipeline import COMPARE, ARITH, Hardware, Reader, Unsupported, _arrange, emit, layout  # noqa: E402
from certsyn.sketch import fill  # noqa: E402
from certsyn.views import (LENGTH, NEVER, Floor, age, answer, blind, check, export, infer, join, later, least_delay,  # noqa: E402
                           reject, view, views, weaker)

MODELS = ROOT / "experiments/certsyn/models"
QUEUES = ("a", "b", "c")


def random_method(rng: random.Random, nested: bool = False) -> str:
    """A method with three queues, up to three registers, locals and nested branches. `nested`: with a choice
    between the lengths of all queues."""
    regs = [f"r{i}" for i in range(rng.randint(1, 3))]
    names, nums = [], []

    def num(d):
        k = rng.random()
        if d == 0 or k < .5:
            return rng.choice([f"backlog-p({rng.choice(QUEUES)})", rng.choice(regs), str(rng.randint(0, 4)),
                               *nums])
        if k < .8:
            return f"({num(d - 1)} {rng.choice('+-')} {num(d - 1)})"
        return f"({bit(d - 1)} ? {num(d - 1)} : {num(d - 1)})"

    def bit(d):
        k = rng.random()
        if d == 0 or k < .55:
            x = rng.choice([f"backlog-p({rng.choice(QUEUES)})", rng.choice(regs), num(max(d - 1, 0))])
            return f"({x} {rng.choice(list(COMPARE))} {rng.choice([str(rng.randint(0, 4)), num(0)])})"
        if k < .9:
            return f"({bit(d - 1)} {rng.choice(['&&', '||'])} {bit(d - 1)})"
        return f"(!{bit(d - 1)})"

    body = [f"global int<0..7> {r} = {rng.randint(0, 3)};" for r in regs]
    for i in range(rng.randint(1, 3)):
        body += [f"local int n{i};", f"n{i} = {num(2)};"]
        nums.append(f"n{i}")
    if nested:
        a, b, c = rng.sample(QUEUES, 3)
        body += ["local int pick;", f"pick = {bit(2)} ? backlog-p({a}) : ({bit(rng.randint(0, 1))} ? backlog-p({b}) "
                                    f": backlog-p({c}));"]
        nums += ["pick"] * 3
    for _ in range(rng.randint(1, 4)):
        r = rng.choice(regs)
        body.append(rng.choice([f"{r} = {num(1)};", f"if ({bit(1)}) {{ {r} = {num(1)}; }} else {{ {rng.choice(regs)} "
                                f"= {num(1)}; }}"]))
    body += ["local bool s0;", "local bool s1;", f"s0 = {bit(2)};", f"s1 = {bit(1)};",
             "if (s0) { move-p(a, o, 1); } else { move-p(b, o, 1); }", "if (s1) { move-p(c, o, 1); }"]
    return f"m(buffer a, buffer b, buffer c, buffer o) {{\n" + "\n".join(body) + "\n}\n"


def values(rd: Reader, history: list[dict]) -> list[dict]:
    """Every node's value in every step, for the lengths of each step."""
    g, out = rd.g, []
    state = {r: rd.initial.get(r, 0) for r in rd.registers}
    order = g.below([*rd.env.values(), *(c for c, *_ in rd.moves)])
    for y in history:
        val = {}
        for i in order:
            n, a = g.nodes[i], [val[x] for x in g.args(i)]
            val[i] = (n[1] if n[0] == "const" else state[n[1]] if n[0] == "reg" else y[n[1]] if n[0] == "len"
                      else y[n[1]] > 0 if n[0] == "flag" else not a[0] if n[0] == "not" else int(a[0])
                      if n[0] == "num" else (a[1] if a[0] else a[2]) if n[0] == "select" else
                      bool(a[0] and a[1]) if n[0] == "&&" else bool(a[0] or a[1]) if n[0] == "||" else
                      (COMPARE.get(n[0]) or ARITH[n[0]])(*a))
        state = {r: val[rd.env[r]] for r in rd.registers}
        out.append(val)
    return out


def alike(x: int, seen_length: bool, bits: list[int], rng: random.Random) -> int:
    """A length that no allowed label tells apart from x."""
    if seen_length:
        return x
    return rng.choice([z for z in range(6) if all((z >= k) == (x >= k) for k in bits)])


def test_a_value_depends_only_on_its_view():
    rng, checked, blind_ = random.Random(1), 0, 0
    for _ in range(600):
        rd = Reader(random_method(rng), "m")
        g, nxt = rd.g, {r: rd.env[r] for r in rd.registers}
        roots = [*nxt.values(), *(c for c, *_ in rd.moves)]
        seen, _ = views(g, g.below(roots), nxt)
        for i in rng.sample(roots, min(3, len(roots))):
            w, steps = seen[i], 6
            old = [{q: rng.randint(0, 5) for q in QUEUES} for _ in range(steps)]
            for _ in range(6):
                new = [{q: alike(y[q], age(w, q, LENGTH) <= steps - 1 - t,
                                 [l for (p, l), a in w.items() if p == q and l and a <= steps - 1 - t], rng)
                        for q in QUEUES} for t, y in enumerate(old)]
                blind_ += new != old
                checked += 1
                assert values(rd, old)[-1][i] == values(rd, new)[-1][i]
    assert checked > 3000 and blind_ > checked / 4       # many of the pairs really differ


def test_ages_cannot_be_raised():
    """Raising an inferred age by one step is wrong for many random programs, so the test above
    would notice."""
    rng, wrong = random.Random(7), 0
    for _ in range(300):
        rd = Reader(random_method(rng), "m")
        g, nxt = rd.g, {r: rd.env[r] for r in rd.registers}
        i = rd.moves[0][0]
        w = views(g, g.below([*nxt.values(), i]), nxt)[0][i]
        for (q, l), a in w.items():
            for _ in range(10):
                old = [{p: rng.randint(0, 5) for p in QUEUES} for _ in range(6)]
                new = [dict(y) for y in old]
                if a <= 5:
                    new[5 - a][q] = rng.randint(0, 5)
                    wrong += values(rd, old)[-1][i] != values(rd, new)[-1][i]
    assert wrong > 100


def test_stages_agree_with_the_layout_pass():
    """If every length has its own port, both find the same stages and ports. If a port may choose
    its queue, the layout pass sometimes counts a port too many or finds no layout. The types then find
    the layout without a choice, or one that is at least as good."""
    rng, chosen = random.Random(100), 0
    hw = Hardware(registers=99, depth=99)
    for n in range(1000):
        text = random_method(rng, nested=n >= 600)
        found = {}
        for addressed in (False, True):
            rd = Reader(text, "m")
            sends = [m for m in rd.moves if rd.g.value(m[0]) is None]
            live, todo = set(), [c for c, *_ in sends]
            while todo:
                for i in rd.g.below([todo.pop()]):
                    n = rd.g.nodes[i]
                    if n[0] == "reg" and n[1] not in live:
                        live.add(n[1])
                        todo.append(rd.env[n[1]])
            la = _arrange(rd.g, {r: rd.env[r] for r in rd.registers if r in live}, sends, (), addressed, hw)
            found[addressed] = la and (la.stages, len(la.ports))
        t = infer(text, "m", False)
        assert (t.stages, t.ports) == found[False]
        try:
            t = infer(text, "m", True)
        except Unsupported:
            assert found[True] is None
            continue
        assert (t.stages, t.ports) in (found[True], found[False]) or \
            found[True] and t.stages <= found[True][0] and t.ports <= found[True][1]
        chosen += found[True] != found[False]
    assert chosen >= 10


def test_a_choice_between_lengths_that_are_used_elsewhere():
    """Every length has its own port, so the choice is made after the reads, when its conditions are known."""
    text = """m(buffer a, buffer b, buffer c, buffer o) {
        global int<0..1> t = 0;
        local int n;
        local bool late;
        late = backlog-p(a) + backlog-p(b) + backlog-p(c) > 5;
        n = late ? backlog-p(a) : (t == 1 ? backlog-p(b) : backlog-p(c));
        if (n > 1) { move-p(a, o, 1); } else { move-p(b, o, 1); move-p(c, o, 1); }
        t = 1 - t;
    }"""
    for addressed in (True, False):
        t = infer(text, "m", addressed)
        assert (t.stages, t.ports) == (6, 3)
    assert check(text, "m", Hardware(pace=5, reads=3), 0) and not check(text, "m", Hardware(pace=6, reads=3), 0)


def test_registers_that_pass_a_decision_on():
    """`go1` hands a decision to `go2`, and `keep` copies it for another use."""
    body = """m(buffer a, buffer b, buffer o) {
        global int<0..1> go1 = 0; global int<0..1> go2 = 0; global int<0..1> keep = 0;
        local bool next;
        next = backlog-p(b) > 1%s;
        if (go2 == 1) { move-p(a, o, 1); }
        %s
        go2 = go1;
        go1 = next ? 1 : 0;
    }"""
    t = infer(body % ("", ""), "m")
    assert t.delays == {2} and t.acting() == view(["b"], atleast2=2) and not t.home
    t = infer(body % (" && keep == 0", "keep = go1;"), "m")
    assert t.acting() == view(["b"], atleast2=2) and set(t.home) == {"go1", "keep"}
    assert (t.reader.g.nodes[t.sends[0][0]][:2], t.sends[0][1]) == (("reg", "go1"), 1)
    try:
        infer("m(buffer a, buffer o) { if (backlog-p(a) > 0) { global int<0..1> r = 0; r = 1 - r; "
              "if (r == 1) { move-p(a, o, 1); } } }", "m")
    except Unsupported:
        return
    raise AssertionError("a register inside a branch")


def run_export(text: str, history: list[dict], names: list[str]) -> list[list[int]]:
    """The decisions in every step, computed from the exported numbers alone."""
    it = iter(map(int, text.split()))

    def read():
        k = next(it)
        if k < 5:
            return k, next(it)
        if k == 7:
            return k, read()
        if k == 8:
            return k, next(it), read(), next(it)
        return (k, next(it), read(), read()) if k == 5 else (k, read(), read(), read())

    def skip_view():
        for _ in range(3 * next(it)):
            next(it)
    upd, (_, _, count) = [], (next(it), next(it), next(it))
    for _ in range(count):
        next(it)
        upd.append(read())
        skip_view()
    sends = [(next(it), read()) for _ in range(next(it))]
    ops = [lambda a, b: a + b, lambda a, b: a - b, lambda a, b: a * b, min, max, lambda a, b: int(a < b),
           lambda a, b: int(a <= b), lambda a, b: int(a == b), lambda a, b: int(a != 0 and b != 0),
           lambda a, b: int(a != 0 or b != 0), lambda a, b: int(a > b), lambda a, b: int(a >= b),
           lambda a, b: int(a != b)]

    def value(e, y, s):
        k = e[0]
        return (e[1] if k == 0 else y[names[e[1]]] if k == 2 else int(y[names[e[1]]] > 0) if k == 3
                else s[e[1]] if k == 4 else ops[e[1]](value(e[2], y, s), value(e[3], y, s)) if k == 5
                else value(e[2] if value(e[1], y, s) else e[3], y, s) if k == 6 else 1 - value(e[1], y, s) if k == 7
                else ops[e[1]](value(e[2], y, s), e[3]))
    out, s = [], None
    for y, init in history:
        s = init if s is None else s
        out.append([value(e, y, s) for _, e in sends])
        s = [value(e, y, s) for e in upd]
    return out


def test_the_export_means_the_same():
    rng, seen = random.Random(3), 0
    for n in range(400):
        text = random_method(rng, nested=n % 4 == 0)
        t = infer(text, "m", False)
        regs, g = [r for c in t.groups for r in c], t.reader.g
        numbers = export(t, t.acting())
        names = sorted({g.nodes[i][1] for i in t.view if g.nodes[i][0] in ("len", "flag")})
        steps = [{q: rng.randint(0, 5) for q in QUEUES} for _ in range(5)]
        start = [t.reader.initial.get(r, 0) for r in regs]
        mine = run_export(numbers, [(y, start) for y in steps], names)
        for a, b in zip(mine, values(t.reader, steps)):
            assert a == [int(b[i]) for i, _ in t.sends]
            seen += len(a)
    assert seen > 2000


def least_pace(t) -> int:
    """The fewest stages per step for which the decisions are in time."""
    return max([1, *(-(-t.ready[i] // (d + 1)) for i, d in t.sends)])


def verified(files: dict[str, str]) -> dict[str, str] | None:
    """What lean/Observation.lean says about exported methods: "" or the parts that it rejects."""
    lean = shutil.which("lean") or str(Path.home() / ".elan" / "bin" / "lean")
    if not Path(lean).exists():
        print("skipped: Lean is not installed")
        return None
    with tempfile.TemporaryDirectory(prefix="certsyn-") as tmp:
        for name, text in files.items():
            (Path(tmp) / name).write_text(text)
        r = subprocess.run([lean, "--run", "Observation.lean", *(str(Path(tmp) / n) for n in files)],
                           cwd=ROOT / "lean", text=True, capture_output=True)
    lines = [x.rsplit(" ", 1) for x in r.stdout.splitlines() if x.startswith(("accepted ", "REJECTED "))]
    assert len(lines) == len(files), r.stdout + r.stderr
    return {Path(f).name: "" if x == "accepted" else x.removeprefix("REJECTED ") for x, f in lines}


def test_the_verified_checker():
    """The recorded pipeline programs pass lean/Observation.lean. Ages that are one step too old fail, and so
    does a pipeline with one stage less per step than the types say."""
    files, want = {}, {}
    results = ROOT / "experiments/certsyn/results"
    for path in sorted([*results.glob("*_pipe_sketch_*.buffy"), *results.glob("sched_port_sketch_*.buffy")]):
        t = infer(path.read_text(), "xbar" if path.name.startswith("xbar") else "sched")
        w, pace = t.acting(), least_pace(t)
        cases = {"ok": (w, pace, ""), "fast": (w, pace - 1, "stages")}
        if w:
            cases["old"] = later(w, 1), pace, "views"
        for kind, (sees, stages, why) in cases.items():
            files[f"{path.stem}_{kind}"], want[f"{path.stem}_{kind}"] = export(t, sees, stages), why
        if any(t.written.values()):        # a register that claims to hold older news than it does
            t.written = {r: later(w, 1) for r, w in t.written.items()}
            files[f"{path.stem}_register"], want[f"{path.stem}_register"] = export(t, t.acting(), pace), "views"
    assert len([w for w in want.values() if not w]) == 16 and len(want) > 48
    assert verified(files) in (want, None)


def test_the_verified_checker_on_random_methods(count=150):
    """Lean finds the views and the stages of random methods, with and without ports that choose their queue."""
    rng, files, fast = random.Random(12), {}, {}
    for n in range(count):
        text = random_method(rng, nested=n % 2 == 0)
        for addressed in (False, True):
            try:
                t = infer(text, "m", addressed)
            except Unsupported:
                continue
            pace = least_pace(t)
            files[f"{n}_{addressed}"] = export(t, t.acting(), pace)
            if pace > 1:
                fast[f"{n}_{addressed}_fast"] = export(t, t.acting(), pace - 1)
    said = verified(files | fast)
    if said:
        assert len(files) > 1.5 * count and not any(said[n] for n in files), {n: said[n] for n in files if said[n]}
        best = sum(said[n] == "stages" for n in fast)
        print(f"  {len(files)} accepted, {best} of {len(fast)} rejected with one stage less per step")
        assert best > .95 * len(fast)


def test_views():
    w = view(["x"], nonempty=0, length=2)
    assert age(w, "x", 1) == 0 and age(w, "x", 3) == 2 and age(w, "y", 1) == NEVER
    assert weaker(view(["x"], nonempty=1), w) and weaker(view(["x"], atleast3=2), w)
    assert not weaker(view(["x"], atleast3=1), w) and weaker({}, later(w, 5))
    assert join(view(["x"], length=1), view(["x"], nonempty=1)) == view(["x"], length=1)


CONDITION = ("mine < 1 && other > 1 || mine + 3 < other")
TIMED = {"BUSY": "wait > 0", "COUNT": "wait = wait - 1;", "START": "wait = D - 1;", "AFTER": ""}


def test_a_late_rule_cannot_claim_to_be_in_time():
    text = fill((MODELS / "xbar_pipe_sketch.buffy").read_text(), {"SWITCH": CONDITION, **TIMED})
    la, _ = layout(text, "xbar", Hardware(depth=4))
    hw = Hardware(depth=4, pace=4)
    assert la.stages == 8
    assert check(emit(text, "xbar", la, 0), "xbar", hw, 0)
    late = emit(text, "xbar", la, 1)
    assert not check(late, "xbar", hw, 1, view(["v00", "v01", "v10", "v11"], length=1))
    assert check(late, "xbar", hw, 0)                                     # the code acts one step late
    assert check(late, "xbar", hw, 1, view(["v00", "v01", "v10", "v11"], nonempty=1))
    assert infer(late, "xbar").delays == {1} and least_delay(infer(late, "xbar"), hw) == 1
    assert any("ports" in m for m in check(late, "xbar", Hardware(depth=4, pace=4, reads=3), 1))
    assert any("together" in m for m in check(late, "xbar", Hardware(depth=4, pace=4, registers=1), 1))
    assert any("chains" in m for m in check(late, "xbar", Hardware(depth=1, pace=4), 1))


def test_floors_carry_over_only_when_they_may():
    qs = ["x", "y"]
    late = Floor.of("s", 1, view(qs, length=1), 0.04)
    assert reject([late], "s", 1, view(qs, nonempty=1), 0.03, False) == late
    assert reject([late], "s", 2, view(qs, length=2), 0.03, True) == late
    assert reject([late], "s", 2, view(qs, length=2), 0.03, False) is None      # the sketch looks itself
    assert reject([late], "s", 0, view(qs, length=1), 0.03, True) == late       # in time, but sees old lengths
    assert reject([late], "s", 0, view(qs, length=0), 0.03, True) is None
    assert reject([late], "s", 1, view(qs, length=1), 0.05, True) is None
    assert reject([late], "other", 1, view(qs, length=1), 0.03, True) is None
    try:
        Floor.of("s", 1, view(qs, length=0), 0.04)
    except ValueError:
        return
    raise AssertionError("a late decision cannot see the present")


def test_sketches():
    xbar, peek = ((MODELS / f"{n}.buffy").read_text() for n in ("xbar_pipe_sketch", "peek_sketch"))
    assert blind(xbar, {"SWITCH": "coin == 1", **TIMED}, "ANY", "xbar")
    assert not blind(peek, {"FIRST": "coin == 1"}, "ANY", "link")
    w = answer(xbar, {"SWITCH": "other > 1", **TIMED}, "SWITCH", "xbar", ("ANY",))
    assert w == view(["v00", "v01", "v10", "v11"], length=0)
    assert answer(xbar, {"SWITCH": "burst > 1", **TIMED}, "SWITCH", "xbar", ("ANY",)) == view(["v00", "v10"], atleast2=0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn) and (len(sys.argv) == 1 or name in sys.argv[1:]):
            fn()
            print("ok", name, flush=True)
