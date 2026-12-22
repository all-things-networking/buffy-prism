"""Certificates in whole numbers, for the checker in lean/Certificate.lean.

The other modules check certificates in floating point, with a bound on the rounding error. Here
the chain is listed again by Storm with exact fractions, the certificate is rounded to whole
numbers, and a small program written in Lean checks it. Lean has verified a proof that whatever
this checker accepts is true: the program's long-run loss is at most the first number it prints,
and the loss of every program at least the second.

The compiler writes probabilities as decimals with 17 digits. `_fraction` turns each one back into
the fraction with a denominator up to a million that lies next to it, and refuses a number that
has none. A step of a Buffy program is several transitions here (arrivals and draws come one at a
time), which keeps the rows short.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .model import REPO_ROOT, compile_buffy

LEAN = REPO_ROOT / "lean"


def _fraction(x) -> Fraction:
    x = Fraction(str(x))
    y = x.limit_denominator(10**6)
    if abs(x - y) > abs(x) / 10**15:
        raise ValueError(f"{x} is not next to a simple fraction")
    return y


@dataclass
class Chain:
    """The moves of every state. All programs of a sketch have two, a finished program has one."""

    rows: list[list[tuple[Fraction, list[tuple[int, Fraction]]]]]    # state -> [(cost, next)]
    stage: np.ndarray                                               # which transition of the step
    stages: int


def _storm(text: str, consts: dict, reward: str):
    import stormpy
    with tempfile.TemporaryDirectory(prefix="certsyn-") as tmp:
        src = Path(tmp) / "program.buffy"
        src.write_text(text)
        jani = compile_buffy(src, consts, Path(tmp) / "program.jani", staged=True)
        names = [v["name"] for v in json.loads(jani.read_text())["variables"]
                 if not v.get("transient")]
        model, _ = stormpy.parse_jani_model(str(jani))
        opts = stormpy.BuilderOptions(True, True)
        opts.set_build_state_valuations()
        opts.set_build_all_reward_models()
        d = stormpy.build_sparse_exact_model_with_options(model, opts)
    seen: dict[str, Fraction] = {}

    def number(v) -> Fraction:
        s = str(v)
        if s not in seen:
            seen[s] = _fraction(s)
        return seen[s]
    rows = [[(e.column, number(e.value())) for e in d.transition_matrix.get_row(s)]
            for s in range(d.nr_states)]
    cost = [number(v) for v in d.reward_models["rew_" + reward].state_action_rewards]
    values = {}
    for v in names:
        var = model.expression_manager.get_variable(v)
        get = (d.state_valuations.get_boolean_values_states if var.has_boolean_type()
               else d.state_valuations.get_integer_values_states)
        values[v] = np.array(get(var), dtype=np.int64)
    return rows, cost, values


def _chain(rows, values) -> Chain:
    stage = values["stage"]
    c = Chain(rows, stage, int(stage.max()) + 1)
    for s, moves in enumerate(rows):
        for _, nxt in moves:
            if any(stage[j] != (stage[s] + 1) % c.stages for j, _ in nxt):
                raise ValueError("a step does not go through its stages in order")
    return c


def program(text: str, reward: str = "all") -> Chain:
    """The chain of a finished program."""
    rows, cost, values = _storm(text, {}, reward)
    return _chain([[(c, r)] for c, r in zip(cost, rows)], values)


def every_program(text: str, hole: str, reward: str = "all") -> Chain:
    """Both moves of every state, from a sketch whose decision is a coin with probability `hole`.
    The kernels for the hole at 1/2 and 3/4 determine those at 0 and 1, because the hole is the
    probability of one draw and is used nowhere else."""
    body = re.sub(r"//.*", "", text)
    used = re.findall(rf"\b{hole}\b", re.sub(rf"const\s+{hole}\s*=[^;]*;", "", body))
    if len(used) != 1 or not re.search(rf"~\s*bernoulli\(\s*{hole}\s*\)", body):
        raise ValueError(f"{hole} has to be the probability of one draw, and nothing else")
    (ra, ca, va), (rb, cb, vb) = (_storm(text, {hole: x}, reward) for x in (0.5, 0.75))
    if any((va[v] != vb[v]).any() for v in va):
        raise ValueError("the reachable states depend on the choice's probability")
    rows = []
    for a, b, x, y in zip(ra, rb, ca, cb):
        if a == b and x == y:
            rows.append([(x, a)])
            continue
        a, b = dict(a), dict(b)
        moves = []
        for w in (-2, 2):                              # value(1/2) + w * (value(3/4) - value(1/2))
            mix = {j: p + w * (b.get(j, 0) - p) for j, p in a.items()}
            moves.append((x + w * (y - x), [(j, p) for j, p in sorted(mix.items()) if p]))
        rows.append(moves)
    return _chain(rows, va)


def _values(c: Chain, per: Fraction, tol: float, best: bool) -> tuple[np.ndarray, float]:
    """F and the cost per step, by iteration in floating point. They need not be right."""
    first = np.cumsum([0] + [len(m) for m in c.rows])
    flat = [m for moves in c.rows for m in moves]
    size = np.array([len(n) for _, n in flat])
    A = sp.csr_matrix((np.array([float(p) for _, n in flat for _, p in n]),
                       np.array([j for _, n in flat for j, _ in n]),
                       np.concatenate([[0], size.cumsum()])), shape=(len(flat), len(c.rows)))
    cost = np.array([float(x / per) for x, _ in flat])
    at = np.repeat(c.stage, np.diff(first))
    order = [(np.flatnonzero(c.stage == s), np.flatnonzero(at == s)) for s in range(c.stages)]
    parts = [(x, A[m], cost[m], np.concatenate([[0], np.diff(first)[x].cumsum()[:-1]]))
             for x, m in order]
    F, g, start0 = np.zeros(len(c.rows)), 0.0, order[0][0]
    for _ in range(200_000):
        old = F[start0].copy()
        for x, B, b, start in reversed(parts):
            F[x] = np.minimum.reduceat(B @ F + b, start) - g / c.stages
        change = F[start0] - old
        low, high = change.min(), change.max()
        F[start0] = old
        if high - low < tol:
            break
        g += (low + high) / 2
        F[start0] += 0.7 * (change - (low + high) / 2)   # a full step can go round in circles
        F -= F[start0[0]]
    return F, g


def certificate(c: Chain, per: Fraction, upper: bool, bits: int = 34,
                tol: float = 1e-9) -> tuple[str, Fraction]:
    """The file for the checker, and the bound it holds: at most (upper) or at least that many
    lost packets per arriving packet, when `per` packets arrive per step."""
    F, _ = _values(c, per, tol, not upper)
    den = math.lcm(*{p.denominator for moves in c.rows for _, n in moves for _, p in n})
    unit = c.stages / per                              # so that a bound per transition is one per packet
    scale = math.lcm(*{(x * unit * den).denominator for moves in c.rows for x, _ in moves}) << bits
    f = [round(v * c.stages * scale) for v in F.tolist()]
    out, bound = [f"{den} {scale} {len(c.rows)}"], None
    for s, moves in enumerate(c.rows):
        line = [len(moves)]
        for x, n in moves:
            cost, w = int(x * unit * den * scale), [(j, int(p * den)) for j, p in n]
            line += [cost, len(w)] + [v for q in w for v in q]
            r = cost + sum(p * f[j] for j, p in w) - den * f[s]
            bound = r if bound is None else max(bound, r) if upper else min(bound, r)
        out.append(" ".join(map(str, line)))
    proof = [" ".join(map(str, f)), str(bound)]
    if upper:
        out += ["1", " ".join("0" * len(f)), *proof, "0"]
    else:
        out += ["0", "1", *proof]
    return "\n".join(out) + "\n", Fraction(bound, den * scale)


def checker(folder: Path) -> Path:
    """Verify the proof in lean/Certificate.lean and compile the checker into `folder`."""
    lean = shutil.which("lean") or str(Path.home() / ".elan" / "bin" / "lean")
    out = subprocess.run([lean, "-c", str(folder / "Certificate.c"), "Certificate.lean"],
                         cwd=LEAN, capture_output=True, text=True)
    said = out.stdout + out.stderr
    if out.returncode or "depends on axioms: [propext, Classical.choice, Quot.sound]" not in said:
        raise RuntimeError(f"Lean did not accept the proof:\n{said}")
    subprocess.run([str(Path(lean).with_name("leanc")), "-O3", "-o", str(folder / "certificate"),
                    str(folder / "Certificate.c")], cwd=LEAN, check=True, capture_output=True)
    return folder / "certificate"


def check(tool: Path, text: str) -> str:
    """What the checker prints about a certificate."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
        f.write(text)
        f.flush()
        return subprocess.run([str(tool), f.name], capture_output=True, text=True).stdout.strip()
