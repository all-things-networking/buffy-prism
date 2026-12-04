"""Buffy program -> explicit one-step kernel.

The Buffy compiler (`buffyc-mc`) emits JANI in the sync layout, where one JANI transition is one
Buffy time step. Storm (stormpy) builds the reachable DTMC from it. We keep the transition matrix,
the integer valuation of every state variable, and the expected per-step value of every declared
Buffy `reward` (earned by the time step, so it is a state-action reward of the DTMC).

Holes are Buffy constants: each candidate value is passed with `-D NAME=value`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[2]


def find_compiler() -> Path:
    """Locate buffyc-mc: $BUFFYC, the submodule build, or the PATH."""
    candidates = []
    if os.environ.get("BUFFYC"):
        candidates.append(Path(os.environ["BUFFYC"]))
    candidates.append(REPO_ROOT / "buffy" / "build" / "buffyc-mc")
    which = shutil.which("buffyc-mc")
    if which:
        candidates.append(Path(which))
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError(
        "buffyc-mc not found: build the buffy submodule (buffy/build/buffyc-mc) "
        "or set BUFFYC to the compiler binary"
    )


@dataclass
class Kernel:
    """A finite DTMC with one transition per Buffy time step."""

    name: str
    P: sp.csr_matrix                      # n x n, row-stochastic
    vars: dict[str, np.ndarray]           # state variable -> int value per state
    ranges: dict[str, tuple[int, int]]    # declared range of each state variable
    rewards: dict[str, np.ndarray]        # Buffy reward -> expected value of the step from each state
    initial: int
    consts: dict[str, object] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.P.shape[0]

    def var(self, name: str) -> np.ndarray:
        if name in self.vars:
            return self.vars[name]
        dotted = name.replace(".", "_")
        if dotted in self.vars:
            return self.vars[dotted]
        raise KeyError(f"no state variable {name!r}; have {sorted(self.vars)}")

    def cap(self, name: str) -> int:
        key = name if name in self.ranges else name.replace(".", "_")
        return self.ranges[key][1]


def compile_buffy(src: Path, consts: dict | None, out: Path) -> Path:
    cmd = [str(find_compiler()), str(src), "--target", "jani", "-o", str(out)]
    for k, v in (consts or {}).items():
        cmd += ["-D", f"{k}={v}"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"buffyc-mc failed on {src}:\n{res.stderr}")
    return out


def load_jani(path: Path, consts: dict | None = None) -> Kernel:
    import stormpy  # imported here so that the rest of the package works without Storm

    doc = json.loads(Path(path).read_text())
    if doc.get("type") != "dtmc":
        raise ValueError(f"{path}: certsyn needs a DTMC (no nondet sources); got {doc.get('type')}")
    state_vars = {}
    for v in doc["variables"]:
        if v.get("transient"):
            continue
        t = v["type"]
        if isinstance(t, dict) and t.get("kind") == "bounded":
            state_vars[v["name"]] = (int(t["lower-bound"]), int(t["upper-bound"]))
        elif t == "bool":
            state_vars[v["name"]] = (0, 1)
    rewards_declared = [v["name"][len("rew_"):] for v in doc["variables"]
                        if v.get("transient") and v["name"].startswith("rew_")
                        and "reward" in v.get("comment", "")]

    model, _ = stormpy.parse_jani_model(str(path))
    opts = stormpy.BuilderOptions(True, True)
    opts.set_build_state_valuations()
    opts.set_build_all_reward_models()
    dtmc = stormpy.build_sparse_model_with_options(model, opts)

    n = dtmc.nr_states
    tm = dtmc.transition_matrix
    rows, cols, vals = [], [], []
    for s in range(n):
        for e in tm.get_row(s):
            rows.append(s)
            cols.append(e.column)
            vals.append(e.value())
    P = sp.csr_matrix((np.array(vals), (np.array(rows), np.array(cols))), shape=(n, n))

    sv = dtmc.state_valuations
    manager = model.expression_manager
    values = {}
    for name in state_vars:
        var = manager.get_variable(name)
        if var.has_boolean_type():
            values[name] = np.array(sv.get_boolean_values_states(var), dtype=np.int64)
        else:
            values[name] = np.array(sv.get_integer_values_states(var), dtype=np.int64)

    rewards = {}
    for r in rewards_declared:
        key = f"rew_{r}"
        if key not in dtmc.reward_models:
            continue
        rm = dtmc.reward_models[key]
        if rm.has_state_action_rewards:
            vec = np.array(rm.state_action_rewards, dtype=float)
        elif rm.has_state_rewards:
            vec = np.array(rm.state_rewards, dtype=float)
        else:
            raise ValueError(f"reward {r}: transition rewards are not supported")
        rewards[r] = vec

    initial = int(list(dtmc.initial_states)[0])
    return Kernel(name=Path(path).stem, P=P, vars=values, ranges=state_vars,
                  rewards=rewards, initial=initial, consts=dict(consts or {}))


def build(src: str | Path, consts: dict | None = None, workdir: Path | None = None) -> Kernel:
    """Compile a Buffy program with the given constants and build its kernel. The JANI file
    is kept in `workdir` if one is given, else written to a temporary folder and removed."""
    src = Path(src)
    tmp = Path(workdir or tempfile.mkdtemp(prefix="certsyn-"))
    tmp.mkdir(parents=True, exist_ok=True)
    tag = "_".join(f"{k}{v}" for k, v in sorted((consts or {}).items())) or "base"
    try:
        jani = compile_buffy(src, consts, tmp / f"{src.stem}_{tag}.jani")
        k = load_jani(jani, consts)
    finally:
        if workdir is None:
            shutil.rmtree(tmp, ignore_errors=True)
    k.name = src.stem
    return k
