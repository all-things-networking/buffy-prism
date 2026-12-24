"""Plants mistakes in a copy of contracts.py, one at a time, and runs the tests on it. Every mistake has to make a test
fail. Takes about a minute:

python tests/plant_contracts.py [PART OF A NAME]"""

import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "src/certsyn/contracts.py").read_text()
QUICK = ("test_long_windows_written_out", "test_common_source_written_out", "test_waits_written_out",
         "test_waits_with_a_common_source", "test_smaller_contracts_only", "test_interfaces",
         "test_join_is_the_rule_in_lean", "test_table_of_a_program", "test_links_written_out", "test_replacement",
         "test_programs_with_a_period", "test_streams_that_meet_again", "test_random_paths",
         "test_two_first_links_and_three_in_a_row")
MISTAKES = {
    # Programs
    "program: one phase only": ("for x in law], axis=0)", "for x in law[:1]], axis=0)"),
    "program: mean over the phases": ("tail = np.max([", "tail = np.mean(["),
    "program: smallest moment of the phases": ("max(x for x, _ in every)", "min(x for x, _ in every)"),
    # Sums of streams
    "join: always apart": ("_apart(out, c) if not out.sources & c.sources else _shared(out, c)", "_apart(out, c)"),
    "apart: slightly too small": ("np.convolve(p[row, :i], q[row, :j])", "np.convolve(p[row, :i], q[row, :j]) * 0.9999"),
    "shared: one packet off": ("x[i] + y[k + 1 - i])", "x[i] + y[np.minimum(k + 2 - i, len(y) - 1)])"),
    "shared: exponents add up to more than 1": ("need = 1 / (1 / t - 1 / u)", "need = 0.7 / (1 / t - 1 / u)"),
    "shared: no allowance for the exponents": ("more = 2e-12", "more = 0.0"),
    "copies: one module too few": ("power, left = None, c, count", "power, left = None, c, count - 1"),
    "copies: names without a number": ('f"{name}[{i}].{s}"', 'f"{name}.{s}{id(c)}"'),
    "copies: names that can meet": ('f"{name}[{i}].{s}"', 'f"{name}{i}.{s}"'),
    # Links
    "long: one step too far": ("y = x - spare - t *", "y = x - 2 * spare - t *"),
    "long: rounded spare": ("- 4 * EPS * (theta * rate + abs(m))", ""),
    "backlog: no long windows": (" + _long(c, rate, b + c.horizon * rate) + TINY", " + TINY"),
    "backlog: long windows one step late": ("_long(c, rate, b + c.horizon * rate)", "_long(c, rate, b + (c.horizon + 1) * rate)"),
    "backlog: last row dropped": ("n, b = np.arange(1, c.horizon + 1)", "n, b = np.arange(1, c.horizon)"),
    "backlog: one packet off": ("b[:, None] + n * rate", "b[:, None] + n * rate + 1"),
    "backlog: row of a shorter window": ("np.searchsorted(grid(c.horizon), n)\n", "np.searchsorted(grid(c.horizon), n, side='right') - 1\n"),
    "output: burst before the window ignored": ("for m in range(H - n + 1):", "for m in range(1):"),
    "output: last term dropped": ("for m in range(H - n + 1):", "for m in range(H - n):"),
    "output: long windows one step late": ("_long(c, r, k + (H - n) * r)", "_long(c, r, k + (H - n + 1) * r)"),
    "output: moments of the input": ("_up(x - np.log(-np.expm1(-_spare(t, r, m))) + 1e-12), m", "_up(x), m"),
    "output: row of a shorter window": ("rows = np.searchsorted(steps, np.arange(H + 1))", "rows = np.maximum(np.searchsorted(steps, np.arange(H + 1), side='right') - 1, 0)"),
    "output: slightly too small": ("tail = np.minimum(tail * (1 + (H + 4) * EPS), 1.0)", "tail = np.minimum(tail * 0.999, 1.0)"),
    "output: a slow link taken for a fast one": ("    if c.most <= rate:                                             # nothing", "    if c.most <= rate + 1:                                         # nothing"),
    "lost: one packet late": ("high[room + 1:room + 1 +", "high[room + 2:room + 2 +"),
    # The order of contracts
    "order: tables ignored": ("bool((a <= b).all()) and all(", "all("),
    "order: factor of the moments ignored": ("self.moments[t][0] <= x and ", ""),
    "order: missing moments accepted": ("t in self.moments and self.moments[t][0] <= x and self.moments[t][1] <= m", "t not in self.moments or self.moments[t][0] <= x and self.moments[t][1] <= m"),
    "order: horizon ignored": ("if self.horizon != other.horizon or not self.sources", "if len(self.tail) != len(other.tail) or not self.sources"),
    "order: sources ignored": ("if self.horizon != other.horizon or not self.sources <= other.sources:", "if self.horizon != other.horizon:"),
    "either: smaller table": ("return Contract(self.horizon, np.maximum(a, b)", "return Contract(self.horizon, np.minimum(a, b)"),
    "either: moments of the first": ("tuple(map(max, self.moments[t], other.moments[t]))", "self.moments[t]"),
    "either: sources of the first": ("np.maximum(a, b), moments, self.sources | other.sources)", "np.maximum(a, b), moments, self.sources)"),
    "either: horizon ignored": ("""        if self.horizon != other.horizon:
            raise ValueError("the contracts have different horizons")
""", ""),
    # Interfaces
    "interface: nothing lost": ("lost @ pi * (1 + 2 * len(pi) * EPS)", "lost @ pi * 0"),
    "interface: sends 5% more than it does": ("name, horizon), mean,", "name, horizon), 1.05 * mean,"),
    "interface order: packets sent the wrong way": ("self.sent >= other.sent", "self.sent <= other.sent"),
    "interface order: losses ignored": ("(self.lost <= other.lost).all() and ", ""),
    "interface order: losses of one flow only": ("(self.lost <= other.lost).all()", "self.lost[0] <= other.lost[0]"),
    "interface order: waits ignored": (" and (self.waits <= other.waits).all())", ")"),
    "interface either: more packets sent": ("min(self.sent, other.sent)", "max(self.sent, other.sent)"),
    "interface either: fewer lost": ("np.maximum(self.lost, other.lost)", "np.minimum(self.lost, other.lost)"),
    "interface either: waits of the first": ("np.maximum(self.waits, other.waits))", "self.waits)"),
    "interface loosened: more packets sent": ("max(self.sent - spare, self.sent / 2)", "self.sent + spare"),
    "interface loosened: below zero": ("max(self.sent - spare, self.sent / 2)", "self.sent - spare"),
    # Waits
    "waits: one step off": ("total[v] + here[x - v] for v", "total[v] + here[min(x - v + 1, len(w) - 1)] for v"),
    "waits: one packet less": ("for j in range(1, brought + 1)", "for j in range(1, brought)"),
    "waits: share per step": (" / (count * own.sent) * (1 + 1e-9)", " * (1 + 1e-9)"),
    "waits: wait at the module forgotten": ("total, w = own.waits,", "total, w = 0 * own.waits,"),
    "waits: other streams forgotten": ("stream = join(stream, *others)", "stream = join(stream)"),
    "waits: group limited by its own packets": ("rate if others else min(brought, rate)", "min(brought, rate)"),
    "waits: common source not seen": ("copies(own.sends, count, name), count", 'copies(own.sends, count, "own"), count'),
    "waits: unnamed module accepted": ("if any(own.sends.sources & c.sources for others, _ in path for c in others):", "if False:"),
    "waits: nothing sent accepted": ("if own.sent <= 0:", "if False:"),
}


def plant(item) -> tuple:
    name, (old, new) = item
    if SOURCE.count(old) != 1:
        return name, "CANNOT BE PLANTED"
    with tempfile.TemporaryDirectory() as d:
        for part in ("src", "tests"):
            shutil.copytree(ROOT / part, Path(d) / part, ignore=shutil.ignore_patterns("__pycache__"))
        (Path(d) / "src/certsyn/contracts.py").write_text(SOURCE.replace(old, new))
        for test in QUICK:
            r = subprocess.run([sys.executable, "tests/test_contracts.py", test], cwd=d, capture_output=True, text=True,
                               env=dict(os.environ, PYTHONPATH="src", VECLIB_MAXIMUM_THREADS="1"))
            if r.returncode:
                return name, f"found by {test} ({(r.stderr.strip().splitlines() or ['?'])[-1][:60]})"
    return name, "NOT FOUND"


if __name__ == "__main__":
    chosen = [m for m in MISTAKES.items() if len(sys.argv) < 2 or sys.argv[1] in m[0]]
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(plant, chosen))
    for name, how in found:
        print(f"{name}: {how}")
    missed = [name for name, how in found if not how.startswith("found")]
    print(f"{len(found) - len(missed)} of {len(found)} mistakes found")
    sys.exit(bool(missed))
