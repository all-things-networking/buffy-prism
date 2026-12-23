"""Tests of the search for schedulers that keep a deadline (experiments/certsyn/deadline_study.py). Needs BUFFYC
and a C compiler. python tests/test_deadline.py    One test: python tests/test_deadline.py NAME SEED"""

import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "certsyn")]

import deadline_study as study  # noqa: E402
from budget_study import any_scheduler  # noqa: E402

from certsyn import delay  # noqa: E402


def machines(seed: int, count: int, both: bool = False):
    """Programs that a few random changes make from the first ones of the search."""
    rng, first = random.Random(seed), [*study.rhythms(), *study.first_round()]
    for _ in range(count):
        p = study.tidy(rng.choice(first))
        for _ in range(4):
            p = study.change(p, rng, both)
        yield p


def test_the_chain_of_flow_0_alone(seed=0, count=5):
    """The hand-written chain that ranks the candidates gives the same loss and waits as the one from Buffy."""
    for p in machines(seed, count):
        k, (P, queue, sent, lost) = study.compiled(p), study.alone(p)
        assert abs(study.average(k.P, k.rewards["drops0"]) / 0.5 - lost) < 1e-6 * lost + 1e-12, p
        a = delay.switch(k.P, k.var("edge_ib0"), k.var("edge_sent"), 60)[0]
        b = delay.switch(P, queue, sent, 60)[0]
        assert np.allclose(a, b, rtol=1e-6, atol=1e-9), p
        print(f"  {len(p[0])} states of the register, {k.n} in all and {len(queue)} for flow 0 alone")


def test_programs_against_the_simulator(seed=0, count=3, seconds=4):
    """What Buffy's chain says about a program, and a simulator that runs the same table."""
    with tempfile.TemporaryDirectory() as d:
        exe = f"{d}/sim"
        subprocess.run(["cc", "-O3", "-o", exe, str(ROOT / "experiments/certsyn/deadline_sim.c")], check=True)
        for p in machines(100 + seed, count, both=True):
            k = study.compiled(p)
            wait = delay.switch(k.P, k.var("edge_ib0"), k.var("edge_sent"), 60)[0]
            c, _, waited = study.simulate((exe, p, 20, seconds, 1 + seed))
            true = 1 - waited.cumsum()[:61] / waited.sum()
            seen = true > 1e-3
            assert (abs(true[seen] / wait[seen] - 1) < 0.05).all(), p
            loss = study.average(k.P, k.rewards["drops1"]) / 0.35
            assert abs(c[4] / c[3] - loss) < 0.1 * loss + 1e-5, p


def test_the_least_deadline():
    """If only flow 0 counts, the best scheduler always lets it go first, and its waits are known."""
    P, queue, sent, lost = study.alone(study.KNOWN["flow 0 first"])
    wait = delay.switch(P, queue, sent, 20)[0]
    for w in (3, 8, 12):
        low, high = any_scheduler(1.0, 1.0, tol=1e-11, behind=w + 1)
        assert low <= (wait[w] + lost) * (1 + 1e-6) and high >= wait[w] * (1 - 1e-6), w
    w, weight, value = study.least()
    assert value > study.LOSS and any_scheduler(1.0, weight, behind=w + 1)[0] > study.LOSS
    print(f"  no scheduler can keep a deadline of {w} steps")


def test_programs_that_run_in_a_cycle_are_skipped():
    """The link proof refuses a program with a period, and the search goes on with the next one."""
    out = study.evaluate((((16, 19), (1, 0), (1, 0), study.SIZE + 1, study.SIZE + 1), {}, True))
    assert not out["at"] and "period" in out["refused"]
    print("  refused:", out["refused"])


if __name__ == "__main__":
    tests = {k: v for k, v in globals().items() if k.startswith("test_")}
    if len(sys.argv) > 1:
        tests[sys.argv[1]](*map(int, sys.argv[2:]))
    else:
        for name, test in tests.items():
            print(name, flush=True)
            test()
        print("all tests passed")
