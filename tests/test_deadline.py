"""Tests of the search for schedulers that keep a deadline (experiments/certsyn/deadline_study.py). Needs BUFFYC
and a C compiler. python tests/test_deadline.py    One test: python tests/test_deadline.py NAME SEED"""

import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "certsyn")]

import deadline_study as study  # noqa: E402
from budget_study import any_scheduler  # noqa: E402

from certsyn import delay  # noqa: E402


def machines(seed: int, count: int, both: bool = False):
    """Programs that a few random changes make from the first ones of the search. Some drop packets by choice, and
    with `both`, some let flow 1 go first at times."""
    rng, first = random.Random(seed), [*study.rhythms(), *study.first_round()]
    for i in range(count):
        p = study.tidy(rng.choice(first))
        for _ in range(4):
            p = study.change(p, rng, drop=True)
        *table, g, h, keep = p
        if i % 2:
            keep = rng.randrange(6, 20)
        if both and i % 3:
            g, h = rng.randrange(1, study.SIZE + 1), rng.randrange(2, 20)
        yield study.tidy((*table, *((g, h) if both else (study.SIZE + 1,) * 2), keep))


def test_merged_states_change_nothing(count=5000, steps=80):
    """`tidy` merges states that act alike. The smaller program takes the same decisions."""
    rng, smaller = random.Random(5), 0
    for _ in range(count):
        n = rng.randrange(1, 9)
        p = (tuple(rng.choice((1, 1, 5, 12)) for _ in range(n)), *(tuple(rng.randrange(n) for _ in range(n)) for _ in "ab"),
             study.SIZE + 1, study.SIZE + 1, study.SIZE)
        q, queue = study.tidy(p), [rng.randrange(20) for _ in range(steps)]
        done = []
        for t, sent, held, *_ in (p, q):
            s, goes = 0, []
            for x in queue:
                goes.append(x >= t[s])
                s = (sent if goes[-1] else held)[s]
            done.append(goes)
        assert done[0] == done[1] and study.tidy(q) == q, p
        smaller += len(q[0]) < n
    print(f"  {smaller} of {count} random programs became smaller")


def test_the_chain_of_flow_0_alone(seed=0, count=5):
    """The hand-written chain that ranks the candidates gives the same loss and waits as the one from Buffy."""
    for p in machines(seed, count):
        k, (P, queue, sent, lost) = study.compiled(p), study.alone(p)
        assert abs(study.average(k.P, k.rewards["drops0"]) / 0.5 - lost) < 1e-6 * lost + 1e-12, p
        a = delay.switch(k.P, k.var("edge_ib0"), k.var("edge_sent"), 60)[0]
        b = delay.switch(P, queue, sent, 60)[0]
        assert np.allclose(a, b, rtol=1e-6, atol=1e-9), p
        print(f"  {len(p[0])} states of the register, {k.n} in all and {len(queue)} for flow 0 alone")


def waits(P, queue, sent):
    """The bounds of `delay.switch`, or why it refuses the chain. A program that drops every packet before flow 0 may
    go never sends, for example."""
    try:
        return delay.switch(P, queue, sent, 60)[0]
    except ValueError as problem:
        return str(problem)


def test_the_chain_of_both_flows(seed=0, count=6):
    """The hand-written chain with both queues gives the same losses and waits as the one from Buffy."""
    for p in machines(50 + seed, count, both=True):
        k, (P, queue, sent, *lost) = study.compiled(p), study.pair(p)
        for r, a, x in zip(("drops0", "drops1"), (0.5, 0.35), lost):
            assert abs(study.average(k.P, k.rewards[r]) / a - x) < 1e-5 * x + 1e-12, p
        a, b = waits(k.P, k.var("edge_ib0"), k.var("edge_sent")), waits(P, queue, sent)
        assert a == b if isinstance(a, str) else np.allclose(a, b, rtol=1e-6, atol=1e-7), p
        print(f"  {k.n} states in all, {lost[0]:.1e} and {lost[1]:.1e} lost, keeps {p[5]}, {study.condition(p)}")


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
            for r, a, x in (("drops0", 0.5, c[1] / c[0]), ("drops1", 0.35, c[4] / c[3])):
                loss = study.average(k.P, k.rewards[r]) / a
                assert abs(x - loss) < 0.1 * loss + 1e-5, p


def test_the_least_deadline():
    """If only flow 0 counts, the best scheduler always lets it go first, and its waits are known."""
    P, queue, sent, lost = study.alone(study.KNOWN["flow 0 first"])
    wait = delay.switch(P, queue, sent, 20)[0]
    for w in (3, 8, 12):
        low, high = any_scheduler(1.0, 1.0, tol=1e-11, behind=w + 1)
        assert low <= (wait[w] + lost) * (1 + 1e-6) and high >= wait[w] * (1 - 1e-6), w
    for in_order, text in ((True, "that sends each flow in order and drops nothing by choice"), (False, "of any kind")):
        w, weight, value = study.least(in_order)
        assert value > study.LOSS
        print(f"  no scheduler {text} can keep a deadline of {w} steps")


def test_dropping_by_choice_helps():
    """A scheduler that drops the packets of flow 0 that come too late anyway keeps a deadline that is
    impossible in order, and stays above the limit for all schedulers. The chain is written here."""
    w, places = 12, 13
    law0, law1 = ({0: .9, 1: .1}, {0: .4, 1: .3, 2: .3}), {0: .65, 1: .35}
    index, todo, edges, lost = {(0, 0, 0, 0): 0}, [(0, 0, 0, 0)], [], []
    while todo:
        x = todo.pop()
        for on in (0, 1):
            for a, p in law0[on].items():
                for b, q in law1.items():
                    q0, q1, r = min(x[1] + a, places), min(x[2] + b, study.SIZE), p * q * (.8 if on == x[0] else .2)
                    first = int(q0 > 0 and (q1 < study.SIZE or q0 >= 8))
                    y = on, q0 - first, q1 - (1 - first) * (q1 > 0), first
                    if y not in index:
                        index[y] = len(index)
                        todo.append(y)
                    edges.append((index[x], index[y], r))
                    lost.append((index[x], r * (x[1] + a - q0), r * (x[2] + b - q1)))
    i, j, v = zip(*edges)
    P, states = sp.csr_matrix((v, (i, j)), shape=(len(index),) * 2), np.array(list(index))
    x = np.full(len(index), 1 / len(index))
    for _ in range(5000):
        x = P.T @ x
    lost0, lost1 = (sum(x[k[0]] * k[c] for k in lost) / mean for c, mean in ((1, 0.5), (2, 0.35)))
    wait = delay.switch(P, states[:, 1], states[:, 3], w)[0]
    bad = lost0 + (1 - lost0) * wait[w]
    same, queue, sent, *loss = study.pair(((1,), (0,), (0,), study.SIZE, 8, places))      # as the search sees it
    assert np.allclose(loss, (lost0, lost1), rtol=1e-6)
    assert np.allclose(delay.switch(same, queue, sent, w)[0], wait, rtol=1e-6)
    assert max(bad, lost1) < study.LOSS and study.least(True)[0] >= w
    for weight in (.5, .8, .95, 1.0):
        assert any_scheduler(1.0, weight, tol=1e-10, places=w + 1)[0] <= weight * bad + (1 - weight) * lost1 + 1e-12
    print(f"  {bad:.2e} of flow 0 lost or later than {w} steps, {lost1:.2e} of flow 1 lost")


def test_programs_that_run_in_a_cycle_are_skipped():
    """The link proof refuses a program with a period, and the search goes on with the next one."""
    out = study.evaluate((((16, 19), (1, 0), (1, 0), study.SIZE + 1, study.SIZE + 1, study.SIZE), {}, True))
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
