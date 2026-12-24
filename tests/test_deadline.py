"""Tests of the search for schedulers that keep a deadline (experiments/certsyn/deadline_study.py). Needs BUFFYC
and a C compiler. python tests/test_deadline.py    One test: python tests/test_deadline.py NAME SEED"""

import argparse
import json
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


def test_the_link_of_the_simulator(seed=0, seconds=3):
    """Three small switches on one link, with the exact answer from the chain of the whole network. The packets
    that the link loses are compared for a small buffer, and the time that packets spend there for a large one."""
    n, rate, program = 3, 2, ((1,), (0,), (0,), study.SIZE + 1, study.SIZE + 1, 2)
    P, queue, sent, lost0 = study.alone(program)
    P, m = P.toarray(), len(queue)
    joint = np.einsum("ax,by,cz->abcxyz", P, P, P).reshape(m**3, m**3)
    brings = (sent[:, None, None] + sent[None, :, None] + sent[None, None, :]).ravel()
    with tempfile.TemporaryDirectory() as d:
        exe = f"{d}/sim"
        subprocess.run(["cc", "-O3", "-o", exe, str(ROOT / "experiments/certsyn/deadline_sim.c")], check=True)
        for room in (1, 60):
            x = np.full((m**3, room + 1), 1 / m**3 / (room + 1))   # by the state of the switches and the queue
            for _ in range(3000):
                come, new, over = joint.T @ x, np.zeros_like(x), 0.0
                for q in range(room + 1):
                    left = np.maximum(q + brings - rate, 0)
                    over += float(come[:, q] @ np.maximum(left - room, 0))
                    np.add.at(new, (np.arange(m**3), np.minimum(left, room)), come[:, q])
                x = new
            args = [n, rate, room, seconds, 1 + seed, *program[3:], 1, 1, 0, 0]
            lines = subprocess.run([exe, *map(str, args)], check=True, capture_output=True, text=True).stdout.split("\n")
            c, took, waited = (np.array(line.split(), dtype=float) for line in lines[:3])
            assert abs(c[1] / c[0] / lost0 - 1) < 0.01
            share, exact = c[2] / c[0], over / (0.5 * n)
            assert abs(share - exact) < 0.02 * exact + 1e-7, (share, exact)
            if exact < 1e-9:                                       # Little's law, if no packet is lost at the link
                there = took @ np.arange(len(took)) / took.sum() - waited @ np.arange(len(waited)) / waited.sum()
                mean = float(x.sum(axis=0) @ np.arange(room + 1)) / (0.5 * n * (1 - lost0))
                assert abs(there / mean - 1) < 0.02, (there, mean)
                print(f"  a packet spends {there:.4f} steps at the link, exactly {mean:.4f}")
            else:
                print(f"  the link loses {share:.4%}, exactly {exact:.4%}")


ORDER = (1, 1, 19, 1, 15), (1, 2, 1, 4, 0), (0, 0, 3, 0, 0), study.SIZE + 1, study.SIZE + 1, study.SIZE


def test_a_proof_from_end_to_end(seconds=8):
    """The full proof for a program of the search, its estimate, and a simulation of the whole network."""
    r = study.prove((ORDER, 8))
    late, d = np.array(r["late"]), r["deadline"]
    assert late[d] <= study.LOSS < late[d - 1] and d - 1 < r["at"] <= d
    guess = study.evaluate((ORDER, {x: 0 for x in study.ROOMS if x != 8}, True))
    assert abs(guess["at"][8] - r["at"]) < 0.15 and abs(guess["lost"][8] / r["lost"] - 1) < 0.06
    with tempfile.TemporaryDirectory() as folder:
        exe = f"{folder}/sim"
        subprocess.run(["cc", "-O3", "-o", exe, str(ROOT / "experiments/certsyn/deadline_sim.c")], check=True)
        c, took, _ = study.simulate((exe, ORDER, 8, seconds, 3))
    bad = (c[1] + c[2] + took.sum() - took.cumsum())[:len(late)] / c[0]
    seen = bad > 2e-5
    assert (bad[seen] <= late[seen] * 1.02).all() and (bad[seen] * 5 >= late[seen]).all()
    print(f"  proved for {d} steps, estimate {guess['at'][8]:.3f} for {r['at']:.3f}, "
          f"bound at most {(late[seen] / bad[seen]).max():.1f} times the simulated share")


def test_the_estimate_of_a_program_that_reads_both_queues(room=40):
    """The second estimate uses the chain with both queues. The first alone would be too low."""
    p = (1,), (0,), (0,), study.SIZE, 7, 15
    r, others = study.prove((p, room)), {x: 0 for x in study.ROOMS if x != room}
    guess = study.evaluate((p, others, True))["at"][room]
    P, queue, sent, lost = study.alone(p)
    first = study.deadlines(P, queue, sent, lost, others, True)["at"][room]
    assert abs(guess - r["at"]) < 0.05 < r["at"] - first
    print(f"  proved {r['at']:.3f}, estimate {guess:.3f}, without flow 1 {first:.3f}")


def test_a_program_that_flow_1_changes_for_good(room=40):
    """Without flow 1, this program sends two packets at a time and pauses. Once flow 1 is in the way in state 4, the
    register stays in state 5, and flow 0 goes first from then on. The estimate has to be for that."""
    others = {x: 0 for x in study.ROOMS if x != room}
    p = (36, 2, 20, 10, 1, 1), (0, 2, 0, 0, 1, 5), (1, 1, 3, 4, 5, 5), study.SIZE, 7, study.SIZE
    a, b = (study.evaluate((x, others, True))["at"][room] for x in (p, ((1,), (0,), (0,), study.SIZE, 7, study.SIZE)))
    first = study.deadlines(*study.alone(p), others, True, study.pair(p)[:4])["at"][room]
    assert abs(a - b) < 0.01 and first < a - 1
    print(f"  {a:.3f} steps, as for flow 0 first with {b:.3f}, and {first:.3f} if flow 1 is left out")


def test_flow_1_has_a_limit_too():
    """Flow 0 first is the best program for flow 0, but flow 1 then loses too much."""
    p = study.KNOWN["flow 0 first"]
    quick, full = study.evaluate((p, {}, True)), study.prove((p, 50))
    for r in (quick, full):
        assert r["loss"][0] < study.LOSS < r["loss"][1] < 10 * study.LOSS, r["loss"]
    assert not quick["at"] and full["at"] is None and full["deadline"] is None
    print(f"  flow 1 loses {full['loss'][1]:.2e}")


def test_the_results_name_the_best_program():
    """`finish` with made-up proofs: it keeps the best program for a room, and those that drop by choice apart."""
    never, size = study.SIZE + 1, study.SIZE
    programs = {((k,), (0,), (0,), never, never, keep): at for k, keep, at in
                ((1, size, 20.5), (2, size, 19.5), (3, size, 21.5), (1, 15, 19.25), (2, 15, 20.25), (3, 15, 18.75))}
    old = study.OUT, study.RESULTS, study.WRITTEN
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "log.jsonl"
        proofs = [(p, 12, at) for p, at in programs.items()]
        proofs += [(study.KNOWN[n], r, 50.5) for n in ("for the backlog", "for the loss") for r in (3, 4, 6)]
        log.with_suffix(".proofs.jsonl").write_text("".join(json.dumps(
            {"program": p, "room": r, "loss": [0, 0], "at": at, "deadline": int(at) + 1, "lost": 0,
             "late": [1.0] * (study.MOST + 1)}) + "\n" for p, r, at in proofs))
        try:
            study.OUT, study.RESULTS, study.WRITTEN = Path(d) / "out.json", Path(d), (12,)
            study.finish(argparse.Namespace(log=str(log), top=3, jobs=2, simulate=0.02),
                         [{"program": p, "at": {"12": at}} for p, at in programs.items()])
            out = json.loads(study.OUT.read_text())
            written = (Path(d) / "edge_deadline_12.buffy").read_text()
        finally:
            study.OUT, study.RESULTS, study.WRITTEN = old
    assert out["rooms"]["12"]["at"] == 19.5 and out["with drops"]["12"]["at"] == 18.75
    assert (out["tried"], out["tried with drops"]) == (6, 3) and "(backlog-p(ib0) >= 2)" in written


def test_the_changes_of_the_search(count=4000):
    """Random changes give programs that `tidy` leaves alone, and they add states often enough."""
    rng = random.Random(7)
    for p in (((1,), (0,), (0,), study.SIZE, 7, study.SIZE), ORDER):
        new = [study.change(p, rng) for _ in range(count)]
        assert all(study.tidy(q) == q and len(q[0]) <= 8 and q[5] == study.SIZE for q in new)
        grew = sum(len(q[0]) > len(p[0]) for q in new)
        assert grew > 0.05 * count, grew
        print(f"  {grew} of {count} changes add a state")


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
    p = (16, 19), (1, 0), (1, 0), study.SIZE + 1, study.SIZE + 1, study.SIZE
    assert not study.evaluate((p, {}, True))["at"]
    out = study.deadlines(*study.alone(p), {}, True)
    assert not out["at"] and "period" in out["refused"]
    print("  refused:", out["refused"])
    # Flow 0 alone has one stationary distribution here, and the program with both queues has two.
    out = study.evaluate((((12, 1, 1, 1, 5), (1, 2, 0, 3, 4), (0, 3, 4, 3, 4), 39, study.SIZE + 1, study.SIZE), {}, True))
    assert not out["at"] and "several sets" in out["refused"]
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
