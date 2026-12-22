"""Write the admission rule of a shared-buffer switch, guided by the best possible choices.

    python experiments/certsyn/admission_study.py [--sizes 18 24 30] [--hardware switch queues]

For each buffer size: a proved lower bound on port 0's loss over every admission rule that keeps
ports 1 and 2 within their limits, the rules switches use with their best settings, and the best
rule found with one and with two comparisons per port. The best rule is compiled by Buffy, and
its three losses are proved again on the chain that Buffy builds.
"""

import argparse
import ast
import itertools
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from certsyn.certify import verify
from certsyn.guide import _cond, _truth, propose, simplify
from certsyn.model import build
from certsyn.shared import PORTS, Shared, Traffic
from certsyn.sketch import _python, comparisons, fill, set_constants
from certsyn.synth import Spec

HERE = Path(__file__).resolve().parent
SPEC = HERE / "admission_sketch.toml"
RESULTS = HERE / "results"
ALPHAS = (0.25, 0.5, 1, 2, 4, 8, 16)


def say(s=""):
    print(s, flush=True)


class Problem:
    """One buffer size: the model, the limits, and the prices of the limits."""

    def __init__(self, spec, M: int, traffic: Traffic | None = None):
        self.model, self.M = Shared(M, traffic), M
        self.rates = self.model.rates
        self.limit = np.array([np.inf, spec.require["loss1"], spec.require["loss2"]])

    def price(self, mu) -> np.ndarray:
        """Cost per lost packet when a unit of loss at ports 1 and 2 costs mu."""
        return np.array([1.0, *mu]) / self.rates

    def values(self, mu, V=None, tol=1e-5):
        """For prices mu: a lower bound on port 0's loss for every rule within the limits, V,
        and how much worse admitting is than dropping, for every kind of decision."""
        cost, A = self.price(mu), {}
        lo, _, V = self.model.solve(cost, None, V, tol)
        self.model.step(V, cost, None, lambda f, i, j, a: A.__setitem__((f, i, j), a))
        return lo - float(np.dot(mu, self.limit[1:])), V, A

    def run(self, pick):
        """A rule's losses per arriving packet, and how often each decision comes up."""
        _, lost, N = self.model.frequencies(pick)
        return lost / self.rates, N

    def slopes(self, pick, N) -> np.ndarray:
        """How the three losses change, to first order, when the rule admits rather than drops:
        an array (loss, port, lengths), from the rule's own long-run values."""
        W = np.zeros((PORTS, PORTS, self.model.n))
        for c in range(PORTS):
            cost, A = np.eye(PORTS)[c] / self.rates, {}
            _, _, V = self.model.solve(cost, pick, tol=1e-6)
            self.model.step(V, cost, pick, lambda f, i, j, a: A.__setitem__((f, i, j), a))
            for (f, i, j), d in N.items():
                W[c, i] += d * A[f, i, j]
        return W

    def prove(self, pick) -> list[float]:
        """Proved upper bounds on the three losses."""
        return [float(self.model.solve(np.eye(PORTS)[i] / self.rates, pick, tol=1e-7)[1])
                for i in range(PORTS)]


def bound(p: Problem, log, rounds: int = 40, tol: float = 1e-4):
    """Maximise the bound over the prices mu with cutting planes. Each solution gives the bound
    and its slope, the losses of the best choices."""
    cuts, best, V = [], (-np.inf, None), None
    mu = np.array([1.0, 1.0])
    for r in range(rounds):
        b, V, _ = p.values(mu, V)
        if b > best[0]:
            best = (b, mu.copy())
        # The slope, by a small step in each price (the bound is concave in mu).
        h = 1e-4 * np.maximum(mu, 1e-2)
        slope = []
        for j in range(2):
            up = mu + h * (np.arange(2) == j)
            slope.append((p.values(up, V, 1e-7)[0] - p.values(mu, V, 1e-7)[0]) / h[j])
        cuts.append((b, mu.copy(), np.array(slope)))
        # max z  s.t.  z <= b_k + slope_k (mu - mu_k), 0 <= mu <= 50
        A = [[1.0, *(-s)] for _, _, s in cuts]
        rhs = [b - s @ m for b, m, s in cuts]
        res = linprog([-1.0, 0, 0], A_ub=A, b_ub=rhs, bounds=[(None, 10), (0, 50), (0, 50)])
        if -res.fun - best[0] < tol:
            break
        mu = 0.5 * best[1] + 0.5 * res.x[1:] if r % 3 else res.x[1:]
    log(f"  no rule within the limits loses less than {best[0]:.5f} at port 0 "
        f"(prices {best[1].round(3)}, {r + 1} rounds)")
    return best


def known_rules(p: Problem, log, pool) -> dict:
    """The rules switches use, each with its best setting within the limits."""
    x, s, M = p.model.x, p.model.total, p.M
    kinds = {
        "complete sharing": {(): lambda i: s < M},
        "static partitioning": {(): lambda i: PORTS * x[i] < M},
        "Dynamic Thresholds, one alpha":
            {(a,) * PORTS: (lambda i, a=a: x[i] < a * (M - s)) for a in ALPHAS},
        "Dynamic Thresholds, alpha per port":
            {al: (lambda i, al=al: x[i] < al[i] * (M - s))
             for al in itertools.product(ALPHAS, repeat=PORTS)}}
    out = {}
    for name, rules in kinds.items():
        got = pool.map(lambda z: (p.run([z[1](i) for i in range(PORTS)])[0], z[0]), rules.items())
        good = [(x[0], x, al) for x, al in got if (x <= p.limit).all()]
        if good:
            _, losses, al = min(good, key=lambda z: z[0])
            out[name] = {"alpha": al, "losses": losses.tolist(),
                         "pick": [rules[al](i) for i in range(PORTS)]}
            log(f"  {name} {al or ''}: loses {losses[0]:.5f} at port 0")
        else:
            out[name] = None
            log(f"  {name}: not within the limits ({len(rules)} settings)")
    return out


def search(p: Problem, spec, hardware: str, best, log, pool, starts=(), rounds: int = 16,
           each: int = 6, keep: int = 300, patience: int = 4, seconds: float = 600.0) -> dict:
    """The search of guide.py for a rule with limits and one condition per port. The score of a
    rule is the sum of its ports' scores, so each port's candidates are ranked on their own. The
    limits have prices, and a rule must also be within them. `starts` are rules to improve: a
    tree per port, with an array over the lengths for every comparison."""
    t0, mdl, depth = time.time(), p.model, spec.gaps["ADMIT"]["depth"]
    cells = np.flatnonzero(mdl.room)

    def names(i):
        return {"own": mdl.x[i], "s": mdl.total, "M": p.M, "min": np.minimum, "max": np.maximum,
                **{f"q{j}": mdl.x[j] for j in range(PORTS)}}

    def holds(cond, i):
        v = eval(_python(cond.code), {"__builtins__": {}}, names(i))   # from declared symbols
        return np.broadcast_to(np.asarray(v, dtype=bool), mdl.n)
    every, atoms, F = comparisons(spec, "ADMIT", hardware), [], []
    for i in range(PORTS):
        f = np.stack([holds(a, i)[cells] for a in every])
        _, first = np.unique(f, axis=0, return_index=True)
        first = [j for j in sorted(first) if f[j].any()]
        atoms.append([every[j] for j in first])
        F.append(f[first].astype(np.float32))
    log(f"  {hardware}: {[len(a) for a in atoms]} comparisons per port, {len(cells)} cases")

    def rule(ts):
        out = []
        for t, f in zip(ts, F):
            y = np.zeros(mdl.n, dtype=bool)
            y[cells] = _truth(t, f) > 0
            out.append(y)
        return out

    def code(ts):
        c = [_cond(t, a).code for t, a in zip(ts, atoms)]
        return f"i == 0 ? ({c[0]}) : (i == 1 ? ({c[1]}) : ({c[2]}))"

    def score(N, A):
        w = [np.zeros(mdl.n) for _ in range(PORTS)]
        for (f, i, j), d in N.items():
            w[i] += d * A[f, i, j]
        return [x[cells] for x in w]

    # The prices of the bound, and prices that follow the candidates: a limit they break gets
    # dearer, one they keep easily gets cheaper.
    fixed, follow = p.values(best[1])[2], [best[1] * 1.15, best[1] * 1.5]
    first = [mdl.x[i] < 2 * (p.M - mdl.total) for i in range(PORTS)]
    mix, tops, rows, seen, scored, stale, trace = [p.run(first)[1]], {}, 0, set(), 0, 0, []

    def within(losses):
        return bool((losses <= p.limit * (1 - 1e-5)).all())

    def admit(ts, losses, N):
        """Keep the rule if it is the best one of its size within the limits."""
        n = max(_cond(t, a).comparisons for t, a in zip(ts, atoms))
        if within(losses):
            for d in range(n, depth + 1):
                if d not in tops or losses[0] < tops[d]["losses"][0]:
                    tops[d] = {"rule": ts, "losses": losses, "N": N}

    def mark(ts):
        return b"".join((_truth(t, f) > 0).tobytes() for t, f in zip(ts, F))

    def spell(t, i):
        """The tree with the comparisons as arrays over all lengths."""
        return ((t[0], spell(t[1], i), spell(t[2], i)) if isinstance(t, tuple)
                else holds(atoms[i][t], i))

    def improve(d, now, most=40, many=24):
        """Improve a rule of size d within the limits. Its own values predict, to first order,
        all three losses of every rule. For a range of prices take the best condition of each
        port, keep the combinations predicted to be within the limits, and evaluate the most
        promising ones."""
        nonlocal rows, scored
        grid = [best[1] * [a, b] for a in np.geomspace(0.05, 20, 11)
                for b in np.geomspace(0.05, 20, 11)]
        for _ in range(most):
            pick, options = rule(now["rule"]), []
            W = p.slopes(pick, now["N"])[:, :, cells].astype(np.float32)
            for i, f in enumerate(F):
                w, k = W[:, i], len(f)
                base = pick[i][cells].astype(np.float32)
                one = np.stack([f @ x for x in w])
                gain = [one]
                if d > 1:
                    both = np.stack([(f * x) @ f.T for x in w])
                    gain += [both.reshape(PORTS, -1),
                             (one[:, :, None] + one[:, None, :] - both).reshape(PORTS, -1)]
                gain = np.concatenate(gain, axis=1) - (w @ base)[:, None]
                scored += gain.shape[1]

                def tree(j, k=k):
                    if j < k:
                        return int(j)
                    op, j = divmod(j - k, k * k)
                    return ("&&", "||")[op], int(j // k), int(j % k)
                ids = {int(np.argmin(gain[0] + mu @ gain[1:])) for mu in grid}
                options.append([(gain[:, j], simplify(tree(j), f)) for j in ids])
            guess = []
            for c in itertools.product(*([*o, (np.zeros(PORTS), t)]
                                         for o, t in zip(options, now["rule"]))):
                x = now["losses"] + sum(z[0] for z in c)
                over = max(0.0, float((x / p.limit)[1:].max()) - 1)
                guess.append((x[0] + 2 * over, tuple(t for _, t in c)))
            batch = []
            for _, ts in sorted(guess, key=lambda z: z[0]):
                if len(batch) < many and (m := mark(ts)) not in seen:
                    seen.add(m)
                    batch.append(ts)
            had = now["losses"][0]
            for ts, (losses, N) in zip(batch, pool.map(lambda ts: p.run(rule(ts)), batch)):
                rows += 1
                admit(ts, losses, N)
                if within(losses) and losses[0] < now["losses"][0]:
                    now = {"rule": ts, "losses": losses, "N": N}
            if now["losses"][0] >= had * (1 - 1e-5):
                break

    def relabel(t, f):
        """The tree with this hardware's comparisons, or None if it lacks one of them."""
        if isinstance(t, tuple):
            a, b = relabel(t[1], f), relabel(t[2], f)
            return None if a is None or b is None else (t[0], a, b)
        same = np.flatnonzero(((f > 0) == t[cells]).all(axis=1))
        return int(same[0]) if len(same) else None

    for start in starts:
        ts = tuple(relabel(t, f) for t, f in zip(start, F))
        if None in ts or mark(ts) in seen:
            continue
        seen.add(mark(ts))
        losses, N = p.run(rule(ts))
        rows += 1
        if within(losses):
            admit(ts, losses, N)
            for d in range(max(_cond(t, a).comparisons for t, a in zip(ts, atoms)), depth + 1):
                improve(d, {"rule": ts, "losses": losses, "N": N})
    for r in range(rounds):
        batch, before = [], {n: z["losses"][0] for n, z in tops.items()}
        some = mix[:1] + mix[-8:]
        mean = {k: sum(N.get(k, 0) for N in some) / len(some) for k in some[0]}
        for which, A in enumerate([fixed, *(p.values(mu)[2] for mu in follow)]):
            jobs = [(mean, range(1, depth + 1))] + [(z["N"], [n]) for n, z in tops.items()]
            for N, sizes in jobs:
                per_port = []
                for w, f in zip(score(N, A), F):
                    total = np.abs(w).sum()
                    got, n = propose(w, f, depth, keep, 6)
                    per_port.append({d: [(x * total, t) for x, t in got[d]] for d in got})
                    scored += n
                for d in sizes:
                    mine = [sorted((z for e in range(1, d + 1) for z in g[e]),
                                   key=lambda z: z[0])[:5] for g in per_port]
                    combos = sorted(itertools.product(*mine), key=lambda c: sum(z[0] for z in c))
                    taken = 0
                    for c in combos:
                        ts = tuple(t for _, t in c)
                        if (m := mark(ts)) not in seen and taken < max(1, each // 2):
                            seen.add(m)
                            taken += 1
                            batch.append((which, ts))
        said, good = {}, []
        for (which, ts), (losses, N) in zip(batch, pool.map(lambda z: p.run(rule(z[1])), batch)):
            rows += 1
            said.setdefault(which, []).append(losses)
            if (losses <= 1.2 * p.limit).all():
                mix.append(N)
            admit(ts, losses, N)
            if within(losses):
                good.append({"rule": ts, "losses": losses, "N": N})
        for j, mu in enumerate(follow):
            if got := said.get(j + 1):
                cost = [x @ [1.0, *mu] for x in got]
                x = np.median([got[k] for k in np.argsort(cost)[:4]], axis=0)
                follow[j] = mu * np.clip((x / p.limit)[1:], 0.7, 1.6)
        good.sort(key=lambda z: z["losses"][0])
        for d in range(1, depth + 1):                    # the best rules of this round
            mine = [z for z in good
                    if max(_cond(t, a).comparisons for t, a in zip(z["rule"], atoms)) <= d]
            for z in [*mine[:2], *([tops[d]] if d in tops else [])]:
                improve(d, z)
        better = any(z["losses"][0] < 0.999 * before.get(n, np.inf) for n, z in tops.items())
        stale = 0 if better or not tops else stale + 1
        top = min(tops.values(), key=lambda z: z["losses"][0], default=None)
        trace.append({"round": r + 1, "evaluated": rows, "scored": scored,
                      "best": top and float(top["losses"][0]),
                      "seconds": round(time.time() - t0, 1)})
        if top:
            log(f"  round {r + 1}: {rows} evaluated, {scored:,} scored, best "
                f"{top['losses'][0]:.5f} = {top['losses'][0] / best[0]:.3f}x  "
                f"{code(top['rule'])}  [{time.time() - t0:.0f} s]")
        if stale >= patience or time.time() - t0 > seconds:
            break
    for z in tops.values():
        z["rule"] = tuple(simplify(t, f) for t, f in zip(z["rule"], F))
    return {"tops": {d: {"code": code(z["rule"]), "losses": z["losses"].tolist(),
                         "tree": tuple(spell(t, i) for i, t in enumerate(z["rule"])),
                         "ports": [_cond(t, a).code for t, a in zip(z["rule"], atoms)],
                         "proved": p.prove(rule(z["rule"]))} for d, z in sorted(tops.items())},
            "evaluated": rows, "scored": scored, "seconds": round(time.time() - t0, 1),
            "trace": trace}


def scaled(p: Problem, ports: list[str], M0: int):
    """A rule found for a buffer of M0 packets, with its constants scaled to this buffer: a tree
    per port, with an array over the lengths for every comparison."""
    mdl = p.model

    def tree(e, names):
        if isinstance(e, ast.BinOp) and isinstance(e.op, (ast.BitAnd, ast.BitOr)):
            op = "&&" if isinstance(e.op, ast.BitAnd) else "||"
            return op, tree(e.left, names), tree(e.right, names)
        if isinstance(e, ast.Compare) and isinstance(e.comparators[0], ast.Constant):
            e.comparators[0] = ast.Constant(max(1, round(e.comparators[0].value * p.M / M0)))
        code = compile(ast.fix_missing_locations(ast.Expression(e)), "rule", "eval")
        return np.broadcast_to(np.asarray(eval(code, {"__builtins__": {}}, names)), mdl.n)
    return tuple(tree(ast.parse(_python(c), mode="eval").body,
                      {"own": mdl.x[i], "s": mdl.total, "M": p.M, "min": np.minimum,
                       "max": np.maximum, **{f"q{j}": mdl.x[j] for j in range(PORTS)}})
                 for i, c in enumerate(ports))


def on_chain(spec, p: Problem, code: str, ports: list[str], path: Path, note: str) -> dict:
    """Compile the finished program with Buffy and check the three proofs on its chain."""
    text = set_constants(fill(spec.program.read_text(), {"ADMIT": code}), {"M": p.M})
    path.write_text("".join(f"// {x}\n" for x in note.splitlines()) + "\n" +
                    text[text.index("const M"):])
    k, mdl = build(path), p.model
    names = {"s": mdl.total, "M": p.M, **{f"q{j}": mdl.x[j] for j in range(PORTS)}}
    pick = [np.broadcast_to(eval(_python(c), {"__builtins__": {}}, names | {"own": mdl.x[i]}),
                            mdl.n) for i, c in enumerate(ports)]
    at = tuple(k.var(v).astype(int) for v in ("sw_q_0", "sw_q_1", "sw_q_2"))
    phase = (2 * k.var("on0") + k.var("on1")).astype(int)
    out = []
    for i in range(PORTS):
        _, _, V = mdl.solve(np.eye(PORTS)[i], pick, tol=1e-7)
        g, _, _ = verify(k.P, k.rewards[f"lost{i}"], V[phase, mdl.index[at]])
        out.append(float(g / p.rates[i]))
    return {"states": k.n, "proved": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[12, 14, 16, 18, 20, 22, 24, 27, 30])
    ap.add_argument("--hardware", nargs="+", default=["switch", "queues"])
    ap.add_argument("--seconds", type=float, default=150, help="limit per search")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--out", default="admission.json")
    a = ap.parse_args()
    spec, out = Spec.load(SPEC), RESULTS / a.out
    done = json.loads(out.read_text()) if out.exists() else {}
    pool = ThreadPoolExecutor(a.threads)
    for M in a.sizes:
        say(f"{M} packets")
        p = Problem(spec, M)
        best = bound(p, say)
        row = done.setdefault(str(M), {})
        known = known_rules(p, say, pool)
        starts = [z.pop("pick") for z in known.values() if z]
        near = sorted((m for m in done if int(m) != M), key=lambda m: abs(int(m) - M))[:4]
        for m, hw in itertools.product(near, a.hardware):   # rules of the nearest sizes
            for z in done[m].get(hw, {"tops": {}})["tops"].values():
                starts.append(scaled(p, z["ports"], int(m)))
        row |= {"bound": best[0], "prices": best[1].tolist(), "known": known}
        for hw in a.hardware:
            r = row[hw] = search(p, spec, hw, best, say, pool, starts,
                                 seconds=a.seconds)
            starts += [z.pop("tree") for z in r["tops"].values()]
            for n, z in r["tops"].items():
                say(f"  {n}: {z['proved'][0]:.5f} = {z['proved'][0] / best[0]:.3f}x  {z['code']}"
                    f"   ports 1, 2: {z['proved'][1]:.5f}, {z['proved'][2]:.5f}")
            if not r["tops"]:
                say("  no rule found within the limits")
                continue
            top = r["tops"][max(r["tops"])]
            note = (f"Written by certsyn from {spec.program.name} for a buffer of {M} packets and "
                    f"the hardware \"{hw}\"\nof {SPEC.name}.")
            r["finished"] = on_chain(spec, p, top["code"], top["ports"],
                                     RESULTS / f"admission_{M}_{hw}.buffy", note)
            say(f"  on Buffy's chain: {r['finished']}")
            out.write_text(json.dumps(done, indent=1) + "\n")


if __name__ == "__main__":
    main()
