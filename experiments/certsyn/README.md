# certsyn: certificate-carrying synthesis for Buffy programs (prototype)

certsyn takes a Buffy program with *holes* (Buffy constants with candidate values) and a
specification, and returns hole values together with **certificates**: functions on the state
space that prove upper bounds on long-run performance (stationary backlog tails, loss rates).
It is the first milestone of the proposal *Certificate-Carrying Synthesis of Queueing Programs*
(prob-net-perf, `docs/proposals/certified-synthesis/`), built to test gate **G1**: are
template certificates tight enough (within about 5x of the true tail at 1e-3 to 1e-6)?

Design notes and sources: [`docs/notes/certsyn-literature.md`](../../docs/notes/certsyn-literature.md).
How templates, the LP, the checker and the searches work, with figures and code:
[`docs/notes/certsyn-template-synthesis.md`](../../docs/notes/certsyn-template-synthesis.md).

**G1 passes** ([`results/g1_gate.md`](results/g1_gate.md)): every certified stationary tail and
loss rate whose true value lies in [1e-6, 1e-3] is within 1.65x of it (30 values, two models).
On the two-flow scheduler, synthesis picks P = 0.75, the best grid value under the exact
model; P = 0.8 truly breaks flow 1's loss requirement. The single queue's tail is exactly
geometric, so Kingman's bound is exact there too; the scheduler, whose service depends on the
other queue's state, is the case Kingman-type bounds do not cover. The committed results come
from a run that tightened every candidate's objective (about 80 minutes on a laptop, 4 worker
processes); the current search skips candidates ruled out by a requirement and is not yet timed.

## How it works

1. **Front end.** `buffyc-mc --target jani` compiles the program (holes passed as `-D NAME=v`);
   Storm builds the reachable DTMC, one transition per Buffy time step, with state valuations
   and the program's `reward` declarations (`src/certsyn/model.py`).
2. **Certificate form** (`src/certsyn/certify.py`). For any function F on the states and any
   stationary distribution pi, E_pi[PF - F] = 0, so

       E_pi[c]  <=  max_s ( c(s) + (PF)(s) - F(s) ).

   With c = 1{q >= b} this bounds a stationary tail; with c = drops per step, the loss rate.
   The right-hand side is computed by the verifier over every state, with a floating-point error
   term. The LP that proposes F is untrusted: a bad F gives a loose bound, never a wrong one.
3. **Templates** (`src/certsyn/basis.py`). F = sum_k a_k phi_k over exponentials exp(theta q),
   ramps and boundary indicators per queue, split at the tail threshold (exponential below,
   linear above, as the true relative value function is), multiplied across queues and indexed
   by mode variables (phases). The decay rate theta of the target queue is searched (grid, then
   golden section); every candidate is a sound certificate, so the search only tightens.
4. **Synthesis** (`src/certsyn/synth.py`). Coordinate search over the holes; a candidate is
   accepted only if its certificates meet the specification's requirements, and the objective
   is the certified value of a cost. Requirements are certified first, each only until it
   meets its bound; the first one that cannot be met (its coarse decay-rate grid stays above
   `give_up` times the bound) rules the candidate out, and nothing else is certified for it.
   The objective is tightened fully, on candidates that meet every requirement. The
   candidates of one coordinate are certified in parallel (`workers` in the spec).

## Running it

From the buffy-prism repo root, with the buffy-prism virtual environment (numpy, scipy,
stormpy) and a built Buffy compiler (`buffy/build/buffyc-mc`, or set `BUFFYC`):

```sh
export BUFFYC=/path/to/buffyc-mc
PYTHONPATH=src .venv/bin/python -m certsyn certify experiments/certsyn/sched2.toml -D P=0.75
PYTHONPATH=src .venv/bin/python -m certsyn synth   experiments/certsyn/sched2.toml --out /tmp/syn.json
.venv/bin/python experiments/certsyn/g1_gate.py            # full gate run (slow: simulation)
.venv/bin/python experiments/certsyn/g1_gate.py --quick    # coarse
.venv/bin/python tests/test_certsyn.py                     # unit tests
.venv/bin/python experiments/certsyn/figures.py            # figures for the template note
```

## Models

- `models/queue1.buffy`: one queue, batch arrivals (mean 0.8 per step), one departure per step,
  buffer 60. Sanity check against the exact tail and Kingman's bound.
- `models/sched2.buffy` + `sched2.toml`: two flows share a link; the scheduler sees only which
  queues are non-empty and, when both are, serves the bursty flow 0 with probability `P` (the
  hole). Spec: both flows lose at most 1e-5 of their packets (certified), minimise the certified
  P(flow 0 backlog >= 20).

## Limits of the prototype

- The verifier enumerates the module's reachable states (thousands here). The region-based
  symbolic check, parametric capacities and composition of module contracts are not built.
- Holes are compile-time constants searched on a grid, one coordinate at a time. Giving up on
  a requirement after the coarse grid is a heuristic: it can reject a candidate whose
  certificate refinement would have accepted, never accept a wrong one.
- Certificates bound stationary (long-run) quantities of one module, not delays per packet.
