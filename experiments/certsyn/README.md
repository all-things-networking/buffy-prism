# certsyn: certificate-carrying synthesis for Buffy programs (prototype)

certsyn takes a Buffy program with *holes* and a specification, and returns the filled program
together with **certificates**: functions on the state space that prove upper bounds on long-run
performance (stationary backlog tails, loss rates). A hole is a number (a Buffy constant) or a
gap in the code (a condition or a register update, written `??NAME`).
It is the first milestone of the proposal *Certificate-Carrying Synthesis of Queueing Programs*
(prob-net-perf, `docs/proposals/certified-synthesis/`), built to test gate **G1**: are
template certificates tight enough (within about 5x of the true tail at 1e-3 to 1e-6)?

Design notes and sources: [`docs/notes/certsyn-literature.md`](../../docs/notes/certsyn-literature.md).
How templates, the LP, the checker and the searches work, with figures and code:
[`docs/notes/certsyn-template-synthesis.md`](../../docs/notes/certsyn-template-synthesis.md).
How gaps in the code are filled:
[`docs/notes/certsyn-code-holes.md`](../../docs/notes/certsyn-code-holes.md).
Larger queues, admission rules, traffic that changes, programs that remember, many ports,
switches that share a link, and the checker verified in Lean:
[`docs/notes/certsyn-larger-queues.md`](../../docs/notes/certsyn-larger-queues.md).

**G1 passes** ([`results/g1_gate.md`](results/g1_gate.md)): every certified stationary tail and
loss rate whose true value lies in [1e-6, 1e-3] is within 1.65x of it (30 values, two models).
On the two-flow scheduler, synthesis picks P = 0.75, the best grid value under the exact
model; P = 0.8 truly breaks flow 1's loss requirement. The single queue's tail is exactly
geometric, so Kingman's bound is exact there too; the scheduler, whose service depends on the
other queue's state, is the case Kingman-type bounds do not cover. The committed results come
from a run that tightened every candidate's objective (about 80 minutes on a laptop, 4 worker
processes); the current search skips candidates ruled out by a requirement and is not yet timed.

**Buffer sizing for a shared-buffer switch** ([`results/dt3_sizing.md`](results/dt3_sizing.md)).
Three ports share a buffer of M packets; port 0 receives incast bursts at twice its link
rate, port 1 is bursty, port 2 steady. For each admission policy, certsyn finds the smallest
M at which ports 1 and 2 certifiably lose at most 2% of their packets, and proves smaller
buffers insufficient with lower-bound certificates:

| policy | certified smallest M | proved insufficient | exact smallest M |
|---|---|---|---|
| Dynamic Thresholds, alpha = 4 | **21** | M <= 12 | 18 |
| Dynamic Thresholds, alpha = 2 | **21** | M <= 15 | 18 |
| Dynamic Thresholds, alpha = 1 | 24 | M <= 18 | 24 |
| static partitioning | 27 | M <= 24 | 27 |
| Dynamic Thresholds, alpha = 1/2 | > 30 | M <= 27 | 30 |
| Dynamic Thresholds, alpha = 1/4 | > 30 | M <= 30 | > 30 |
| complete sharing | > 24 (larger chains over the state limit) | M <= 24 | > 30 |

At the same certified loss target, Dynamic Thresholds with alpha >= 2 needs 22% less buffer
than static partitioning (33% under the exact model) and alpha = 1 needs 3 packets more.
Smaller alpha is *proved* worse than static partitioning (alpha = 1/2 fails at 27 packets,
alpha = 1/4 at every size up to 30), and complete sharing provably needs more than 24 packets
(more than 30 under the exact model). Certification costs one grid step (3 packets) for
alpha >= 2, nothing for alpha = 1 and static partitioning; for alpha = 1/2 the exact size, 30,
is the largest tried and is not certified. At the chosen design (alpha = 4, M = 21; 6,936 lumped states, 12,152 in the
program's own chain) every certified loss brackets the exact and simulated values (lower
0.6-0.9x, upper 1.1-1.4x), and the certificates check on the unlumped chain with the same
values. The whole search takes 16 minutes (4 worker processes).

These certificates are piecewise-linear on a grid over the three queues, with about a third
as many terms as states: the compact exponential templates that are tight for the scheduler
are 4-11x loose once the ports are strongly coupled through the shared buffer (alpha >= 2),
and even an arbitrary function of the admission guard's own quantities is 3-4x loose. That
is why the study stops at about 12,000 lumped states; see the design notes.

**Policy synthesis for a scheduler** ([`results/sched3_policy.md`](results/sched3_policy.md)).
The two-flow scheduler sees each queue only as short or long (below or at least a threshold
T) and, when both are backlogged, serves flow 0 with a probability chosen per short/long
cell: four probability holes, synthesised together with their certificates. Spec: both flows
lose at most 1 packet in 100,000 (certified); minimise flow 0's certified tail P(q0 >= 20).

| T | synthesised (PSS, PSL, PLS, PLL) | certified tail | exact tail | best policy in the class (exact) |
|---|---|---|---|---|
| 8 | (1, 0.578, 1, 1) | 1.15e-7 | 9.2e-8 | 8.5e-8 at (1, 0.601, 1, 1) |
| 16 | (1, 0.752, 1, 1) | 5.45e-7 | 3.9e-7 | 3.6e-7 at (1, 0.759, 0.962, 1) |
| 24 | (1, 0.747, 1, 1) | 1.80e-6 | 1.6e-6 | 1.3e-6 at (1, 0.755, 0.898, 1) |

The synthesised rule always serves flow 0, except when flow 0's queue is short and flow 1's
is long; there it serves flow 0 with probability 0.58-0.75, and that cell is where flow 1's
loss limit binds (certified 9.98e-6 to 9.99e-6). Each certified tail is 1.12-1.39x the
policy's exact tail and 1.35-1.51x the best policy in the class, found by exact grid search;
in exact terms the synthesised policies are 1.09-1.21x from it. The best single weight
(`sched2.buffy`) has an exact tail of 1.1e-4 (certified 3.6e-4): at T = 8 the four cells'
certified tail is about 900 times below even that exact value. Every bound checks with the
same value on the chain Buffy compiles for the chosen policy (3,280 reachable states).

The template splits at the policy's threshold on both queues. Without those splits the
certificates are 1.8-7.8x loose near good policies, and threshold 16's search ends at a
certified tail of 4.7e-6 (7.8x its exact value) against 5.45e-7 with them. Each run took
3.8-5.1 hours on a laptop (two LP workers per run, three runs at once), including two to
four restarts from the last accepted policy, each redoing the start fit (two of threshold
16's after solver stalls); each run was within 1.2x of its final certified tail after its
first 71 minutes. The report regenerates in seconds from the recorded runs in
`runs/sched3/`.

**Program text for a two-output crossbar and a scheduler**
([`results/xbar_sketch.json`](results/xbar_sketch.json),
[`results/sched_sketch.json`](results/sched_sketch.json)). Each sketch is searched once per kind
of hardware, and each finished program is a Buffy file with proved costs.

The crossbar connects two inputs to two outputs in one of two ways and loses two steps whenever
it changes. certsyn writes the condition for changing and the statement that updates a spare
register, and minimises the fraction of packets lost. No program that fills the gaps loses less
than 2.138%, whatever it reads or remembers (proved).

| hardware can read | synthesised condition for changing | register | proved loss |
|---|---|---|---|
| queue lengths | `((mine < 1) && (other > 1)) \|\| (mine + 3 < other)` | unused | 2.475% |
| which queues are non-empty | `(mineq < 1) && (otherq > 0)` | unused | 2.650% |
| nothing about the queues | `reg + 2 * cfg >= 5` | counts sending steps | 5.923% |

`mine` and `other` are the packets waiting for the connection in use and for the other one;
`mineq` and `otherq` count their non-empty queues. The last program is a timetable: five sending
steps on the busier connection, then three on the other. A simulator written by hand, without
Buffy, gives 2.48%, 2.66% and 5.95% (standard errors at most 0.02 points).

The scheduler has the traffic and requirements of `sched3`. certsyn writes the condition that
splits the states in two and fits the probability of serving flow 0 on each side. No program
that fills the gap and meets flow 1's loss limit has a tail below 8.81e-9 (proved).

| hardware can compare | synthesised condition | P(serve flow 0) if true, if false | proved tail |
|---|---|---|---|
| the two queues with each other | `q1 < q0 + 32` | 1, 0.526 | 8.93e-9 |
| each queue with constants | `(q0 >= 6) \|\| (q1 < 36)` | 1, 0.103 | 8.88e-9 |

Both are within 1.2% of the lower bound, and about 9.5 times below the best exact tail of the
four fixed cells above (8.5e-8). These proofs use one number per state. With a template
certificate, the first program is certified at 1.35e-8 (1.51x its exact tail); the second needs
a tighter template (see the note). The searches took between 15 seconds and 6.2 minutes, with
three worker processes and two searches at once.

**The same two programs in a switch pipeline**
([`results/xbar_pipe_sketch.json`](results/xbar_pipe_sketch.json),
[`results/sched_port_sketch.json`](results/sched_port_sketch.json)). The hardware can also limit
the stages of a pipeline, the queue lengths read per step, and the registers. Each register is
read and written in one stage. certsyn lays the program out in stages, writes it as staged Buffy
code, checks that its chain is the same, and proves the staged program.

| crossbar pipeline | synthesised condition for changing | proved loss |
|---|---|---|
| 3 stages | a timer; one register is both the countdown and the count | 5.923% |
| 4 or 5 stages | `mineq < 1` | 2.801% |
| 6 stages | `(mineq < 1) && (otherq > 0)` | 2.650% |
| 7 stages | `(mineq < 1) && (other > 1)` | 2.637% |
| 8 stages | `((mineq < 1) && (other > 1)) \|\| (mine + 3 < other)` | 2.475% |

| scheduler hardware | synthesised program | proved tail |
|---|---|---|
| 1 read per step, no register | look at queue 0 only | 2.09e-7 |
| 1 read, 1 one-bit register | take turns reading the queues | 1.14e-7 |
| 1 read, 2 one-bit registers | take turns, and remember the last answer | 8.91e-9 |
| 2 reads, no register | read both queues | 8.88e-9 |

With two bits of memory, the scheduler that reads one length per step is proved within 1.0% of
the lower bound over all programs. Each search took under a minute.

A pass with more stages than fit into one packet time carries out its decision in a later step.
The crossbar pipelines below have eight stages.

| stages per packet time | synthesised condition for changing | stages used | delay | proved loss |
|---|---|---|---|---|
| 8 | `((mineq < 1) && (other > 1)) \|\| (mine + 3 < other)` | 8 | 0 | 2.475% |
| 6 | `(mineq < 1) && (otherq > 0)` | 6 | 0 | 2.650% |
| 4 | `mineq < 1` | 4 | 0 | 2.801% |
| 3 | `(mine < other) && (reg >= 2)` | 6 | 1 step | 3.795% |
| 2 | `(mine < other) && (reg >= 2)` | 6 | 2 steps | 4.457% |

A program that acts at least one step late is proved to lose at least 3.038%, so with four stages
per packet time no longer program beats `mineq < 1`. This holds for queues of four packets. With
eight packets or more, and heavier traffic, the better condition is worth one step of delay.

**Larger queues and more ports** ([design note](../../docs/notes/certsyn-larger-queues.md)).

| study | result |
|---|---|
| crossbar, 16 packets per queue | the best condition loses 0.768%, "nothing to send" 1.775%, and every program at least 0.708% |
| admission to a shared buffer, 24 packets | the bursty port loses 5.71% with the other two within 2%. The best Dynamic Thresholds loses 6.39%, and every rule at least 5.53% |
| the same with 20 packets, for all traffic within ±10% | the rule written for the range loses 16.20% and keeps the limits. The best Dynamic Thresholds that keeps them loses 19.36% |
| crossbar that sees one bit per queue, 6 packets | without memory 10.375%, with three bits of memory 9.574%, and every program at least 9.353% |
| 8 ports sharing 32 packets, 2.0 × 10¹⁰ states | proved loss 8.47%, simulated 6.89%, and every rule at least 5.99% |
| 8 switches that share a link | a scheduler that paces its packets needs 6 packets of link buffer for an overflow chance of 10⁻⁶. The best one without a register needs 28, and "flow 0 first" 55 |
| 16 and 32 such switches | the same scheduler needs 7 and 10 packets, which is proved to be the least for independent programs whose chains have no period |
| the same switches with a common clock | they take turns and need 5 (8 switches), 3 (16) and 2 (32) packets |
| loss of the whole network, 8 switches | flow 0 loses at most 1 packet in 100,000 at the switches and the link together, with room for 3 packets at the link after it has sent. This is the least possible for independent programs whose chains have no period. With a common clock, 1 is proved to be enough |
| two links in a row, 16 switches | the second link needs a buffer of 4 packets with the scheduler that paces its packets, and 19 with the one without a register. Simulations need 4 and 17 |
| waiting times on that path | all but one packet in a million wait at most 60 steps at the switch and the links together with pacing, and 84 without the register. Simulations give 60 and 83. On average, packets wait 19 and 6 steps |
| a scheduler written for a deadline, 8 switches | at most 1 packet of flow 0 in 100,000 is lost, or leaves the shared link more than 36 steps after it came, if the link keeps 6 packets. With room for 25 packets it is 20 steps, and with room for 40 it is 17. The earlier programs need 59 or more with room for 6. No scheduler that sends each flow in order and drops nothing by choice can keep a deadline below 13 steps, and no scheduler of any kind one below 11 |
| certificates checked by a program that Lean has verified | 22 proofs, for chains of up to 416,185 states |

**Types and lower bounds for networks** ([design note](../../docs/notes/certsyn-types.md)).

| study | result |
|---|---|
| types of the pipeline programs | the checker finds the stages, reads and delays of all sixteen, and a checker that Lean has verified accepts them. The 8-stage crossbar rule is rejected if it claims to act in time on 4 stages per step |
| hole types for the crossbar, at most 3% loss | one lower bound of 3.038% rejects nine of twelve types without a search |
| buffers of four networks with two or three links | the least room that any independent programs without a period need at each link, 3 to 5 packets, is proved to be enough for a finished program. Flow 0 then loses at most 1 packet in 100,000 in the whole network |
| eight crossbars on two shared links, at most 3.2% loss | programs that see every length and act one step late are not ruled out for one crossbar (they lose at least 3.038%), and are rejected in the network (3.228%). A program in time is proved to lose at most 2.967% |
| contracts for two links in a row | from the contract of one switch, the second link is proved to reach 4 packets at most one step in a million with the scheduler that paces its packets, and 23 with the one without a register. The sharper proofs for given programs have 4 and 19 |
| one interface for many schedulers | an interface made from eight schedulers is proved once in four networks. Of 24 others, 11 have it and can be used there without a new proof for flow 0 |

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
5. **Sizing, lower bounds, lumping** (for the switch). When the objective is a hole (a buffer
   size), each variant (a policy and its parameters, `[[variant]]` in the spec) is walked up
   through the sizes until its requirements are certified; a failing size is passed to a
   lower-bound certificate (E_pi[c] >= min_s (c + PF - F)), which can prove it insufficient.
   States that differ only in variables the future does not read are merged after an exact
   lumpability check (`[lump]`). Grid templates (`kind = "grid"`) give sparse LPs with no
   rates to tune; derived coordinates (`[derived]`) let exponential templates use quantities
   such as an admission guard's.
6. **Code holes** (`src/certsyn/sketch.py`, `src/certsyn/bound.py`). A beam search fills the
   gaps from the specification's grammar, using only what the chosen hardware offers. Each
   candidate is compiled, its probability holes are fitted, and its costs are proved with a
   table certificate (one number per state, from a linear solve, checked in every state). A
   separate certificate bounds the objective from below over all programs that fill the gaps.
7. **Larger queues** (`src/certsyn/grid.py`, `guide.py`, `shared.py`). The queues gain packets
   independently, so a step can be computed on the grid of queue lengths without listing the
   chain. Values with the gap left open give a lower bound for every program. They also score
   millions of conditions at once, and only the best few are evaluated and proved. A last step
   scores and evaluates the programs that differ from the best ones in one comparison.
8. **Little information** (`src/certsyn/memory.py`, `window.py`). For hardware that shows one bit per
   queue, a search fills a table from (bits, register) to (decision, next register value). A
   lower bound covers every program on that hardware, however much it remembers.
9. **Many ports** (`src/certsyn/ports.py`). A certificate with one term per port and one for the
   shared totals. Dynamic programming over the ports checks it in every state without listing
   the states.
10. **Networks** (`src/certsyn/compose.py`, `delay.py`). The contract of a program is the distribution of the
   packets it sends in every window of time. The contracts of several independent switches give
   lower and upper bounds on the backlog of a link they share, and an upper bound on its losses,
   without a chain of the network.
   Switches may share a clock and take turns. A link's departures get a contract too, so the bounds
   on the backlog also cover links in a row. `delay.py` bounds the time that packets wait at the
   switch, at the links, and in total.
11. **Contracts as types** (`src/certsyn/contracts.py`). A simpler contract bounds the chance of every number of packets
   in every window. Its rules are monotone, so a module can be replaced by any other with the same contract. They
   track which streams share a source, and cover programs with a period.
12. **Exact checks** (`src/certsyn/exact.py`, [`lean/Certificate.lean`](../../lean/Certificate.lean)).
   Storm lists a chain with exact fractions, and a checker written in Lean tests the certificate
   in whole numbers. Lean verifies a proof that every bound the checker accepts holds.
13. **Pipelines** (`src/certsyn/pipeline.py`). A layout pass modelled on Domino's Banzai machine
   assigns the operations of a method to stages. Candidates that do not fit are dropped before
   they are compiled, and those that take longer than a packet time act late. A separate check
   tests the finished layout against the hardware limits.

## Running it

From the buffy-prism repo root, with the buffy-prism virtual environment (numpy, scipy,
stormpy) and a built Buffy compiler (`buffy/build/buffyc-mc`, or set `BUFFYC`):

```sh
export BUFFYC=/path/to/buffyc-mc
PYTHONPATH=src .venv/bin/python -m certsyn certify experiments/certsyn/sched2.toml -D P=0.75
PYTHONPATH=src .venv/bin/python -m certsyn synth   experiments/certsyn/sched2.toml --out /tmp/syn.json
.venv/bin/python experiments/certsyn/g1_gate.py            # full gate run (slow: simulation)
.venv/bin/python experiments/certsyn/g1_gate.py --quick    # coarse
.venv/bin/python experiments/certsyn/dt3_study.py          # switch sizing (about 20 min)
.venv/bin/python experiments/certsyn/policy_study.py --log-dir experiments/certsyn/runs/sched3
                                       # policy synthesis report from the recorded runs (seconds);
                                       # with an empty --log-dir it synthesises anew (hours)
.venv/bin/python experiments/certsyn/sketch_study.py experiments/certsyn/xbar_sketch.toml
.venv/bin/python experiments/certsyn/sketch_study.py experiments/certsyn/sched_sketch.toml
.venv/bin/python experiments/certsyn/sketch_study.py experiments/certsyn/xbar_pipe_sketch.toml
.venv/bin/python experiments/certsyn/sketch_study.py experiments/certsyn/sched_port_sketch.toml
                                       # fill the gaps for every kind of hardware (about 10 min each
                                       # for the first two, 2 to 5 min for the pipelines);
                                       # --template NAME then finds template certificates (about 5 min)
.venv/bin/python experiments/certsyn/large_search.py       # crossbar with 6 to 16 packets per queue
.venv/bin/python experiments/certsyn/late_search.py        # the same in slow pipelines
.venv/bin/python experiments/certsyn/many_traffics.py      # one condition for six traffic models
.venv/bin/python experiments/certsyn/admission_study.py    # admission rules for a shared buffer
.venv/bin/python experiments/certsyn/range_study.py        # rules for traffic that changes
.venv/bin/python experiments/certsyn/memory_study.py       # what a program remembers (--bit 2, 3)
.venv/bin/python experiments/certsyn/window_study.py       # bounds for one bit per queue
.venv/bin/python experiments/certsyn/ports_study.py        # 3 to 10 equal ports
.venv/bin/python experiments/certsyn/classes_study.py      # two classes of ports
.venv/bin/python experiments/certsyn/network_study.py      # the scheduler of switches that share a link
.venv/bin/python experiments/certsyn/pacing_study.py       # the same with a register
.venv/bin/python experiments/certsyn/clock_study.py        # the same with a common clock
.venv/bin/python experiments/certsyn/network_loss.py       # losses at the switches and the link
.venv/bin/python experiments/certsyn/budget_study.py       # split a loss budget between them
.venv/bin/python experiments/certsyn/loss_check.py         # how far the proved losses are from the true ones
.venv/bin/python experiments/certsyn/path_study.py         # links in a row (--simulate 60 for new simulations)
.venv/bin/python experiments/certsyn/delay_study.py        # how long packets wait on these paths
.venv/bin/python experiments/certsyn/deadline_study.py     # write a scheduler for a deadline (--drops: may drop packets)
.venv/bin/python experiments/certsyn/types_study.py        # types of finished programs and of holes
.venv/bin/python experiments/certsyn/floors_study.py       # lower bounds for networks (--simulate 150 for more simulations)
.venv/bin/python experiments/certsyn/contract_study.py     # contracts, and which schedulers can replace others (--jobs 4,
                                       # --only simulate for the simulations alone)
.venv/bin/python experiments/certsyn/large_queues.py       # template proofs on large queues
.venv/bin/python experiments/certsyn/ablation.py           # the guided search against a random one
.venv/bin/python experiments/certsyn/exact_study.py        # the checker verified in Lean (needs Lean 4)
                                       # (each of these takes minutes to about an hour)
.venv/bin/python tests/test_certsyn.py                     # unit tests
.venv/bin/python tests/test_sketch.py                      # unit tests of code holes
.venv/bin/python tests/test_pipeline.py                    # unit tests of the pipeline model
.venv/bin/python tests/test_factored.py                    # template proofs on large queues
.venv/bin/python tests/test_guide.py                       # the grid and the guided search
.venv/bin/python tests/test_shared.py                      # the shared buffer
.venv/bin/python tests/test_memory.py                      # programs that remember
.venv/bin/python tests/test_ports.py                       # many ports
.venv/bin/python tests/test_compose.py                     # switches that share a link
.venv/bin/python tests/test_path.py                        # links in a row
.venv/bin/python tests/test_delay.py                       # waiting times
.venv/bin/python tests/test_deadline.py                    # schedulers for a deadline (needs a C compiler)
.venv/bin/python tests/test_exact.py                       # the checker verified in Lean (needs Lean 4)
.venv/bin/python tests/test_views.py                       # types and their Lean checker
.venv/bin/python tests/test_floors.py                      # lower bounds for networks
.venv/bin/python tests/test_contracts.py                   # contracts (needs Lean 4)
.venv/bin/python tests/plant_contracts.py                  # do these tests find planted mistakes? (a minute)
(cd lean && lean -o /tmp/Observation.olean Observation.lean && LEAN_PATH=/tmp lean -o /tmp/Network.olean Network.lean \
  && LEAN_PATH=/tmp lean Contracts.lean)
                                       # the proofs for types, networks and contracts (needs Lean 4, seconds)
.venv/bin/python experiments/certsyn/figures.py            # figures for the template note
```

## Models

- `models/queue1.buffy`: one queue, batch arrivals (mean 0.8 per step), one departure per step,
  buffer 60. Sanity check against the exact tail and Kingman's bound.
- `models/sched2.buffy` + `sched2.toml`: two flows share a link; the scheduler sees only which
  queues are non-empty and, when both are, serves the bursty flow 0 with probability `P` (the
  hole). Spec: both flows lose at most 1e-5 of their packets (certified), minimise the certified
  P(flow 0 backlog >= 20).

- `models/dt3.buffy` + `dt3.toml`: a three-port shared-buffer switch with Dynamic Thresholds
  (`POLICY = 0`, alpha = AN / AD), static partitioning (1) or complete sharing (2). Buffy rewards
  count drops only where packets arrive, so the switch holds each rejected packet in its
  ingress buffer for one step, where the loss reward reads it; certsyn lumps those states
  away. Spec: ports 1 and 2 lose at most 2% of their packets (certified), smallest buffer M.
- `models/sched3.buffy` + `sched3.toml`: the two-flow scheduler with a threshold `T` (a grid
  hole: 8, 16, 24) and four probability holes `PSS`, `PSL`, `PLS`, `PLL`, the probability of
  serving flow 0 in each short/long cell when both queues are backlogged. Spec as for
  `sched2`. The template splits at `T` on both queues (`[template] splits`).
- `models/xbar_sketch.buffy` + `xbar_sketch.toml`: a 2x2 crossbar that loses two steps per
  change of connection, with gaps `??SWITCH` (when to change) and `??REMEMBER` (what a register
  counts). Four queues of 4 packets. Hardware: `lengths`, `flags`, `blind`.
- `models/sched_sketch.buffy` + `sched_sketch.toml`: the two-flow scheduler with a gap `??SEE`
  for its condition and a probability hole on each side. Hardware: `adder`, `thresholds`.
- `models/xbar_pipe_sketch.buffy` + `xbar_pipe_sketch.toml`: the crossbar with a second choice,
  how the program keeps time. Hardware: pipelines of 3 to 8 stages, 0, 2 or 4 reads, and 2 to 6
  stages per packet time.
- `models/sched_port_sketch.buffy` + `sched_port_sketch.toml`: the scheduler with gaps for what
  it reads and what it keeps. Hardware: one read per step with 0, 1 or 2 registers, or two reads.
- `models/xbar_large_sketch.buffy`: the crossbar with heavier traffic and up to 16 packets per
  queue. The gap is the condition for changing.
- `models/xbar_memory_sketch.buffy`: the same crossbar when the hardware shows one bit per queue
  ("at least T packets"). Gaps: the condition, and what a register with K values remembers.
- `models/admission_sketch.buffy`: the three-port shared buffer of `dt3.buffy` with a gap for the
  rule that admits a packet.
- `models/ports.buffy`: a shared buffer with equal ports and one event at a time.
- `models/edge.buffy`: the two-flow scheduler of an edge switch whose flow 0 goes to a shared link,
  with a gap for its condition. `models/edge_pace.buffy` adds a register and can hold flow 0 back.
  `models/edge_network.buffy` is a whole network of two such switches, small enough to list.
- `models/peek_sketch.buffy`: a small scheduler sketch that looks at the queues itself, for `types_study.py`.
- `xbar_network.toml`: eight crossbars on two shared links, for `floors_study.py`.
- `models/xbar_heavy.buffy`: the crossbar with the fixed condition `mineq < 1`, for template proofs.

## Limits of the prototype

- The general verifier (`certify.py`) enumerates a module's reachable states, up to about 156,000
  here. Three special forms are checked without a list of states: the crossbar with conditions on
  empty queues (`factored.py`), shared buffers with many ports (`ports.py`), and a link shared by
  independent switches, or several in a row (`compose.py`). Parametric capacities are not built, and
  neither are networks with feedback. The lower bounds for networks (`floors.py`) look at one step,
  so they say nothing about links that can keep all that one step brings.
- The search for a deadline covers switches that share one link. For several links in a row, waiting
  times are proved for finished programs only.
- The Lean checker covers certificates over listed states. The three special forms are checked in
  floating point.
- The proofs for many ports get looser with every port: 1.01 times the simulated loss with three ports, and 1.31
  times with ten.
- `shared.py` and `ports.py` hold their switch models in Python. Buffy's chain confirms them for
  three and four ports. The crossbar is read from its Buffy file.
- One gap per sketch is searched over a grammar; other gaps choose from a listed set of
  statements. Loops, new registers and new outputs have to be in the sketch already.
- The searches over code are heuristic and can miss a better program. The lower bounds say how
  much there is left to find.
- The pipeline model counts the delay in whole time steps. Its layout pass is greedy: it can
  reject a program that would fit, or give it a longer delay than it needs.
- Number holes are compile-time constants searched on a grid, one coordinate at a time.
  Giving up on a requirement after the coarse grid is a heuristic: it can reject a candidate
  whose certificate refinement would have accepted, never accept a wrong one.
- Probability holes must enter the chain affinely (one draw per step); the trust-region search
  finds a local optimum of the certified objective, from one starting policy.
- A certificate LP can break down: HiGHS's dual simplex has a 120 s limit before falling back
  to interior point, yet one LP ran in simplex for over an hour, and a failed LP gives a valid
  but useless bound (flow 1's loss read 8e-3, and 1.06e-5 at a neighbouring decay rate). This
  only rejects a trial policy; there is no process-level timeout yet.
- All bounds are averages over the long run. Certificates from `certify.py` cover one module and not the
  waiting times of packets, which `delay.py` bounds for flow 0 of the edge schedulers.
