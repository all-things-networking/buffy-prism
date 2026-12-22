# Holes filled with code

certsyn can fill a gap in a Buffy program with program text: a condition, or a statement that
updates a register. This note describes the input it takes, how it searches, and how each
finished program is proved. Templates and certificates are explained in
[`certsyn-template-synthesis.md`](certsyn-template-synthesis.md).

## 1. The kinds of unknown

| unknown | example | where it ends up | how it is found |
|---|---|---|---|
| number | a threshold `T`, a probability `PT` | a constant in the program | grid search, or gradient steps |
| code | `??SWITCH`, `??REMEMBER` | text in the program | search over a grammar |
| certificate weights | the a_k in F = Σ a_k φ_k | the proof | linear program or linear solve |

Templates give the shape of the proof. The scheduler never runs them. Code holes are filled
from a separate grammar, written in the specification.

## 2. A sketch

A sketch is a Buffy program with gaps written `??NAME`.
[`xbar_sketch.buffy`](../../experiments/certsyn/models/xbar_sketch.buffy) is a crossbar with two
inputs and two outputs. It has two ways to connect them, each output receives at most one packet
per step, and changing the connection takes two steps in which nothing is sent.

```c
if (wait > 0) {
    wait = wait - 1;
} else if (??SWITCH) {          // when to change the connection
    cfg = 1 - cfg;
    wait = D - 1;
    reg = 0;
} else {
    if (cfg == 0) { move-p(v00, out0, 1); move-p(v11, out1, 1); }
    else          { move-p(v01, out1, 1); move-p(v10, out0, 1); }
    ??REMEMBER                  // what the program keeps in its register
}
```

The fixed part holds the restrictions of the hardware: one packet per output, only two
connections, and the cost of changing between them. No way of filling the gaps can break them.

The program carries state from step to step besides its queues: the connection in use, a
countdown, and a spare register `reg`. The second gap decides what `reg` counts, so the search
chooses what the program remembers as well as when it switches.

## 3. The grammar and the hardware

The specification ([`xbar_sketch.toml`](../../experiments/certsyn/xbar_sketch.toml)) lists what
the code may read, the forms a condition may take, and the statements allowed in the other gap.

```toml
[symbols]
mine   = { code = "mine",   reads = "lengths" }     # packets the connection in use can send
other  = { code = "other",  reads = "lengths" }     # packets waiting for the other connection
mineq  = { code = "mineq",  reads = "flags" }       # how many of its two queues are non-empty
otherq = { code = "otherq", reads = "flags" }
cfg    = { code = "cfg" }
reg    = { code = "reg", written_by = "REMEMBER" }

[gap.SWITCH]
forms = [
    { text = "{mine} < {k}",           k = [1, 6, 1] },
    { text = "{mine} + {k} < {other}", k = [0, 6, 1] },
    { text = "{reg} + 2 * {cfg} >= {k}", k = [2, 6, 1] },
    # ...
]
depth = 3                      # comparisons per condition, joined by && and ||

[gap.REMEMBER]
options = [
    "",
    "{reg} = {reg} < R ? {reg} + 1 : R;",                        # sending steps since the change
    "{reg} = {mineq} < 2 ? ({reg} < R ? {reg} + 1 : R) : 0;",    # steps in a row with an idle output
]

[hardware.flags]
offers = ["flags"]             # sees which queues are non-empty, and no lengths
comparisons = 3
```

Every identifier in a form must be a declared symbol, and each symbol names the kind of access
it needs. A search for given hardware uses only the symbols that hardware offers, and at most
`comparisons` comparisons per step. A form can also need a unit of its own: the scheduler's
`{q1} < {q0} + {k}` needs an adder. The register is updated only in programs that read it.
Section 7 adds pipelines, which limit how the program is structured as well as what it reads.

## 4. The search

[`sketch.py`](../../src/certsyn/sketch.py) runs a beam search over the size of the condition.

1. Try every single comparison with every constant.
2. Move the constants of the best conditions, for as long as that helps (`refine`).
3. Join the best few conditions (`beam`) with every single comparison, by `&&` and by `||`.
   Programs with the same number of states and the same proved costs count as one, so rewrites
   of one condition do not fill the beam. Repeat up to `depth` comparisons.
4. Return the smallest condition within `tie` of the best value.

Every candidate is compiled by Buffy, which makes its chain follow the language's semantics
even where the condition reads a queue after the step's arrivals. If the sketch also has
probability holes, they are fitted for each candidate, from three starting points.

The search is a heuristic. It can miss a better program in the grammar, and section 6 says how
far off the result can be.

## 5. The proof of a finished program

Each candidate's costs are proved with a *table certificate*. F has one number per state and
solves c + PF − F = g, a sparse linear system. The solver is untrusted: the checker evaluates
max (c + PF − F) over every state, with a rounding-error bound, exactly as it does for a
template certificate. For a few thousand states this takes about 0.05 s, and the bound agrees
with the computed average to about nine digits.

certsyn then writes the finished program to a file, with its code and constants in place,
compiles that file, and proves the costs again on the chain Buffy builds for it.

Template certificates are still needed for chains too large to list, since a table grows with
the number of states. For the scheduler, `--template` finds one for the finished program. The
condition that was synthesised becomes a mode of the template, so F has separate weights where
it holds and where it fails. This also covers slanted boundaries such as `q1 < q0 + 32`, which
splits along one queue cannot follow.

## 6. A lower bound over all programs

[`bound.py`](../../src/certsyn/bound.py) proves a value that no program filling the sketch can
beat. It replaces the condition by a free choice and lets that choice depend on every queue,
every register and the whole history. For a weight λ ≥ 0 and any function F, if

    c(s, a) + λ (r(s, a) − limit) + (M_a F)(s) − F(s) ≥ g     for every state s and choice a,

then every program that keeps the requirement r within its limit has average cost at least g.
F comes from policy iteration, and the inequality is checked in every state.

The bound covers conditions the grammar cannot express. It keeps the fixed part of the sketch,
so it says nothing about a crossbar with a third connection, for example. When the best
candidate is within `tie` of the bound, the search stops.

## 7. Pipelines

A switch computes a decision in a pipeline of short stages.
[`pipeline.py`](../../src/certsyn/pipeline.py) checks whether a whole method fits into one. The
model follows the Banzai machine of Domino (Sivaraman et al., SIGCOMM 2016). One pass through the
pipeline makes the decision for one time step.

| limit | meaning |
|---|---|
| `stages` | length of the pipeline; an operation uses results of earlier stages only |
| `per_stage` | operations in one stage, outside the register updates |
| `reads` | queue lengths read per step; all of them are read in one stage |
| `registers` | registers that may be updated together |
| `depth` | operations chained inside one register update |
| `memory` | registers in the whole program |
| `pace` | stages that take as long as one time step (one packet time) |

A register lives in one stage and is read and written there, once per step. This rule shapes
the programs most. The crossbar reads `cfg` to know which queues to compare, and the comparison
decides how `cfg` changes, so a direct translation needs the register at both ends of the
pipeline.

**Rewriting a program to fit.** The layout pass turns branches into selects, as Domino does. For
a one-bit register such as `cfg` it can compute the decision for both values in the early
stages, and let the register's stage pick one. For the condition
`((mineq < 1) && (other > 1)) || (mine + 3 < other)`, stages 5 and 6 of the
eight-stage result are:

```c
// stage 5
s5_1 = s4_1 || s4_2;                       // change, if the connection is crossed
s5_2 = s4_3 || s4_4;                       // change, if it is straight

// stage 6: update of cfg and wait
old_cfg = cfg == 1;
old_wait = wait == 1;
s6_1 = old_wait || !s5_1;
s6_2 = !old_wait && s5_2;
s6_3 = old_cfg ? s6_1 : s6_2;
s6_4 = !old_wait && s5_1;
s6_5 = old_cfg ? s6_4 : s6_2;
cfg = s6_3 ? 1 : 0;
wait = s6_5 ? 1 : 0;
```

Computing both cases needs the lengths of all four queues, so a program that looks at two queues
in the source can use four reads on the hardware. With `reads = 2` such a program is rejected.

**Reading one length by address.** A bit that is ready early can choose which length a port
reads. A scheduler with one read per step can use this to alternate between its queues.

**Delay.** A new pass starts in every time step. With `pace = 3`, a six-stage program needs two
steps for a pass, so its decision is carried out one step after it looked at the queues. The
number of stages of each candidate sets its own delay. Because every register is in one stage, a
pass always sees the register updates of the passes before it, and the delay changes only when
packets are sent. certsyn models it exactly by keeping the decisions on their way in one-bit
registers:

```c
// sending: the decision made 1 step ago
if (go1_1 == 1) { move-p(v00, out0, 1); }
// ...

// decisions on their way
go1_1 = s6_1 ? 1 : 0;
```

A late program may count a packet that an earlier decision is about to send. The grammar
therefore also offers `m1 < k && m2 < k`, which compares each queue of the connection in use with
a constant above zero. The lower bound of section 6 can be computed for a delay too. It then
holds for every program that acts at least that late.

**Checking the result.** `check` tests the finished layout against the limits, and uses
only the stage of each value and what it is computed from. The staged program is then written as
a Buffy method and compiled. Its chain must have the same states, probabilities and rewards as
the chain of the program before the rewriting. The delay is added after this comparison, and the
proved costs are those of the staged program with its delay.

**In the search.** A candidate that does not fit is dropped before it is compiled, which takes a
few milliseconds. A choice in the grammar can also fill several gaps at once, so the search
picks how the program keeps its state. In
[`xbar_pipe_sketch.toml`](../../experiments/certsyn/xbar_pipe_sketch.toml) one option keeps a
countdown in `wait` and a count in `reg`, and another uses `reg` for both:

```toml
[gap.STATE]
options = [
    { BUSY = "{wait} > 0", COUNT = "{wait} = {wait} - 1;", START = "{wait} = D - 1; {reg} = 0;",
      AFTER = "{reg} = {reg} < R ? {reg} + 1 : R;" },
    { BUSY = "{reg} < D - 1", COUNT = "{reg} = {reg} + 1;", START = "{reg} = 0;",
      AFTER = "{reg} = {reg} < R ? {reg} + 1 : R;" },
    # ...
]
```

## 8. Results

**Crossbar.** Three kinds of hardware, one sketch, and the fraction of packets lost as the
objective ([`results/xbar_sketch.json`](../../experiments/certsyn/results/xbar_sketch.json)).

```c
// hardware "lengths": proved loss 2.475%
} else if (((mine < 1) && (other > 1)) || (mine + 3 < other)) {

// hardware "flags": proved loss 2.650%
} else if ((mineq < 1) && (otherq > 0)) {

// hardware "blind": proved loss 5.923%
} else if (reg + 2 * cfg >= 5) {
    // ...
        reg = reg < R ? reg + 1 : R;
```

- With queue lengths, the program changes when the connection has nothing to send and at least
  two packets wait for the other one, or when the other one is ahead by more than three packets.
- With request bits, it changes when the connection is idle and the other one has work. The
  search also tried both register updates here, and no program that used them was better.
- With no view of the queues, the register becomes a timer. The program sends for five steps on
  connection 0, which carries more traffic, and for three on connection 1.

The lower bound over all programs is 2.138%. The three programs lose 1.16x, 1.24x and 2.77x as
much. The bound allows programs that see every queue separately, and the grammar offers only
the sums `mine` and `other`. For the hardware `flags`, a tighter bound and better programs that use
the register are in section 6 of [`certsyn-larger-queues.md`](certsyn-larger-queues.md).

**Scheduler.** One gap for a condition, and a probability of serving flow 0 on each side of it
([`results/sched_sketch.json`](../../experiments/certsyn/results/sched_sketch.json)). Both flows
lose at most 1e-5 of their packets, and flow 0's tail P(q0 ≥ 20) is minimised.

```c
// hardware "adder": proved tail 8.93e-9
if (backlog-p(ib1) < backlog-p(ib0) + 32) { c ~ bernoulli(1); } else { c ~ bernoulli(0.5264); }

// hardware "thresholds": proved tail 8.88e-9
if ((backlog-p(ib0) >= 6) || (backlog-p(ib1) < 36)) { c ~ bernoulli(1); } else { c ~ bernoulli(0.103); }
```

The lower bound is 8.81e-9, so both programs are proved to be within 1.2% of the best program
that fills the gap. The best policy with four fixed cells and one shared threshold has an exact
tail of 8.5e-8 (`sched3`), about 9.5 times higher. Both new conditions leave flow 0 in front until flow 1's buffer of 40 is nearly
full, and they place that boundary separately for each queue.

The grammar matters. With only `<` on each queue, the `thresholds` search ended at 2.1e-7.
Adding the form `{q0} >= {k}` let a pair say "flow 0 long or flow 1 short", which gave the
result above. The lower bound made the first result visibly poor, at 23.6x.

**Template certificates for the scheduler.** For `q1 < q0 + 32`, the template first bounds flow
1's loss at 1.10e-5, 1.10x its exact value and just over the limit. Lowering the target and
fitting the probability again (0.484 where the condition fails) gives a certified loss of
9.97e-6 and a certified tail of 1.35e-8, 1.51x its exact value.

For `(q0 >= 6) || (q1 < 36)` this does not work well. The template's bound on flow 1's loss is
14% above the exact value, and the probability on the false side is already 0.103, so it has
little room to fall. Fitting again also lowers the probability on the true side, to 0.91, and
the certified tail ends at 1.4e-6. The program itself is proved at 8.88e-9 by the table
certificate. A tighter template, or a search that leaves room for the template's slack when it
picks the constants, would be the next thing to try.

**Crossbar in a pipeline.** Every pipeline here updates at most two registers together, with at
most four chained operations
([`results/xbar_pipe_sketch.json`](../../experiments/certsyn/results/xbar_pipe_sketch.json)).

| stages | reads | synthesised condition for changing | proved loss |
|---|---|---|---|
| 3 | 4 | `reg >= (cfg == 1 ? 4 : 6)` | 5.923% |
| 4 or 5 | 4 | `mineq < 1` | 2.801% |
| 6 | 4 | `(mineq < 1) && (otherq > 0)` | 2.650% |
| 7 | 4 | `(mineq < 1) && (other > 1)` | 2.637% |
| 8 | 4 | `((mineq < 1) && (other > 1)) \|\| (mine + 3 < other)` | 2.475% |
| 8 | 2 or 0 | `(mineq < 1) && (otherq > 0)` | 2.650% |

- In three stages there is only room for a timer. The version with separate registers for the
  countdown and the count needs three registers updated together, which the hardware cannot do.
  The search picks the version that uses one register for both, and it loses as much as the
  timer without pipeline limits.
- From six stages on, the layout computes the decision for both connections.
- The search found nothing better with a fifth stage, or with two reads instead of none.

**Crossbar with delay.** These pipelines have eight stages and four reads, and differ in how many
stages take one packet time.

| stages per packet time | synthesised condition for changing | stages used | delay | proved loss |
|---|---|---|---|---|
| 8 | `((mineq < 1) && (other > 1)) \|\| (mine + 3 < other)` | 8 | 0 | 2.475% |
| 6 | `(mineq < 1) && (otherq > 0)` | 6 | 0 | 2.650% |
| 4 | `mineq < 1` | 4 | 0 | 2.801% |
| 3 | `(mine < other) && (reg >= 2)` | 6 | 1 step | 3.795% |
| 2 | `(mine < other) && (reg >= 2)` | 6 | 2 steps | 4.457% |

- With these small queues, the best program is not always the longest one that fits. The
  eight-stage condition loses 4.179% when it acts one step late, more than the four-stage condition
  loses without a delay. With eight packets per queue and heavier traffic, the longer program wins
  ([`certsyn-larger-queues.md`](certsyn-larger-queues.md), section 4).
- Every program that acts at least one step late loses at least 3.038%. With four or six stages
  per packet time, a program that needs more than one packet time therefore cannot beat the
  chosen one, whatever its condition is.
- With three stages per packet time, only the timer (5.923%) acts without a delay. The search
  accepts one step of delay and picks another kind of condition. After a change it sends for at
  least one step, and then changes as soon as the other connection has more packets.
- The last two programs are within 1.25 and 1.22 times the lower bounds for their delays, 3.038%
  and 3.677%.

**Scheduler with one read per step.** The best condition in the results above compares both
queues. Here the hardware reads one length per step
([`results/sched_port_sketch.json`](../../experiments/certsyn/results/sched_port_sketch.json)).

| reads | registers | synthesised program | proved tail |
|---|---|---|---|
| 1 | 0 | look at queue 0 only: `q0 >= 6` | 2.09e-7 |
| 1 | 1 | take turns, and use this step's reading: `q0 >= 6` or `q1 < 37` | 1.14e-7 |
| 1 | 2 | take turns, and remember the last answer: `q0 >= 6 \|\| q1 < 36` | 8.91e-9 |
| 2 | 0 | read both: `q0 >= 6 \|\| q1 < 36` | 8.88e-9 |

With two one-bit registers, the program acts on an answer that is one step old and is still
proved within 1.0% of the lower bound over all programs, which may read everything. The two
statements certsyn chose are:

```c
len = turn == 0 ? backlog-p(ib0) : backlog-p(ib1);
now = turn == 0 ? len >= 6 : len < 36;
see = now || last == 1;
// ... serve flow 0 if see, and otherwise with probability 0.0012 ...
last = now ? 1 : 0;
turn = 1 - turn;
```

The shapes of these programs (read one queue, take turns, take turns and remember) are listed in
the specification. The search picks the shape, the constants and the probabilities.

## 9. Checks

- The proved losses of the three finished crossbars are 2.474%, 2.650% and 5.923%. A simulator
  written by hand in Python, without Buffy, gives 2.476%, 2.656% and 5.945% over four runs of a
  million steps, with standard errors of 0.011, 0.008 and 0.020 points.
- The unit tests ([`tests/test_sketch.py`](../../tests/test_sketch.py)) compare three other
  crossbar programs with the same simulator, check that the lower bound is below every program
  tried, and check that a grammar cannot name a quantity the hardware does not offer.
- The pipeline tests ([`tests/test_pipeline.py`](../../tests/test_pipeline.py)) move single
  values of a correct layout to a stage that is too early and require `check` to object each
  time. They compile 15 programs with up to three layouts each and compare the chains. They also
  compare two crossbar programs, one and three steps late, with the simulator, and a one-read
  scheduler with a second hand-written simulator.
- The simulator gives 3.792% for the finished program that acts one step late, with a standard
  error of 0.012 points over six runs of 250,000 steps. The proved loss is 3.795%.

## 10. Limits

- One gap per sketch is searched over a grammar. Other gaps choose from a listed set of
  statements. Loops, new registers and new outputs have to be in the sketch.
- This search lists every candidate's chain state by state, so it covers sketches with up to
  some thousands of states. [`certsyn-larger-queues.md`](certsyn-larger-queues.md) describes a
  search without that list, for the crossbar and for shared buffers.
- The delay is a whole number of time steps, and counts from the start of the pass. Packets that
  pass through the pipeline twice are not modelled.
- The layout pass is greedy and does not rearrange arithmetic, so it can reject a program that
  would fit, or give a program more stages and a longer delay than it needs. Only one-bit registers are handled by computing both cases. Arrays and queue
  filters are not supported.
- `registers = 2` and `depth = 4` stand in for Domino's largest register unit. They do not
  reproduce its circuit.
- The crossbar here is small, with queues of four packets and two connections.
