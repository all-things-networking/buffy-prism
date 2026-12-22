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

## 7. Results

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

The lower bound over all programs is 2.138%. The three programs are 1.16x, 1.24x and 2.77x
above it. The bound allows programs that see every queue separately, and the grammar offers only
the sums `mine` and `other`.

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

## 8. Checks

- The proved losses of the three finished crossbars are 2.474%, 2.650% and 5.923%. A simulator
  written by hand in Python, without Buffy, gives 2.476%, 2.656% and 5.945% over four runs of a
  million steps, with standard errors of 0.011, 0.008 and 0.020 points.
- The unit tests ([`tests/test_sketch.py`](../../tests/test_sketch.py)) compare three other
  crossbar programs with the same simulator, check that the lower bound is below every program
  tried, and check that a grammar cannot name a quantity the hardware does not offer.

## 9. Limits

- One gap per sketch is searched over a grammar. Other gaps choose from a listed set of
  statements. Loops, new registers and new outputs have to be in the sketch.
- Every candidate's chain is listed state by state, so the search covers sketches with up to
  some thousands of states.
- The hardware model counts comparisons and limits what the code reads. It has no model of
  pipeline stages, memory accesses per packet or timing.
- The crossbar is small: queues of four packets, two connections.
