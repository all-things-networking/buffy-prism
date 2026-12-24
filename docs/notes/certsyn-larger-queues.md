# Search and proofs for larger queues and more ports

The search in [`certsyn-code-holes.md`](certsyn-code-holes.md) compiles every candidate program and
lists its states, which limits the crossbar to queues of four packets. This note describes a faster
evaluator, a search that scores millions of conditions at once, programs that choose what to
remember, and proofs for switches whose states cannot be listed. The studies cover a crossbar with
up to 16 packets per queue, the admission rule of a shared buffer, traffic that changes over time,
switches with up to 10 ports, up to 32 switches that share a link, links in a row, and
the time that packets wait. Section 14 describes a checker for the certificates that is itself
verified in Lean.

| study | script | results |
|---|---|---|
| crossbar condition, 6 to 16 packets per queue | `large_search.py` | `large_search.json` |
| the same condition in slow pipelines | `late_search.py` | `late_search.json` |
| one condition for six traffic models | `many_traffics.py` | `many_traffics.json` |
| what a program remembers, and bounds for one bit per queue | `memory_study.py`, `window_study.py` | `memory.json`, `window.json` |
| admission to a shared buffer, three ports | `admission_study.py` | `admission.json` |
| traffic that changes | `range_study.py` | `ranges.json` |
| many equal ports | `ports_study.py` | `ports.json` |
| two classes of ports | `classes_study.py` | `classes.json` |
| switches that share a link | `network_study.py`, `pacing_study.py`, `clock_study.py`, `network_loss.py`, `budget_study.py`, `loss_check.py` | `network.json`, `pacing.json`, `clock.json`, `network_loss.json`, `budget.json`, `budget_margin.json`, `loss_check.json` |
| links in a row | `path_study.py` | `paths.json`, `paths_simulated.json` |
| how long packets wait | `delay_study.py` | `delays.json` |
| schedulers for a deadline | `deadline_study.py` | `deadline.json` |
| template proofs on large queues | `large_queues.py` | `large_queues.json` |
| proofs checked by a verified checker | `exact_study.py` | `exact.json` |
| the search without its scores | `ablation.py` | `ablation.json` |

The scripts are in [`experiments/certsyn/`](../../experiments/certsyn/) and the results, with the
finished Buffy programs, in [`experiments/certsyn/results/`](../../experiments/certsyn/results/).
Losses are fractions of the arriving packets. Upper bounds are rounded up and lower bounds down.

## 1. A step on the grid of queue lengths

A step of the crossbar program has two parts. First the packets arrive. Each queue gains its own
arrivals and loses what does not fit, independently of the other queues. Then the program looks at
the lengths and moves packets. The second part is a function that sends every combination of
lengths to one other combination.

[`grid.py`](../../src/certsyn/grid.py) stores a value for every register setting and every
combination of queue lengths, as one array. The arrivals become one small matrix per queue, and the
program becomes a table of target indices. Both come from the Buffy code, including any condition
the program contains. One step costs a few matrix products, and no list of states or transitions is
built.

```python
g = Grid(text, "xbar", "all")            # the program text, its method, its reward
low, high, V = g.solve(g.choose())       # proved bounds on the long-run loss per step
```

`solve` repeats V ← c + E[V after one step]. For any V, the long-run average of c lies between the
smallest and the largest change of V in one step, so the two bounds are proofs at every point of the
iteration. They include the rounding error of the last step.

The same iteration gives a bound for all programs. Leave the condition open, and let every state
take the better of the two choices:

T V(x) = c(x) + E[ min( V(next state if the condition is true), V(next state if it is false) ) ]

The smallest value of T V − V is then a lower bound on the loss of every program that fills the gap,
whatever it reads and however much it remembers. At four packets this reproduces the recorded bound
of 2.138% in 0.03 s.

## 2. A search guided by the best choices

Solving with the condition open also says, in every state, how much a wrong choice costs in the long
run if all later choices are the best ones. Call this the regret r(x, a) of choice a in state x. For
any program C, the loss is exactly

loss(C) = loss(best) + Σₓ D_C(x) · r(x, C(x))

where D_C(x) is how often C visits x. The tests check this identity to seven digits.

D_C is known only after C has been evaluated. Programs that are nearly as good visit similar states,
so the search ([`guide.py`](../../src/certsyn/guide.py)) works in rounds:

1. Score every condition with the frequencies of the programs evaluated so far.
2. Evaluate the few best ones exactly, on the grid.
3. Add their frequencies and repeat, until two rounds bring no improvement for any program size.
4. Look around the best two programs. Score every program that replaces, adds or removes one
   comparison, with the program's own frequencies and values. Evaluate the best 60, and move on as
   long as one is better.

Let w(x) = D(x) · (r(x, true) − r(x, false)). The score of a condition is the sum of w over the
states where it holds. If a and b are the truth values of two comparisons, as vectors of zeros and
ones, then:

- `a && b` scores aᵀ diag(w) b, so one matrix product scores every pair of comparisons.
- `a || b` scores the sum of the two single scores, minus that of `a && b`.
- Longer conditions join good shorter ones with the same products.
- Changing one comparison inside a larger condition changes the score by a linear amount. One
  matrix-vector product finds the best replacement out of all comparisons.

The scores only choose what to evaluate. The result for each evaluated program is a proof.

Collecting the visits of the programs found so far, and labelling them with the values of the best
choices, is the idea of [VIPER](https://arxiv.org/abs/1805.08328), which fits decision trees to a
neural policy. [dtPAYNT](https://arxiv.org/abs/2501.10126) searches for small decision trees for a
Markov decision process with guarantees on the listed model. Here the visits are exact
frequencies, the scores cover every pair of comparisons of a switch's grammar, and the result is
Buffy code with a proof.

## 3. The crossbar with larger queues

The traffic is heavier than in the code-holes note
([`xbar_large_sketch.buffy`](../../experiments/certsyn/models/xbar_large_sketch.buffy), 1.58 packets
per step for a crossbar that sends at most two), so that losses stay visible with large queues. The
search fills the condition for changing the connection with up to four comparisons.

![Proved loss relative to the lower bound](figures/certsyn/large_crossbar.png)

| packets per queue | nothing to send | empty or not | single lengths | lengths, sums, maxima | every program loses at least |
|---|---|---|---|---|---|
| 6 | 10.992% | 10.376% (1.15x) | 9.381% (1.04x) | 9.201% (1.02x) | 8.984% |
| 8 | 7.313% | 6.467% (1.23x) | 5.581% (1.06x) | 5.439% (1.04x) | 5.243% |
| 12 | 3.519% | 2.706% (1.40x) | 2.122% (1.10x) | 2.053% (1.06x) | 1.929% |
| 16 | 1.775% | 1.183% (1.67x) | 0.819% (1.16x) | 0.768% (1.08x) | 0.708% |

The last column is the lower bound over all programs. Here are the best conditions for 16 packets:

```c
// hardware "flags" (which queues are non-empty): 1.67x the lower bound
(((own1q < 1) || (oth0q + oth1q >= 2)) && (own0q < 1)) && (oth0q + oth1q >= 1)
// hardware "levels" (single lengths against constants): 1.16x
(((own0 < 7) && (oth0 + 2 * cfg >= 15)) || (own0q < 1)) && (own1 < 7)
// hardware "sums" (also sums and maxima of lengths): 1.08x
(((oth0 + 2 * cfg >= 16) || (own0q < 1)) || (oth1 + 2 * cfg >= 16)) && (max(own0, own1) < 8)
```

- Changing only when there is nothing to send, the best rule for a four-stage pipeline in the
  code-holes note, falls behind as queues grow. At 16 packets it loses 2.5 times the lower bound.
- The search scored 19 million conditions for the last row and evaluated 168 of them, in
  16 minutes.
- Every finished program is compiled by Buffy. The verifier of `certify.py` confirms the proof on
  the chain that Buffy builds, which has up to 156,061 states. The two losses differ by at most
  1.7 × 10⁻⁸.
- On the four-packet problem of the code-holes note, this search finds the same best program as the
  beam search (2.475%).

**Without the scores.** A random local search over the same conditions, with the same fast evaluator,
shows what the scores contribute. It replaces, moves, adds or removes one comparison at a time and
sometimes accepts a worse program. At eight packets, with 4 minutes per run:

| hardware | guided | random, run 1 | run 2 | run 3 |
|---|---|---|---|---|
| levels | 5.581% after 217 programs, 53 s | 5.581% after 1,775 programs, 109 s | 5.581% after 2,962 programs, 212 s | 5.635% after 336 programs, 27 s |
| sums | 5.439% after 96 programs, 26 s | 5.455% after 826 programs, 109 s | 5.538% after 1,864 programs, 227 s | 5.459% after 2,053 programs, 231 s |

On "levels" the guided search and two of the random runs end within 0.001 percentage points of each
other. The guided search needs 217 programs for that, and the random runs 1,775 and 2,962. On "sums"
the guided search ends with the best program of all runs. Step 4 of the search matters: without it,
the guided search stops at 5.643% on "levels", which every random run beats.

## 4. Larger queues and slow pipelines

A program with more stages than fit into one packet time acts late (section 7 of the code-holes
note). For every delay, this study searches for the best program with exactly that delay. Each
cell gives the best proved loss, and how late that program acts.

| packets per queue | 2 stages per packet time | 3 | 4 | 6 | 9 |
|---|---|---|---|---|---|
| 4 | 20.06% (3 late) | 18.80% (1 late) | 16.99% (on time) | 16.99% (on time) | 16.34% (on time) |
| 6 | 11.17% (3 late) | 10.60% (1 late) | 9.91% (1 late) | 9.89% (on time) | 9.21% (on time) |
| 8 | 6.64% (3 late) | 6.29% (2 late) | 5.90% (1 late) | 5.90% (1 late) | 5.46% (on time) |
| 12 | 2.63% (3 late) | 2.47% (2 late) | 2.29% (1 late) | 2.29% (1 late) | 2.06% (on time) |

The code-holes note finds, for queues of four packets, that a short program acting on time beats
longer ones acting late when a packet time has four or six stages. The first row agrees. With eight
packets or more, the better condition is worth one step of delay in both pipelines. A larger queue
absorbs the packets that arrive while the decision is under way.

## 5. One condition for several traffic models

A condition written for one traffic model can do badly under another. The study uses six models,
with loads of 0.6, 0.8, 1 and 1.1 times the original, and two in which one connection carries more
of the traffic. Every model has its own lower bound, and the search minimises the largest ratio of
loss to lower bound. The score of a condition is linear in w, so the weights of the models are
added up, and the model where the best condition does worst counts more in the next round.

| packets per queue | one condition for all six | written for load 1 | change when there is nothing to send | the condition for all six |
|---|---|---|---|---|
| 6 | 1.13x | 1.52x | 1.78x | `((own0q < 1) && (max(own0, own1) + 1 < max(oth0, oth1))) || ((oth0 + 2 * cfg >= 6) && (mine < 3))` |
| 8 | 1.42x | 2.57x | 3.58x | `((own0q < 1) && (max(own0, own1) + 1 < max(oth0, oth1))) || ((oth0 + 2 * cfg >= 6) && (max(own0, own1) < 3))` |
| 12 | 2.55x | 20.14x | 23.31x | `(((cfg >= 1) && (max(own0, own1) + 3 < max(oth0, oth1))) || (own0q + own1q < 1)) || (max(own0, own1) + 7 < max(oth0, oth1))` |

The second and third columns use the same grammar ("sums", up to four comparisons). At 12 packets,
the condition written for load 1 loses 20 times the lower bound at load 0.6, where the best possible
loss is tiny. One condition for all six stays within 2.6 times.

## 6. Programs that remember

Some hardware shows a program very little. In
[`xbar_memory_sketch.buffy`](../../experiments/certsyn/models/xbar_memory_sketch.buffy) the program
sees one bit per queue, which says whether the queue is empty. It also has a register with K
values, and two gaps:

```c
} else if (??SWITCH) {          // when to change the connection
    cfg = 1 - cfg;
    ...
??REMEMBER                      // what the register holds in the next step
```

**A table first.** [`memory.py`](../../src/certsyn/memory.py) fills both gaps with one table from
(bits, connection, register) to (change or not, next register value). For a given table it computes
exact values and visit frequencies on the grid, with one copy of the grid per register value. The
sum of frequency times value over the states behind a table entry says how good every other content
of that entry would be, to first order. The search changes the entries with the largest gains,
keeps a change only if the proved loss falls, and restarts from the best table with a few random
changes.

**Then code.** For K = 2, two conditions replace the table. They are fitted in turns with the scores
of section 2, one for the change and one for the register's next bit.

| packets per queue | no memory | 1 bit, as code | 1 bit, table | 2 bits, table | 3 bits, table | every program on this hardware loses at least |
|---|---|---|---|---|---|---|
| 4 | 16.896% (1.033x) | 16.739% | 16.555% (1.012x) | 16.412% (1.003x) | 16.399% (1.002x) | 16.362% |
| 6 | 10.375% (1.109x) | 10.023% | 9.999% (1.069x) | 9.821% (1.050x) | 9.574% (1.024x) | 9.353% |
| 8 | 6.466% (1.168x) | 6.350% | 6.308% (1.139x) | 6.306% (1.139x) | 5.960% (1.076x) | 5.536% |
| 12 | 2.706% (1.311x) | 2.652% | 2.652% (1.285x) | – | – | 2.063% |

The best code with one bit of memory for queues of six packets is:

```c
change the connection if   (((own1q < 1) || (reg >= 1)) && (own0q < 1)) && (oth0q + oth1q >= 1)
reg = (((turn >= 1) || (reg >= 1)) || (own1q < 1)) && (oth0q + oth1q >= 2) ? 1 : 0;
```

The factors compare a loss with the last column. With three bits of memory the best table is within
0.2% of what any program on this hardware can reach at four packets per queue, 2.4% at six
and 7.6% at eight.

On the lighter traffic of the code-holes note, with queues of four packets, a table without memory
loses 2.552%, with one bit 2.440% and with three bits 2.396%. Every program that sees one bit per
queue loses at least 2.374%. The best program of the code-holes note for this hardware loses
2.650%. On hardware that shows nothing about the queues, every program loses at least
5.003%, and the timer of that note loses 5.923%.

**How much could more memory help?** A lower bound that sees every length says little about this
hardware. [`window.py`](../../src/certsyn/window.py) gives a tighter one. It considers programs that
see the same bits, and in every step also learn the exact lengths from a few steps earlier. They can
do everything that a program on the real hardware can do, so a lower bound for them holds for every
program on this hardware, with registers of any size.

These stronger programs have to remember only the lengths at the start of the window, and the bits
and their own decisions since then. Given the decisions, the queues are independent, and most
combinations are impossible, because a long queue cannot look empty two steps later. A window of
six steps over queues of six packets needs 3.9 million values.

| steps in the window | 4 packets per queue | 6 | 8 | 12 |
|---|---|---|---|---|
| sees every length | 16.106% | 8.985% | 5.243% | 1.929% |
| 1 | 16.231% | 9.090% | 5.308% | 1.964% |
| 2 | 16.284% | 9.172% | 5.364% | 1.994% |
| 3 | 16.327% | 9.233% | 5.416% | 2.020% |
| 4 | 16.347% | 9.286% | 5.461% | 2.042% |
| 5 | 16.357% | 9.324% | 5.501% | 2.063% |
| 6 | 16.362% | 9.353% | 5.536% | – |

**Which bit should the hardware show?** The bit can also say "at least T packets" for a larger T. The
bound compares such designs without a search for programs:

| packets per queue | the bit says: at least | every program loses at least | best table found |
|---|---|---|---|
| 4 | 1 | 16.362% | 16.399% |
| 4 | 2 | 16.582% | 16.603% |
| 6 | 1 | 9.353% | 9.574% |
| 6 | 2 | 9.291% | 9.404% |
| 6 | 3 | 9.931% | 10.042% |

At four packets, every program that sees "at least 2" loses more than the best table found for
"at least 1", so "is it empty?" is proved to be the better bit. At six packets, "at least 3" is
proved to be worse than the other two. The bounds leave open which of 1 and 2 is better there.

## 7. Admission to a shared buffer

[`admission_sketch.buffy`](../../experiments/certsyn/models/admission_sketch.buffy) is a switch whose
three ports share a buffer of M packets. Port 0 receives bursts at twice its link rate, port 1 is
bursty and port 2 steady. For every arriving packet, the program admits it or drops it. The
specification limits the losses of ports 1 and 2 to 2% and minimises the loss of port 0.

A step holds up to six decisions, and each one sees the packets admitted before it.
[`shared.py`](../../src/certsyn/shared.py) handles this order exactly, for every combination of
lengths that fits. The limits enter the lower bound as weights on the losses of ports 1 and 2
(Lagrange multipliers), and the bound is maximised over the weights. It holds for every rule,
including rules that see the state of the traffic sources.

The search ranks each port's conditions separately, because the score of a rule is a sum over its
decisions. A second stage improves rules near the limits. It computes the rule's own long-run
values, which predict to first order how all three losses change.

![Loss of the bursty port against the buffer size](figures/certsyn/large_admission.png)

| buffer | synthesised rule | Dynamic Thresholds | every rule loses at least | synthesised above the bound |
|---|---|---|---|---|
| 12 | 26.05% | limits not met | 24.42% | 6.6% |
| 14 | 19.32% | 24.92% | 18.26% | 5.7% |
| 16 | 14.85% | 18.23% | 14.13% | 5.0% |
| 18 | 11.56% | 12.61% | 11.08% | 4.3% |
| 20 | 9.14% | 10.56% | 8.73% | 4.6% |
| 22 | 7.05% | 7.80% | 6.94% | 1.4% |
| 24 | 5.71% | 6.39% | 5.53% | 3.0% |
| 27 | 4.06% | 4.90% | 4.02% | 0.5% |
| 30 | 3.15% | 3.15% | 2.93% | 6.8% |

"Dynamic Thresholds" is the best of 343 settings, with an alpha per port from 1/4 to 16 in powers of
two. At 12 packets none of them meets the limits. The synthesised rules use at most two
comparisons per port. The rule for 24 packets is:

```c
port 0: admit if own < 22
port 1: admit if own + 4 * s < 93
port 2: admit if own + 4 * s < 95
```

It lets the bursty port take almost the whole buffer, and stops the other two shortly before the
buffer is full.

[Foschini and Gopinath](https://webee.technion.ac.il/Sites/People/cidon/PUBS/cidon_buffer-95.pdf)
studied optimal sharing policies for simpler traffic, as discussed in the linked paper by Cidon,
Georgiadis, Guérin and Khamisy. The rules here are for bursty traffic with limits per port, and
each one comes with its own proof.

## 8. Traffic that changes

The proofs so far hold for one traffic model. `fraction(..., around=0.1)` proves a loss for every
traffic whose arrival probabilities stay within ±10% of the model, even if they change in every step
and react to the state of the switch. In the iteration, the expectation over the arrivals of a queue
becomes the larger of its values at the two ends of the range. The value is linear in each
probability, so the two ends cover everything between them.

| packets per queue | range | proved for the range | the same program at the highest rates | every program at the highest rates |
|---|---|---|---|---|
| 6 | ±10% | 13.30% | 13.06% | 12.79% |
| 6 | ±20% | 17.65% | 17.06% | 16.66% |
| 8 | ±10% | 9.23% | 9.06% | 8.87% |
| 8 | ±20% | 13.47% | 13.05% | 12.84% |
| 12 | ±10% | 5.30% | 5.17% | 4.98% |
| 12 | ±20% | 9.66% | 9.29% | 8.88% |

The last column holds for the highest rates, which are one member of the range. It therefore also
bounds what any program can guarantee for the whole range.

The proof is tight. For 6 packets and ±10%, a simulated adversary that picks the traffic in every
step loses 13.32% ± 0.06, against the proved 13.30%.

**Writing a rule for the range.** The admission rules of section 7 meet their limits for the traffic
they were written for. Under ±10% they do not. The study therefore searches at the highest rates,
with limits slightly under 2%, and adjusts these until the proof for the whole range meets 2%.

| buffer | written for fixed traffic | Dynamic Thresholds | written for the range | every rule: port 0 loses at least |
|---|---|---|---|---|
| 16 | 18.53% / 4.18% / 4.13% | limits not met | 26.08% / 2.00% / 2.00% | 23.63% |
| 20 | 11.77% / 4.06% / 4.02% | 19.36% / 1.22% / 1.74% | 16.20% / 2.00% / 1.99% | 14.59% |
| 24 | 7.65% / 4.12% / 3.83% | 11.86% / 1.65% / 1.71% | 10.67% / 1.97% / 1.98% | 9.52% |

Each cell gives the proved losses of ports 0, 1 and 2, for every traffic within ±10%. A simulator of
the shared buffer that does not use certsyn agrees that the first column breaks its limits. With 20
packets and the highest rates throughout, the rule written for fixed traffic loses 11.60%, 3.83%
and 3.88%, and the rule written for the range 16.07%, 1.87% and 1.94%. With the
modelled rates, and under three patterns of changing rates, both rules lost less.

## 9. Many ports

The three-port buffer above is solved over every combination of lengths. With eight ports sharing 32
packets there are 2 × 10¹⁰ states. [`ports.py`](../../src/certsyn/ports.py) proves losses for such
switches with a certificate of a fixed form:

F = H(counts, s) + Σ over ports k of f(source on or off, number of sources on, xₖ, s)

Here xₖ is a port's queue length and s the total. The counts are the number of sources that are on,
and the number of non-empty queues with the source off and with it on. One event happens at a time.
A packet arrives, a packet leaves, or a source turns on or off.

**The check covers every state without listing them.** Fix the counts, s, and how many ports of each
kind take their next packet. The change of F plus the cost is then a sum with one term per port. The
largest sum over all lengths that add up to s comes from dynamic programming, one port after
another. The time is polynomial in the number of ports and the buffer size. For eight ports and 32
packets, a check takes about one second for one rule and three for every rule at once.

- With a rule fixed, the largest sum is an upper bound on its loss.
- With every packet free to be taken or refused, the smallest sum is a lower bound on the loss of
  every rule.

**The fit.** Linear programs over a growing set of states propose the coefficients. After each
program, the check returns the states where the bound is worst, and these join the set. Two choices
make this converge. The program aims 1% beside the best value found so far, so that many solutions
qualify and the interior-point method ends in the middle of them. Once there is a fair proof, each new
solution must stay close to it, and the distance adapts.

**Equal ports.** Every port has an on-off source with a mean rate of 0.48 packets per packet time, and
sends one packet per packet time. For each size the study simulates about 40 rules, and proves the
best one.

| ports | buffer | states | rule | simulated loss | proved loss | every rule loses at least |
|---|---|---|---|---|---|---|
| 3 | 8 | 1,320 | `own + 2 * s < 19` | 18.72% ± 0.06 | 18.90% (1.01x) | 18.27% (0.98x) |
| 4 | 12 | 29,120 | `own + 4 * s < 49` | 14.94% ± 0.06 | 15.37% (1.03x) | 14.34% (0.96x) |
| 6 | 20 | 14,734,720 | `own + 4 * s < 80` | 10.76% ± 0.06 | 11.78% (1.09x) | 10.02% (0.93x) |
| 8 | 32 | 2.0 × 10¹⁰ | `own + 4 * s < 128` | 6.89% ± 0.05 | 8.47% (1.23x) | 5.99% (0.87x) |
| 10 | 40 | 1.1 × 10¹³ | `own + 4 * s < 160` | 6.03% ± 0.05 | 7.87% (1.31x) | 4.97% (0.82x) |

All of the best rules are linear in the port's own length and the total, and close to Dynamic
Thresholds. The last column says how much any rule could still improve. For three and four ports,
Buffy builds the chain of the same switch
([`ports.buffy`](../../experiments/certsyn/models/ports.buffy)), and the verifier of `certify.py`
confirms both certificates on it.

**Two classes of ports, and a search.** `Ports` also accepts classes of ports with different
traffic and different costs per lost packet. The certificate then has one more term per class, for
the packets that the class holds. In [`classes_study.py`](../../experiments/certsyn/classes_study.py),
half of the ports receive bursts (class A) and half steadier traffic (class B), and a lost packet
of class B counts four times. The search of section 2 runs without listing states:

1. The lower-bound certificate says, in every state, how much worse it is to take a packet than to
   refuse it. This replaces the regret.
2. A simulation of the current rule replaces the exact frequencies.
3. The conditions with the best scores are simulated, and the best rule starts the next round.

| ports | buffer | take every packet | synthesised rule | Dynamic Thresholds, alpha per class | synthesised rule, proved | every rule loses at least |
|---|---|---|---|---|---|---|
| 2 + 2 | 12 | 17.51% ± 0.05 | 11.98% ± 0.04 | 12.00% ± 0.04 | 12.60% | 11.25% |
| 3 + 3 | 24 | 12.01% ± 0.05 | 6.60% ± 0.03 | 6.68% ± 0.03 | 8.28% | 4.79% |

The numbers are weighted losses. The rule found for 3 + 3 ports is `own + 2 * s < 45` for class A
and `own + 4 * s < 103` for class B. With four ports the chain can still be listed. On it the
synthesised rule loses 12.00%, the best Dynamic Thresholds 12.02%, and the best possible rule
11.81%. One alpha per class is therefore close to the best rule for this traffic, and the search
starts from a rule that takes every packet and reaches the same loss.

## 10. Several switches that share a link

The programs so far run on one switch. Here N switches each run
[`edge.buffy`](../../experiments/certsyn/models/edge.buffy), a scheduler for two flows, and flow 0
of every switch goes to one shared link that sends a fixed number of packets per step. The
scheduler decides how bursty that traffic is, and so how much buffer the link needs. The chain of
the whole network has one state for every combination of the switches' states, about
1.6 × 10²⁸ for eight switches.

[`compose.py`](../../src/certsyn/compose.py) proves bounds for the link from one contract per
program. The contract gives, for every number of steps n, the probability that the program sends k
packets in n steps, j of them in the first of these steps. It does not mention the program's
states, the other programs or the link.

**The proof.** Let Sₙ be the packets that arrive at the link in the last n steps, minus what the link
can send in n steps. The link's queue is the largest Sₙ, or zero. If it holds at least b packets,
there is a first n for which Sₙ reaches b. Hence, for b > 0,

maxₙ P(Sₙ ≥ b)  ≤  P(queue ≥ b)  ≤  Σₙ P(Sₙ ≥ b > Sₙ₋₁)

The switches are independent, so the distribution of Sₙ is a convolution of one distribution per
switch. The last event also depends on j, because Sₙ − Sₙ₋₁ is what arrives in the oldest step of the
window, minus the link's rate. A second part of the contract, an exponential bound, covers all windows
beyond a horizon, which is 500 or 1,000 steps for eight switches. The proof uses upper bounds on the
switch's stationary distribution, entry by entry, and adds bounds on the rounding errors of the
transforms.

States of a program that cannot be told apart by their future output are merged first. With
flow 0 always first, this turns 3,360 states into 82.

**What the sizes count.** The link's queue is what is left after the link has sent, and every buffer
size in this section is measured that way. In Buffy, packets that cross a connection wait in the
buffer until the next step. A Buffy buffer therefore needs room for one more step of the link, so 6
packets at a link of five packets per step mean a capacity of 11.

**Writing the scheduler for the link.** Each flow may lose at most one packet in 100,000 at its
switch. Among the programs that meet this, the search looks for the smallest link buffer for which
P(queue ≥ buffer) ≤ 10⁻⁶ is proved. A program needs one contract, whatever the number of switches.
Two sketches leave different parts open:

- `edge.buffy` leaves the condition for flow 0 to go first. If flow 1 has nothing to send, flow 0
  always goes. The search tried 135 conditions in 12 minutes.
- [`edge_pace.buffy`](../../experiments/certsyn/models/edge_pace.buffy) can also hold flow 0 back, and
  has a register whose use is open too. The search tried 302 programs in 12 minutes.

For eight switches and a link of five packets per step:

| scheduler | flow 0 goes if | the register holds | loss of flow 0 | loss of flow 1 | link buffer proved | smaller buffers proved too small | standard bound |
|---|---|---|---|---|---|---|---|
| flow 0 first | it has a packet | – | 1.8 × 10⁻¹⁴ | 2.8 × 10⁻⁵ | 55 | below 47 | 105 |
| flow 1 first | `q1 < 1` or flow 1 is empty | – | 3.1 × 10⁻⁵ | 0 | 28 | below 23 | 108 |
| synthesised | `q0 >= 38 \|\| q1 < 2` or flow 1 is empty | – | 6.8 × 10⁻⁶ | 1.9 × 10⁻¹⁰ | 28 | below 22 | 104 |
| synthesised, with a register | it has at least 1, 18, 31 or 40 packets, for `reg` = 0, 1, 2 or 3 | sends of flow 0 in a row (at most 3) | 9.8 × 10⁻⁶ | 4.2 × 10⁻⁷ | 6 | below 4 | 195 |

- "Flow 0 first" loses too many packets of flow 1, and "flow 1 first" too many of flow 0. The
  synthesised condition meets both limits with 28 packets at the link. Many other conditions do too, so
  the search is easy here and the proof is the contribution.
- The register makes the difference. The best program counts how many packets of flow 0 it has sent
  in a row, and asks for a longer queue before each further one. Flow 0 then leaves evenly, and the
  link needs 6 packets of buffer. The search finds the rule `q0 >= 13 * reg + 4` first, which needs
  9, and then moves the threshold of each register value.
- Holding packets back makes them wait at the switch. A packet of flow 0 waits 19 steps there on
  average, against 6 without the register and 1 with "flow 0 first". The specification does not
  limit the wait.
- A contract can be used again. If half of the switches run "flow 0 first" and the others the
  synthesised condition, their two contracts prove a buffer of 43 packets.

![Chance that the shared link holds many packets](figures/certsyn/shared_link.png)

The lines are proved. The dots come from a simulator that does not use certsyn, down to a chance of
2 × 10⁻⁶, below which it sees too few events.

**Wait against buffer.** The rule "flow 0 may leave if `q0 >= k * reg + 1`", with the same register,
always lets a lone packet leave. Its step k sets how evenly the packets leave. For k = 0 and k = 2,
flow 1 loses more than its limit:

| k | average wait of flow 0 at the switch (steps) | loss of flow 0 | loss of flow 1 | link buffer proved |
|---|---|---|---|---|
| 0 | 0.9 | 1.8 × 10⁻¹⁴ | 2.8 × 10⁻⁵ | 55 |
| 2 | 3.9 | 2.4 × 10⁻¹⁴ | 1.2 × 10⁻⁵ | 43 |
| 3 | 5.2 | 9.9 × 10⁻¹⁴ | 7.7 × 10⁻⁶ | 37 |
| 4 | 6.3 | 1.1 × 10⁻¹² | 5.5 × 10⁻⁶ | 33 |
| 5 | 7.3 | 1.5 × 10⁻¹¹ | 4.1 × 10⁻⁶ | 28 |
| 6 | 8.4 | 2.0 × 10⁻¹⁰ | 3.1 × 10⁻⁶ | 25 |
| 8 | 10.4 | 2.8 × 10⁻⁹ | 1.9 × 10⁻⁶ | 18 |
| 10 | 12.4 | 6.3 × 10⁻⁹ | 1.4 × 10⁻⁶ | 14 |
| 12 | 14.3 | 3.0 × 10⁻⁷ | 8.3 × 10⁻⁷ | 10 |

**More switches.** The same contracts size larger networks, here with a link whose rate grows with the
number of switches:

| switches | link rate | states of the network | flow 0 first | synthesised | with a register | independent programs without a period need at least |
|---|---|---|---|---|---|---|
| 8 | 5 | 5.1 × 10³¹ | 55 | 28 | 6 | 4 |
| 16 | 10 | 2.6 × 10⁶³ | 49 | 23 | 7 | 7 |
| 32 | 20 | 6.6 × 10¹²⁶ | 41 | 19 | 10 | 10 |

**A bound for every program.** Suppose that each flow 0 keeps its loss limit. Every switch then sends
at least 0.5 · (1 − 10⁻⁵) packets per step to the link on average, and at most one in a single step.
If the switches are independent and their chains have no period, the number that send in the same step
is at least binomial in the long run. When m of them do, m minus the link's rate packets wait, whatever
the programs are. This gives the last column. With 16 and 32 switches, the synthesised program needs
exactly as much as this bound, so no other independent programs without a period would allow a smaller
buffer. With eight switches a gap remains, from 4 to 6.

A chain has a period if it can return to a state only after a multiple of some number of steps above
one. A program that counts its steps in a cycle has one. The switches need no common clock for this.
If each counts its own steps and they start at different slots, they take turns all the same, and the
bound does not cover them.

**Taking turns.** All switches step together, so programs that count slots share a clock and can do
better. In
[`clock_study.py`](../../experiments/certsyn/clock_study.py) the register counts the eight slots of a
clock, and every switch starts at another slot. Flow 0 may leave in five of the slots, or when its
queue is long. The search picks the slots and the queue length:

| switches | link rate | common clock: link buffer proved | smaller buffers proved too small | independent programs without a period need at least |
|---|---|---|---|---|
| 8 | 5 | 5 | below 4 | 4 |
| 16 | 10 | 3 | below 2 | 7 |
| 32 | 20 | 2 | below 2 | 10 |

The best program sends in slots 0, 1, 3, 4 and 6, or when flow 0 has at least 39 packets.
Its losses are 7.1 × 10⁻⁶ and 1.6 × 10⁻⁸, and a packet of flow 0 waits 7 steps at the switch on
average, against 19 for the program without a clock. The search tried 19 programs in 6 minutes.

A clock gives a chain a period, and then the switches are independent only for a given phase of the
clock. The contract has one distribution per phase, and the bounds are averages over the phases.
`compose.py` refuses a program with a period if it is not told which variable is the clock.

**The loss of the whole network.** A link that can keep K packets after it has sent loses packets only
when it is full and more arrive. Suppose that it loses at least j packets in a step. Go back in time
from there to the last step after which it was empty, n steps ago. In the long run there is one,
because less arrives on average than the link can send. In between it held at most K packets and was
never empty. With Sₘ for the arrivals of the last m steps minus what the link can send in them,
Sₘ is then at least j for every m up to n, and Sₙ is at least K + j. Hence some n has

Sₙ ≥ K + j > Sₘ ≥ j   for all 0 < m < n,

and the packets lost per step are at most the sum of these chances over n and j. The proof keeps the
conditions for m = n − 1 and for the newest two steps, m = 1 and 2. For this, the contract of a program
also gives the packets of each of its last two steps. In long windows of large networks, the proof
only uses the newest step, or none, to keep the transforms small. For a link that keeps nothing, only
n = 1 is left, and the bound is as exact as the bounds on the switches' stationary distributions, which
are a few 10⁻⁹ too large in relative terms here.

[`network_loss.py`](../../experiments/certsyn/network_loss.py) adds the loss at the switches. It
finds the smallest K for which flow 0 is proved to lose at most one packet in 100,000 in all. The
column "by the backlog" uses the sum of P(queue ≥ K + j) for a link with unlimited space, which also
bounds the loss. It counts every step in which that link holds too much, even if nothing new arrives:

| scheduler | loss at the switch | K proved for 8, 16 and 32 switches | by the backlog | K that is enough |
|---|---|---|---|---|
| synthesised, without a register | 6.8 × 10⁻⁶ | 19, 15, 12 | 22, 17, 13 | 18, 15, 12 (simulated) |
| synthesised, with a register | 9.8 × 10⁻⁶ | 4, 6, 8 | 6, 6, 8 | 4 (simulated), 6, 8 |
| synthesised, with a clock | 7.1 × 10⁻⁶ | 1, 0, 0 | 2, 1, 0 | 1, 0, 0 |

[`loss_check.py`](../../experiments/certsyn/loss_check.py) brackets the true loss in another way. It
takes the exact joint distribution of the arrivals in the last 4 to 7 steps, and starts the link empty
for a lower limit and full for an upper one. The values in the last column without "simulated" come
from these limits, in floating point without bounds on the rounding errors. Each is the smallest K that
is enough. The proof can still be loose: with eight switches, a register and K = 3, the link loses
2.8 × 10⁻⁷ of the packets in a simulation, and the bound is 8.5 × 10⁻⁷.

**Splitting the loss budget.** The programs above were chosen for the backlog of the link.
[`budget_study.py`](../../experiments/certsyn/budget_study.py) searches for the thresholds that need
the smallest K when only the total loss of flow 0 is limited, wherever it happens. Flow 1 may still
lose at most one packet in 100,000 at its switch:

| switches | flow 0 goes if it has at least, for `reg` = 0, 1, 2 or 3 | loss at the switch | loss in all, proved | K | K proved for the program above | average wait of flow 0 (steps) |
|---|---|---|---|---|---|---|
| 8 | 1, 20, 32 or 36 packets | 2.7 × 10⁻⁶ | 3.6 × 10⁻⁶ | 3 | 4 | 21 |
| 16 | 1, 15, 24 or 28 packets | 5.8 × 10⁻⁹ | 2.0 × 10⁻⁶ | 5 | 6 | 16 |
| 32 | 1, 13, 20 or 21 packets | 7.2 × 10⁻¹¹ | 4.3 × 10⁻⁶ | 6 | 8 | 14 |

The search moves loss between the two places. With 16 and 32 switches almost all of it is at the
link, so the switches use lower thresholds, and packets of flow 0 wait less. The smaller buffers are
a real gain there. With one packet less than 6 and 8, the program above loses 1.16 × 10⁻⁵ and
1.04 × 10⁻⁵, which is over the limit.

With eight switches the gain is mainly a lower loss. The limits of `loss_check.py` put the new
program's loss with K = 3 between 2.8 × 10⁻⁶ and 3.4 × 10⁻⁶, and simulations at 2.9 × 10⁻⁶. The program
above is proved to keep the limit with K = 4. With K = 3, 1.8 × 10¹⁰ simulated steps give it
(9.990 ± 0.002) × 10⁻⁶, right at the limit. Its packets wait 19 steps, two fewer than those of the new
program.

These three values of K are the smallest possible, in the long run, for independent programs whose
chains have no period. Suppose switch i loses a share xᵢ of flow 0. It then sends
pᵢ = 0.5 · (1 − xᵢ) packets per step on average, and in the long run it sends in a given step with that
probability, whatever the others do. If m switches send in the same step, the link loses at least m
minus its rate minus K packets. The loss of the network is thus at least the average of the xᵢ plus
the average of this excess, as a share of the arrivals. When xᵢ grows, the first part grows faster
than the second one falls, because one packet less at the link saves at most one packet there. The sum
is therefore smallest if the switches lose nothing. With one packet of room less than in the table, it
is 9.7 × 10⁻⁴, 3.4 × 10⁻⁵ and 2.09 × 10⁻⁵. With the K of the table and 16 or 32 switches, the proved
losses are within 1% of the least possible loss of such programs.

These programs are fitted to the modelled traffic. If both flows send more or less than that, the
losses of flow 0 (in all, proved) and flow 1 (at the switch) are:

| traffic | 8 switches | 16 switches | 32 switches |
|---|---|---|---|
| 0.90x | 8.0 × 10⁻⁸ and 5.9 × 10⁻¹¹ | 4.0 × 10⁻⁷ and 3.6 × 10⁻¹⁰ | 4.2 × 10⁻⁷ and 1.5 × 10⁻⁹ |
| 0.95x | 4.7 × 10⁻⁷ and 9.2 × 10⁻⁹ | 8.9 × 10⁻⁷ and 3.2 × 10⁻⁸ | 1.4 × 10⁻⁶ and 8.5 × 10⁻⁸ |
| 1.00x | 3.6 × 10⁻⁶ and 8.0 × 10⁻⁷ | 2.0 × 10⁻⁶ and 1.8 × 10⁻⁶ | 4.3 × 10⁻⁶ and 3.4 × 10⁻⁶ |
| 1.02x | 1.0 × 10⁻⁵ and 4.1 × 10⁻⁶ | 2.6 × 10⁻⁶ and 7.5 × 10⁻⁶ | 6.5 × 10⁻⁶ and 1.3 × 10⁻⁵ |
| 1.05x | 6.7 × 10⁻⁵ and 3.8 × 10⁻⁵ | 4.6 × 10⁻⁶ and 5.9 × 10⁻⁵ | 1.3 × 10⁻⁵ and 8.7 × 10⁻⁵ |
| 1.10x | 1.6 × 10⁻³ and 9.8 × 10⁻⁴ | 1.2 × 10⁻⁴ and 1.3 × 10⁻³ | 4.0 × 10⁻⁵ and 1.5 × 10⁻³ |

Both limits hold with 5% and 10% less traffic. With 2% more, both are proved for 8 and 16 switches, for 8
only just (9.998 × 10⁻⁶), and with 5% more, flow 1 is above its limit in all three. A value iteration over one switch shows what is
possible at all: with 5% more traffic, some scheduler keeps the two losses at the switch below 10⁻⁵,
and with 10% more, every scheduler loses at least 4.7 × 10⁻⁵ of one flow, because the queues of the
switch are too short.

For eight switches, a short random search at 5% more traffic also let the condition read flow 1's
queue. It found this program, for which both limits are proved at all loads of the table up to 1.05x,
with K = 8:

```c
(( reg == 0 && q0 >= 1 ) || ( reg == 1 && q0 >= 17 ) || ( reg == 2 && q0 >= 32 )
   || ( reg == 3 && q0 >= 34 )) && ( q1 < 34 || q0 >= 36 )
```

**Related work.** Bounds that treat each source separately and multiply exponential moments are the
subject of stochastic network calculus. The last column of the first table is a bound of this kind,
which adds up all windows. Such bounds are known to be loose for bursty flows, and martingales give
much sharper ones
([Buffet and Duffield](https://www.cambridge.org/core/journals/journal-of-applied-probability/article/abs/exponential-upper-bounds-via-martingales-for-multiplexers-with-markovian-arrivals/0F213D33E8EFF0D6605F5C827CC0204F),
[Ciucu, Poloczek and Schmitt](https://arxiv.org/abs/1303.4114)). The contracts here use whole
distributions in place of exponential moments. That needs more arithmetic and stays close to the
simulated values. The sources are programs, and the bound is the objective of the search.
Assume-guarantee rules for probabilistic model checking
([Kwiatkowska et al.](https://www.cs.ox.ac.uk/David.Parker/papers/tacas10.pdf)) use automata as
contracts, for the probability of safety properties.

## 11. Links in a row

Traffic that has shared one link often goes on to another. The packets that leave the first link
come from switches that are no longer independent, because they waited in the same queue. Section 10
needs independent inputs, so the second link needs a contract for what the first one sends.
`Upstream` in [`compose.py`](../../src/certsyn/compose.py) derives it from the contracts of the
switches.

**The contract of a link.** Let q be what the link holds when a window of n steps opens, and A what
arrives during the window. A link with rate r sends at most

X = min(n · r, q + A)

packets in the window. Both q and A depend on the switches, and q also depends on A through the
states of the switches. Now q is the largest S_M, where S_M is what arrived in the M steps before
the window minus M · r. Take the smallest M that attains it. Then

- q + A is what arrives in one window of M + n steps, minus M · r. The programs that feed the link are
  independent, and their contracts give its distribution.
- M is the start of a burst: S_M is larger than every S_m with m < M, and no S_m with m > M is larger.
  The proof keeps these conditions for the two steps on either side of M in short windows, and for one
  step on either side in longer ones, where two would take too much memory. With eight switches, short
  means up to 79 steps, and with 16 up to 3.

Adding up the chances over M gives a bound on the distribution of X. Without the conditions, a long
burst would count once for every step at which it could have started.

The next link uses this contract in place of a switch. For its own proof it has to know how much of
X belongs to the oldest step of the window. That is at most the larger of min(r, q + a) and X − (n −
1) · r, where a is what arrives in that step.

**A link that is fed by another link.** Here the argument runs on a different sequence of arrivals. Fix the
last step of all windows, and let Y_k be the first link's X for the last k steps. Y_k grows by between 0
and r when k grows by one, so its differences are a possible sequence of arrivals. In the last k steps,
it brings at least as many packets as the first link really sent, for every k. So the queue it causes
is at least the true one, and M, the windows and the bound on the oldest step all refer to this
sequence. With M taken from the true arrivals, the bound on the oldest step would be wrong.

For windows beyond the horizon, one exponential bound covers the queues of both links together. The
contract also holds if the first link has little space and loses packets, because it then sends
less.

**Results.** All switches run the same scheduler. The first link of the first network gets the
traffic of eight switches and sends five packets per step. Its packets then share a link of ten
packets per step with eight more switches. All links are at 80% load. The table compares the bound
for the last link with 2 × 10⁸ to 10⁹ steps of a simulator written by hand
([`path_study.py`](../../experiments/certsyn/path_study.py)):

| network | scheduler | buffer for 10⁻⁶, proved | simulated | largest ratio of the chances, down to 10⁻⁶ |
|---|---|---|---|---|
| two links in a row | without a register | 19 | 17 | 3.9 |
| | with a register | 4 | 4 | 1.02 |
| the same with 32 switches, links of 10 and 20 | without a register | 15 | 14 | 2.3 |
| | with a register | 7 | 7 | 1.01 |
| two links of 5 that feed one of 15 | without a register | 15 | 12 | 6.7 |
| | with a register | 4 | 4 | 1.02 |
| three links in a row, of 5, 10 and 15 | without a register | 15 | 13 | 9.2 |
| | with a register | 4 | 4 | 1.05 |

A proof takes 4 to 10 seconds. The register spaces the packets of a switch out, so its bursts are
short, and the bounds are almost exact. Without a register the bounds are looser for rare events.
Most of that comes from the conditions on M, which only look one or two steps to either side. With several
first links, or a third link, the contracts multiply this slack. The contract of a link that is fed
by another link only uses the condition on one side.

**Limits.** The bounds are upper bounds only, so they do not say how much smaller a buffer could be.
Programs with a clock are not supported on a path, and neither is the sharper bound on lost packets.
The switches have to be independent, and every link has to be fed by switches or by links before it.
Section 15 says what an independent review of this argument covered.

## 12. How long packets wait

[`delay.py`](../../src/certsyn/delay.py) bounds the chance that a packet of flow 0 waits more than w
steps: at its switch, at the links after it, and in total. The chances are over all accepted packets
in the long run. A packet that is sent on in the step in which it came waits 0 steps. The fixed step
that a connection takes in Buffy is not counted. Queues and links are first in, first out.

**At the switch.** The proof follows one packet through the chain of the scheduler. A packet that is
the p-th in its queue leaves in the step in which the scheduler sends the p-th packet of that queue.
The result is exact, up to the small excess in the bounds on the stationary distribution.

**At a link.** If the link holds q packets after a step, those that came in that step leave within q
/ r steps, rounded up. Of the packets that come in one step, at most q − w · r wait more than w
steps. So the bounds on the queue give a bound on the average packet's wait.

**In total.** The waits at two places depend on each other. A packet that waits long at its switch
often leaves in a burst, and then waits at the link as well. If X and Y are the two waits, X + Y > w
means that X > w, or that X = w + 1 − j and Y ≥ j for some j from 1 to w + 1. The proof bounds each
of these chances by the smallest of

- P(X = w + 1 − j),
- P(Y ≥ j), and
- P(X = w + 1 − j) times a bound on Y ≥ j that holds whatever happens at the first place.

The third one needs a bound that does not depend on the packet's own scheduler. The queue bounds of
sections 10 and 11 only grow if a program sends more. So the proof lets the packet's own scheduler
send in every step. What remains depends on the other switches only. Between two links, the first
link is taken to send at its full rate.

From some j on, the proof can also use the single chance P(Y ≥ j) for all the terms together. This is
sound even for a bound at a fixed time, although the packet reaches the second link at a time that
depends on X. A link sends at most r packets per step. So if it is too full for a later j, it is also too
full for the first one, at the one fixed time that belongs to that j.

**Results.** These are the networks of section 11 and the same simulations, with 10⁹ to 4 × 10⁹
packets ([`delay_study.py`](../../experiments/certsyn/delay_study.py)). "Wait of all but 10⁻⁶" is
the smallest w for which at most one packet in a million waits longer, in steps:

| network | scheduler | wait of all but 10⁻⁴, proved (simulated) | of all but 10⁻⁶ | largest ratio of the chances, down to 10⁻⁶ |
|---|---|---|---|---|
| two links in a row | without a register | 64 (62) | 84 (83) | 1.5 |
| | with a register | 54 (53) | 60 (60) | 1.9 |
| the same with 32 switches | without a register | 62 (61) | 83 (83) | 1.1 |
| | with a register | 53 (53) | 60 (59) | 1.3 |
| two links that feed one | without a register | 63 (62) | 84 (82) | 1.7 |
| | with a register | 53 (53) | 60 (60) | 1.7 |
| three links in a row | without a register | 64 (62) | 85 (82) | 2.0 |
| | with a register | 54 (53) | 61 (60) | 2.2 |

A proof takes between 15 and 50 seconds. Almost all of the waiting happens at the switch,
where the proof is exact. That is why the totals are so close.

The register changes the shape of the waiting time. The average packet waits longer, 19 steps in
place of 6, because the program holds flow 0 back until enough packets are there. The longest waits
get shorter. The other program lets flow 1 go first while it has two packets or more, until 38 of
the 40 places for flow 0 are taken.

**A deadline as the goal.** [`deadline_study.py`](../../experiments/certsyn/deadline_study.py) writes
the scheduler for a deadline. A packet of flow 0 is in time if it leaves the shared link at most W
steps after it came to its switch. At most 1 in 100,000 packets of flow 0 may be lost, at the switch or
the link, or late. Flow 1 may lose at most 1 in 100,000 at its switch. For each size of the link's
buffer, the search looks for the program with the smallest W for which this is proved.

The register becomes the state of a small machine with up to eight states. The search writes three
things for each state: how many packets flow 0 needs to go, the next state after a send, and the next
state after any other step. It can also add a condition on the queue of flow 1. Flow 0 then waits while
that queue holds at least g packets and its own fewer than h.

The proof adds the loss at the switch, the loss at the link from section 10, and the chance of a late
packet from the bound on the total wait. A link that keeps K packets after it has sent never holds an
accepted packet for more than K / r steps, rounded up, and the proof uses this limit as well.

The search ranks its candidates by an estimate that takes about two seconds, because a full proof takes
between half a minute and five minutes. The estimate leaves out the windows of more than 250 steps and
interpolates between others. It uses two chains written by hand. One has flow 0 alone, as if flow 1 never
got in the way, and the other has both queues. For a program that reads the queue of flow 1, the losses
and the waits at the switch come from the second chain, and the traffic to the link from the first. The
search checks that both chains send about the same numbers of packets in windows of up to 40 steps. If
not, it takes everything from the second chain, which is slower. The best programs then get the full
proof, on the chain that Buffy lists. The estimate decides which programs are tried and proves nothing.
For the programs in the table, it is within 0.3 steps of the proof.

The table counts steps. "Room" is the number of packets that the link keeps after it has sent, as in
section 10. The simulations follow 1.6 to 2.5 × 10⁹ packets of flow 0 per program. For rooms 6, 16, 25
and 40, the simulated share one step before the simulated deadline is within 5% of the limit, too close to
settle the last step.

| room | deadline, proved (simulated) | average wait, simulated | share of flow 1 lost, proved |
|---|---|---|---|
| 3 | 42 (41) | 11.4 | 1.4 × 10⁻⁶ |
| 4 | 39 (37) | 9.7 | 1.8 × 10⁻⁶ |
| 5 | 37 (36) | 9.2 | 2.4 × 10⁻⁶ |
| 6 | 36 (34) | 8.2 | 2.3 × 10⁻⁶ |
| 8 | 32 (30) | 6.9 | 3.0 × 10⁻⁶ |
| 10 | 30 (28) | 5.9 | 3.6 × 10⁻⁶ |
| 12 | 28 (25) | 5.2 | 4.7 × 10⁻⁶ |
| 16 | 25 (23) | 4.2 | 6.1 × 10⁻⁶ |
| 20 | 22 (20) | 3.3 | 7.5 × 10⁻⁶ |
| 25 | 20 (18) | 2.5 | 9.9 × 10⁻⁶ |
| 30 | 18 (16) | 2.1 | 8.7 × 10⁻⁶ |
| 40 | 17 (15) | 1.3 | 8.8 × 10⁻⁶ |
| 50 | 17 (14) | 1.2 | 8.8 × 10⁻⁶ |

The two programs of section 10 with a register were written for a small buffer. They keep a deadline of
59 to 63 steps with room for 4 or 6 packets, and their average wait is 19 and 21 steps. For chances down
to 10⁻⁶, the proved share of lost or late packets is up to about 7 times the simulated one for the
programs in the table. Because this share falls quickly with the deadline, the deadlines differ by at
most three steps.

The search started from 80 programs of three kinds: those that ask for a longer queue after each send in
a row, those that send in a fixed rhythm, and those that keep a credit, like a token bucket. It also
started from the same programs with a condition on the queue of flow 1, and from the best programs of an
earlier run and of a reviewer's own search. It tried 7,803 in all. For rooms 3 to 5 it was still finding
small gains at the end. The best programs differ with the room.

- *Rooms 3 to 5.* After a pause, the first packet goes at once. A second one in a row needs between 5 and
  8 waiting packets, depending on the room, and a third one between 23 and 26.
- *Rooms 6 to 30.* The best programs keep a credit. In the program for room 20
  ([`edge_deadline_20.buffy`](../../experiments/certsyn/results/edge_deadline_20.buffy)), flow 0 may send
  six packets in a row from full credit, and only the fifth needs a second packet in the queue. The next
  two sends in a row need 3 and 10 waiting packets. After at most four steps without a send, the credit
  is full again.
- *Room 50.* The program needs no register
  ([`edge_deadline_50.buffy`](../../experiments/certsyn/results/edge_deadline_50.buffy)). Flow 0 goes
  first, unless the queue of flow 1 is full and fewer than 7 packets of flow 0 wait. Without this
  condition, flow 1 loses more than its limit. The program for room 40 is almost the same.

**Dropping by choice.** With `--drops`, the search also tries programs that drop a packet of flow 0 if
a given number of others wait at its switch. In Buffy, this is a smaller capacity for that queue. Each of
the five best programs for a room gets every limit from 10 to 36, and random changes go on from there. The
search tried 1,663 such programs. The proved bound crosses 1 in 100,000 between two steps. Compared with
the same program without a limit on its queue, dropping moves that point by less than 0.08 steps. For
room 40 this crosses a whole step: with a limit of 15 packets, the proved deadline is 16 steps (15.98) in
place of 17 (16.04). For the other rooms the deadline stays the same. The programs with the best limits drop at
most 7.1 × 10⁻⁷ of flow 0, less than a tenth of what may be lost or late.

**What no scheduler can do.** There are two limits. Both hold for any link, and for schedulers that
remember, idle, draw random numbers or know the future.

- *Schedulers that send each flow in order and drop a packet only if its queue is full* cannot keep a
  deadline below 13 steps. The p-th packet in a queue waits at least p − 1 steps. So a packet that finds
  W + 1 or more packets of its flow before it is lost or late. The scheduler that always lets flow 0
  go first keeps this queue the shortest, and for W = 12 it still has 1.02 × 10⁻⁵ of them.
- *Schedulers of every kind* cannot keep a deadline below 11 steps. They may send packets out of order
  or drop them by choice. After the arrivals of a step, at most W + 1 waiting packets can still be in
  time, because one leaves per step. So no scheduler has fewer lost or late packets than a queue with
  W + 1 places that loses what does not fit and always goes first. This queue loses 2.41 × 10⁻⁵ for
  W = 10. For W = 11 it loses 9.7 × 10⁻⁶, which is below 1 in 100,000.

At a single switch, dropping by choice does help. One such scheduler drops the packets of flow 0 that
find 13 others waiting. It lets flow 0 go unless the queue of flow 1 is full and fewer than 8 packets of
flow 0 wait. It keeps a deadline of 12 steps at the switch. It has 7.7 × 10⁻⁶ of flow 0 lost or late, and
flow 1 loses 6.9 × 10⁻⁶.

The programs in the table send in order and drop nothing by choice, so the gap between 13 and 17 steps
is open for them. For schedulers of every kind, it is the gap between 11 and 16 steps. At a single switch,
13 steps can be kept. A scheduler that lets flow 0 go if it has 8 packets or the queue of flow 1 is not
full has 6.2 × 10⁻⁶ of flow 0 late, and flow 1 loses 7.1 × 10⁻⁶. A better limit therefore has to include
the link, where the packets of eight switches meet. The search can also miss better programs.

**Limits.** The wait at the links alone is bounded less well. For the chance to wait more than one
or two steps there, the bound is up to 10 times the simulated value for two links and 16 switches,
51 times for three links, and 85 times for two links and 32 switches. The proof does not see that a
packet rarely waits at both links. The third kind of bound also needs many switches per link. With
two or three of them, a scheduler that sends all the time fills the link by itself, and the total
becomes looser. A scheduler that sends less than about one packet in 10⁹ steps is refused. Section 15
says what an independent review of this argument covered.

## 13. Templates on large queues

[`factored.py`](../../src/certsyn/factored.py) proves one kind of program with a template whose size
does not grow with the queues. The program may look at its queues only through "is it empty?", as
in `mineq < 1`. Given which queues are empty, each queue then moves on its own, and the expected value
of a product of functions of single lengths is a product of expected values. The template has 1,142
coefficients at every queue size.

| packets per queue | states | simulated loss | proved loss | time for the proof |
|---|---|---|---|---|
| 8 | 5,864 | 7.312% | 7.957% (1.09x) | 1 s |
| 12 | 26,360 | 3.518% | 4.028% (1.14x) | 24 s |
| 16 | 78,536 | 1.774% | 2.186% (1.23x) | 39 s |
| 24 | 374,696 | 0.456% | 0.698% (1.53x) | 64 s |
| 32 | 1,149,320 | 0.110% | no useful proof | 249 s |
| 48 | 5,645,384 | 0.005% | no useful proof | 264 s |

At 32 and 48 packets the linear programs do not find a useful proof within 13 rounds. The exact
iteration of section 1 handles 24 packets per queue in 21 s and 32 in 159 s, so it is the better tool
for four queues. Its table grows with the fourth power of the queue size.

## 14. A checker verified in Lean

The other modules check certificates in floating point, with a bound on the rounding error. That
leaves the checking code itself to trust. [`Certificate.lean`](../../lean/Certificate.lean) is a
checker written in Lean 4, together with a proof that whatever it accepts is true.

A certificate file holds whole numbers only: the moves of every state with their costs and
probabilities, a function F, and a bound. The checker tests the inequality of the certificate in
every state with whole-number arithmetic. The theorem `certified` says, for a file that passes:

- **The program.** Its expected cost over k transitions is at most k · bound + B, from every state.
  B does not depend on k, so the long-run average is at most the bound.
- **Every program.** The expected cost of any program over k transitions is at least
  k · bound − B. "Any program" is defined in the file as a decision after every observed history,
  with or without coin tosses, so it covers registers of any size.

The proof uses Lean's three standard axioms and no library outside Lean. What remains to be trusted
is Lean, the 80 lines that read the file and print the result, Buffy's compiler, and Storm, which
lists the chain with exact fractions. [`exact.py`](../../src/certsyn/exact.py) writes the files.

| switch | what is proved | states | bound on the loss |
|---|---|---|---|
| 4 packets, light | **every program** | 36,408 | at least 2.13831% |
| 4 packets, light | best program, "lengths" | 16,331 | at most 2.47410% |
| 4 packets, light | best program, "flags" | 7,209 | at most 2.64975% |
| 4 packets, light | best program, "blind" | 70,178 | at most 5.92264% |
| 4 packets, light | one bit per queue, one bit of memory, as code | 16,762 | at most 2.49246% |
| 4 packets, light | one bit per queue, three bits of memory | 35,498 | at most 2.39501% |
| 6 packets | **every program** | 114,400 | at least 8.98524% |
| 6 packets | best program, "flags" | 32,975 | at most 10.37543% |
| 6 packets | best program, "levels" | 34,485 | at most 9.37965% |
| 6 packets | best program, "sums" | 45,688 | at most 9.19954% |
| 6 packets | one bit per queue, one bit of memory, as code | 53,711 | at most 10.02232% |
| 6 packets | one bit per queue, three bits of memory | 136,349 | at most 9.57373% |
| 8 packets | **every program** | 278,760 | at least 5.24335% |
| 8 packets | best program, "flags" | 89,258 | at most 6.46590% |
| 8 packets | best program, "levels" | 111,640 | at most 5.57967% |
| 8 packets | best program, "sums" | 113,761 | at most 5.43791% |
| 8 packets | one bit per queue, one bit of memory, as code | 92,750 | at most 6.34897% |
| 8 packets | one bit per queue, three bits of memory | 416,185 | at most 5.95971% |
| edge switch | loss of flow 0 | 5,132 | at most 6.786 × 10⁻⁶ |
| edge switch | loss of flow 1 | 5,132 | at most 1.806 × 10⁻¹⁰ |
| edge switch with a register | loss of flow 0 | 66,734 | at most 9.714 × 10⁻⁶ |
| edge switch with a register | loss of flow 1 | 66,734 | at most 4.147 × 10⁻⁷ |

The bounds agree with those of sections 3 and 6. Storm needs up to 55 s to list a chain, and the
check takes at most 1.0 s. The proofs about the edge switch of section 10 cover the
losses at the switch. The bound for the shared link is not checked in Lean.

## 15. Checks

- **Buffy's chain.** Every finished crossbar and three-port admission program is compiled, and the
  verifier of `certify.py` checks its proof on the listed chain. The same holds for the certificates
  of the switches with three and four ports.
- **Brute force.** [`tests/test_ports.py`](../../tests/test_ports.py) compares the check of
  `ports.py` with the definition of F and of the events, over all states of four small switches,
  including two and three classes. The largest and smallest sums agree for every combination of
  counts, for one rule and for every rule.
- **Whole networks.** [`tests/test_compose.py`](../../tests/test_compose.py) compares the bounds for a
  shared link with the exact chain of small networks, built in Python and by Buffy from
  [`edge_network.buffy`](../../experiments/certsyn/models/edge_network.buffy), and with a hand-written
  simulator. For 32 switches with a common clock, another simulator finds a packet waiting in
  (4.8 ± 0.2) × 10⁻⁶ of 2 × 10⁸ steps, and the proof says at most 5.0 × 10⁻⁶.
- **Losses at a shared link.** An independent review recomputed the losses of section 10 with its own
  chain of the switch and its own code. It also compared the bounds with exact solutions in 3,532 cases
  on random small networks, and none was on the wrong side. The sharper bound on the loss came after
  that review. A second one worked out the argument on its own, compared the bound with true losses to
  60 digits in 39,680 cases on random small networks, and found none on the wrong side. It recomputed
  every buffer in the tables of network losses from hand-written chains and without transforms, except
  in the smallest part, the tail. It also derived a bound for every rounding allowance in
  `compose.py`. The allowances there follow its findings.
  [`loss_check.py`](../../experiments/certsyn/loss_check.py) brackets the losses of the finished
  programs.
- **Links in a row.** [`tests/test_path.py`](../../tests/test_path.py) compares the bounds with exact
  chains of small networks: random programs and rates, two first links, and three links in a row. None is
  below the true chance. For chances of at least 10⁻⁶, the largest ratio is 11.6. Two more tests count
  what a link sends in up to 300 and 500 steps, for senders that pace their packets and for senders that
  rarely send.
- **Waiting times.** [`tests/test_delay.py`](../../tests/test_delay.py) follows a packet through the
  exact chain of small random networks, and no bound is below the true chance. For the scheduler
  without a register, it also computes the wait at the switch from a step written by hand. The
  proved chances are above that by at most 10⁻⁸. The simulations scatter around them, within three
  standard errors.
- **Deadlines.** [`tests/test_delay.py`](../../tests/test_delay.py) also computes the exact share of lost
  or late packets for small networks whose link keeps one to four packets. No bound is below it.
  [`tests/test_deadline.py`](../../tests/test_deadline.py) compares the hand-written chains of the search
  with the one from Buffy, and Buffy's chain with a hand-written simulator. It compares the link of that
  simulator with the exact chain of a small network, and one full proof with its estimate and a
  simulation. It also checks the lower limits against the scheduler that always lets flow 0 go first and
  against one that drops packets by choice.
- **Reviews of the deadlines.** The first independent review derived the argument on its own and
  compared the bounds with exact solutions in 3,633 cases on small networks. None was below the true
  share. It found that the limit of 13 steps does not hold for schedulers that drop or reorder packets,
  and that the tests did not exercise one of the three bounds on the total wait. The second review
  covered the search. It found an estimate that ranked programs wrongly, copies of one program among the
  best ones, and changes that undid themselves, and its own search found better programs. It also
  planted 26 mistakes, and the tests missed 11 of them. The text, the search and the tests follow these
  findings, and the tests catch all 11. The programs in the table are newer than both reviews. The chain
  and the simulator that the second reviewer wrote were run on them. The chain gives the same losses, waits
  at the switch and numbers of packets sent. The simulator gives the same deadlines, except for rooms 25
  and 40, where the last step is too close to settle and it finds one step less.
- **Review of sections 11 and 12.** An independent review derived both arguments on paper and went
  through every rounding allowance in the new code. With its own code, and without Buffy, it recomputed
  every proved buffer and wait in the tables, and all agree. It compared the queue bounds with exact
  chains in 1,404 cases, and the waits in 2,027 small networks. It found one serious error: a number that
  became too small for floating point could put the contract of a link below the truth in long windows.
  For senders that never send twice in a row, that began at about 120 steps. For the two schedulers in
  the tables it would begin at about 1,000 and 2,800 steps, and their proofs use at most 500. The code
  follows the findings, and the tests cover them.
- **Rejected files.** [`tests/test_exact.py`](../../tests/test_exact.py) changes a bound, a probability
  or a next state in a certificate file, and the checker of section 14 rejects each one.
- **Identities.** [`tests/test_guide.py`](../../tests/test_guide.py) checks the regret identity, the
  scores of every pair against direct evaluation, and that the search finds the best program of the
  beam search. [`tests/test_shared.py`](../../tests/test_shared.py) checks that no rule in a large
  set beats the lower bound.
- **Simulation without certsyn.** A hand-written simulator of the shared buffer gives
  0.1193 ± 0.0016 for a synthesised rule at 18 packets, proved at 0.1190, and 0.1264 ± 0.0011 for
  Dynamic Thresholds, proved at 0.1261.
- **Changing traffic.** The tests evaluate many models inside the range and find none above the
  proved loss.

## 16. Limits

- The grid stores a value for every combination of lengths. Four queues of 16 packets are
  comfortable, and four of 32 take minutes for a fixed rule.
- The many-port proofs get looser as ports are added (1.01 times the simulated loss with three, 1.31 with 10).
  They assume equal ports within a class, one event at a time, and an admission rule that reads the
  port's own length and the total.
- With classes, a proof for the loss of one class alone is much looser than one for the weighted
  loss. In the trials it was up to 1.18 times the simulated loss with four ports, and more than 1.5
  times with six.
- The admission models of sections 7 and 9 are written in Python and compared with Buffy's chain.
  They are not read from the Buffy file, as the crossbar is.
- Scores rank conditions with estimated visits, so a search can miss the best condition. The lower
  bound says how much there is left to find.
- The checker of section 14 needs a list of the states. The proofs for many ports, for shared links
  and for hardware with one bit per queue are checked in floating point, with bounds on the
  rounding errors.
- The bounds for a shared link are averages over the long run. A program that almost never leaves a
  cycle has no period, but two switches that run it stay in step, or out of step, for a very long time,
  and the bounds say nothing about that time. The programs of `budget_study.py` forget their start
  by a factor of e every 55 to 111 steps.
- The rounding errors of the fast Fourier transforms are assumed to stay within a few units in the last
  place for each doubling of the length. The library does not guarantee this. In measurements, the
  errors are below 2% of what the proofs allow for them.
- The bound for a shared link assumes that the switches are independent, given the phase of a clock if
  they share one, and that packets reach the link in the step in which they are sent. Packets that the
  link loses are gone. Senders that repeat them or slow down are not modelled.
