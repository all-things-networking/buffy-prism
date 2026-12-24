# certsyn: types for what a decision sees, and lower bounds for networks

This note describes the checker in [`views.py`](../../src/certsyn/views.py), the lower bounds for networks in
[`floors.py`](../../src/certsyn/floors.py), and their Lean proofs. The typing rules and the theorems are written
out in the proposal, in `observation-types.md` and `soundness.md` of prob-net-perf.

## 1. The type of a value

Every value of a Buffy method gets a view and a stage. The view says, for every queue and label, how many steps
old the newest observation is that the value may depend on. A label is the length of the queue or a bit "at
least k packets". The stage says after how many pipeline stages the value is ready.

```python
from certsyn.views import infer, show, view, check
from certsyn.pipeline import Hardware

t = infer(text, "xbar")          # a finished program
show(t.acting())                 # what its sends see when they are carried out
check(text, "xbar", Hardware(depth=8, pace=4), delay=0, sees=view(QUEUES, length=0))
# ['a decision is ready after stage 8, with a delay of 0 it has to be ready after stage 4']
```

- Combining two values keeps the smaller age of every label.
- Reading a register adds one step to the view of what was written to it.
- Comparing a length with a constant k only shows bits "at least k" or "at least k + 1".
- A decision may be carried out up to d steps late. It then has to be ready after (d + 1)·p stages, if p stages
  take one step.

The checker finds the types of all sixteen recorded pipeline programs. Their stages, reads, register limits and
delays are the ones that the layout pass recorded. The two share only the parser.

`export` writes a program and its types as numbers. The checker in
[`lean/Observation.lean`](../../lean/Observation.lean) reads them, finds the views and the stages itself, and
accepts the program if they fit the claims. It is proved that the decisions of an accepted program depend on
nothing outside their view (`depends`) and are ready when they are carried out (`in_time`). The limits on memory
ports, on registers per stage and on chained operations are checked in Python only.

## 2. Floors of types

A `Floor` is a proved lower bound on the loss of every program with a given delay and view. `reject` looks for a
floor above the loss limit that covers a type. A floor covers all types with the same delay that see less. It
covers other delays if the sketch looks at the queues only through its gap (`blind`).

For the crossbar with a limit of 3% lost packets, one floor of 3.038% rejects nine of twelve hole types:

| The decision sees | in time | 1 step late | 2 steps late |
|---|---|---|---|
| every length | 2.138% | 3.038% | 3.677% |
| whether each queue is empty | 2.359% | 3.585% | 4.221% |
| whether each queue holds at least 2 packets | 2.326% | 3.164% | 3.871% |
| nothing | 4.575% | 4.575% | 4.575% |

The table shows the best floor of each type
([`results/types.json`](../../experiments/certsyn/results/types.json)).

`models/peek_sketch.buffy` is a sketch that looks at the queues itself. The best program in time loses 6.154%
there, and the best one that acts a step late 5.548%. The checker refuses to carry the first number over to late
programs.

## 3. Lower bounds for networks

Modules send packets to links, and links may feed other links. Each module has a floor f, x packets offered per
step on each output, and at most one packet per step on each output. A link sends up to `rate` packets per step
and keeps up to `room` of the others.

Let Φ(d) be what the links lose in one step if they were empty and the modules send d. Every program of the
given types gives the network a loss per step of at least

    sum of the floors + E Φ(independent coins with chances x - f).

The reasons are short. A link that already holds packets loses at least as much as an empty one. One more packet
raises Φ by at most 1, so a module cannot gain by losing packets on purpose. Modules that share nothing send
independently.

```python
from certsyn.floors import read
net = read(tomllib.load(open("experiments/certsyn/xbar_network.toml", "rb")))
net.loss()                       # packets lost per step, at least
net.holds("x", 1)                # share of steps after which link x holds a packet, at least
net.least_rooms(limit)           # the room that every link needs, even if the others never lose a packet
net.problems                     # why the bound does not apply
```

The bound is an average over the steps at which the modules start. It holds for every start if no module has a
period. Two programs that send in every second step can take turns if they start one step apart, and lose
nothing. `problems` lists modules with a common clock and outputs of one module that meet again.

[`lean/Network.lean`](../../lean/Network.lean) proves the bound for trees of links and for any number of
modules. It assumes that the modules are independent, and that each of them sends or loses every packet that it is
offered. `problems` can only find shared clocks that the table names.

## 4. Results

`experiments/certsyn/floors_study.py` compares these bounds with proved upper bounds for finished programs
([`results/floors.json`](../../experiments/certsyn/results/floors.json)).

**The smallest buffers of a network.** Edge switches share links in a row or in a tree. At most 1 in 100,000
packets of flow 0 may be lost at all switches and links together.

| Network | Room needed at each link | Loss with one packet less, at least | Loss with these rooms |
|---|---|---|---|
| 8 switches on a link of 5, then 8 more on a link of 10 | 3, 3 | 17.7 in 100,000 | at most 0.312 in 100,000 |
| 16 on a link of 10, then 16 more on a link of 20 | 5, 4 | 1.71 in 100,000 | 0.502 to 0.508 in 100,000 |
| two links of 5 with 8 each, then 8 more on a link of 15 | 3, 3, 3 | 4.29 in 100,000 | at most 0.326 in 100,000 |
| 8 on a link of 5, 8 more on one of 10, 8 more on one of 15 | 3, 3, 3 | 5.84 in 100,000 | at most 0.520 in 100,000 |

Programs that send at most one packet per step, share no clock and have no period cannot do with less room at
any link, even if all other links have unlimited space. The programs that `budget_study.py` wrote for a single
link are proved to work with exactly these rooms. The third column gives the link for which one packet less does
the least harm.

**The queue at the last link.** With unlimited space and the scheduler that paces its packets, the lower and the
upper bound for the chance that the last link holds b packets differ by a factor of at most 1.13. This covers
every b that one step can reach from empty links. The next size up is held in at most 4 of 100 million steps.

**Types in a network.** Eight crossbars with two outputs each share two links of 5 packets per step that keep 1
packet (`xbar_network.toml`). At most 3.2% of the packets may be lost.

| The decision sees | One crossbar | The network | Verdict |
|---|---|---|---|
| every length, in time | 2.138% | 2.353% | open, and a finished program is proved to lose at most 2.967% |
| every length, 1 step late | 3.038% | 3.228% | rejected only by the network |
| at least 2 packets, 1 step late | 3.164% | 3.351% | rejected only by the network |
| empty or not, 1 step late | 3.585% | 3.761% | rejected |

## 5. Checks

- [`tests/test_views.py`](../../tests/test_views.py) runs random programs on random histories. No value changes
  with an observation outside its view, and no age can be raised. It compares the stages of 1,000 random programs
  with the layout pass and runs the exported programs. The Lean checker accepts the recorded programs and
  about 270 random ones, and rejects them if they claim one stage less per step or, for the recorded ones, views
  that are too old.
- [`tests/test_floors.py`](../../tests/test_floors.py) solves 500 random networks exactly, as one chain. No
  bound is above the true loss or the true share of steps. For links that keep nothing, the bound is the true
  loss.
- `network_sim.c` is a simulator written by hand. It runs the finished programs in the four networks with limited
  buffers (`floors_study.py --simulate 150`). The table shows losses in a million packets of flow 0.

| Network | Simulated, with the standard error | Proved |
|---|---|---|
| two in a row, 16 switches | 2.81 ± 0.01 | at most 3.12 |
| two in a row, 32 switches | 5.078 ± 0.011 | 5.021 to 5.078 |
| two first links | 2.85 ± 0.02 | at most 3.26 |
| three in a row | 2.77 ± 0.02 | at most 5.20 |

With 32 switches the proved upper limit is 5.07705, so the true loss is very close to it. The ten runs for this
network together have 149 billion packets.

## 6. Limits

- Φ looks at one step. If a link can keep everything that one step can bring in excess of its rate, the bound is
  only the sum of the floors. For larger rooms it says nothing about the links.
- The bound covers loss and queues. Limits on waiting times still cover the switch alone.
- Links must form trees with independent inputs. Loops, common clocks and flows that split and meet again are
  refused.
- The floors of partial views, modules without a period, and modules with several packets per step are proved on
  paper only.
