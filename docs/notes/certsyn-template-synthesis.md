# How certsyn synthesises certificates from templates

This note explains, step by step, how certsyn proves an upper bound on a long-run performance
measure of a Buffy program (a backlog tail or a loss rate), and how it uses those proofs to
choose the program's holes. Every figure is computed from the two certsyn models by
[`experiments/certsyn/figures.py`](../../experiments/certsyn/figures.py); every code excerpt is
from [`src/certsyn/`](../../src/certsyn/). The sources behind the design are in
[`certsyn-literature.md`](certsyn-literature.md); how to run the tool is in
[`experiments/certsyn/README.md`](../../experiments/certsyn/README.md).

Two models are used throughout.

- **queue1**: one queue, buffer 60, batch arrivals {0: 0.45, 1: 0.30, 2: 0.25} per step (mean
  0.8), one departure per step. 60 states. Its tail decays at the rate θ* = 0.588, the positive
  root of 0.45 e^{−θ} + 0.30 + 0.25 e^{θ} = 1.
- **sched2**: two flows share a link that sends one packet per step; buffers of 40. Flow 0 is
  bursty (a two-state phase `on`, mean 0.5 packets per step), flow 1 is Bernoulli(0.35). The
  scheduler sees only which queues are non-empty; when both are, it serves flow 0 with
  probability `P`, the hole. 3,360 states.

```c
sched(buffer ib0, buffer ib1, buffer ob) {
    local int c;
    c ~ bernoulli(P);                       // P is a Buffy constant: the hole
    if (backlog-p(ib0) > 0 && (backlog-p(ib1) == 0 || c == 1)) {
        move-p(ib0, ob, 1);
    } else {
        move-p(ib1, ob, 1);
    }
}
```

## 1. The question a certificate answers

A Buffy program with fixed holes is a finite Markov chain: a state s holds every buffer's
backlog and every mode variable (phases, scheduler registers), and P(s, s') is the probability
of moving from s to s' in one time step. A *cost* c assigns a number to each state:

| cost | c(s) | long-run average E_π[c] |
|---|---|---|
| backlog tail | 1 if the backlog q(s) ≥ b, else 0 | P(q ≥ b) in steady state |
| loss | expected drops in the step taken from s (a Buffy `reward`) | drops per step |

Here π is the stationary distribution. We want a **proof** that E_π[c] ≤ g for a specific
number g, without computing π.

**The inequality.** Take any function F on the states and write (PF)(s) = Σ_s' P(s, s') F(s')
for its expected value one step later. Because π is stationary, E_π[PF] = E_π[F], so

    E_π[c] = E_π[c + PF − F] ≤ max_s ( c(s) + (PF)(s) − F(s) ) =: g(F).

The function F is the **certificate** and g(F) is its **certified value**. Three properties
make this the right form for G1:

1. **Any F is sound.** The bound holds for every F; a poor F gives a loose bound, never a
   wrong one. A certificate can therefore come from an untrusted optimiser.
2. **Checking is one sparse matrix-vector product.** The checker never needs π.
3. **The best F is exact.** Minimising g(F) over all F gives exactly E_π[c] (section 3), so any
   looseness is due to the template, not to the method.

The checker in [`certify.py`](../../src/certsyn/certify.py) computes g(F) over every reachable
state and adds a bound on floating-point rounding, so the reported value is a guaranteed
upper bound on the exact max:

```python
def verify(P, c, F):
    """Certified value of F: max_s c + PF - F, plus a floating-point error bound."""
    PF = P @ F
    r = c + PF - F                       # the residual of F at every state
    nnz = np.diff(P.indptr).astype(float)
    err = 2.0 * (nnz + 3.0) * EPS * (np.abs(P) @ np.abs(F) + np.abs(F) + np.abs(c))
    i = int(np.argmax(r + err))
    return float(r[i] + err[i]), float(err.max()), r
```

The test suite checks property 1 directly: 20 random functions F, each one's certified value
at least the exact stationary value (`test_any_function_gives_a_valid_bound` in
[`tests/test_certsyn.py`](../../tests/test_certsyn.py)).

## 2. The pipeline

```mermaid
flowchart LR
    A["Buffy program<br/>+ hole values (-D P=0.75)"] --> B["buffyc-mc<br/>--target jani"]
    B --> C["Storm<br/>reachable DTMC"]
    C --> D["kernel P,<br/>state valuations,<br/>reward vectors"]
    D --> E["cost c<br/>(tail indicator or drops)"]
    D --> F["template Φ<br/>(features × products × modes)"]
    F --> G["orthonormalise<br/>(SVD)"]
    E --> H["LP: choose a<br/>minimising max residual"]
    G --> H
    H --> I["F = Φ a"]
    I --> J["verifier:<br/>max c + PF − F<br/>+ rounding bound"]
    E --> J
    J --> K["certified value g"]
```

Two searches wrap the LP: a one-dimensional search over a decay rate θ in the template
(section 6), and the search over the program's holes (section 8). In code, the front end is
one call:

```python
from certsyn.model import build

k = build("experiments/certsyn/models/sched2.buffy", {"P": 0.75})
k.n                   # 3360 reachable states
k.var("sched_ib0")    # flow 0's backlog in every state (an integer vector)
k.var("on")           # the phase of flow 0's traffic in every state
k.rewards["drops1"]   # expected drops of flow 1 in the step taken from each state
k.cap("sched_ib0")    # 40, the declared capacity
```

## 3. What the best certificate looks like

The bound is tight when c + PF − F is the same number at every state. That happens for the
**relative value function** h, the solution of the Poisson equation

    (I − P) h = c − E_π[c],

for which the residual is exactly E_π[c] everywhere. So the template's job is to contain a
good approximation of h. For a single queue and the tail cost 1{q ≥ 20}, h looks like this:

![Exact relative value function and the certificate for P(q ≥ 20) on the single queue](figures/certsyn/relative-value.png)

The right panel shows the structure every template in certsyn is built around:

- **Below the threshold b, h grows exponentially**, at the queue's own decay rate θ* (the
  measured slope of log increments is 0.588). Intuitively, h(q) is how much more cost the queue
  will pay starting from backlog q than on average, and the chance of climbing from q to b
  falls by e^{−θ*} per packet of distance.
- **Above b, h grows linearly.** Every step spent above b costs 1, and the queue drains at a
  constant mean rate, so the extra cost is proportional to the distance to drain.
- **Near the full buffer, the boundary bends it.** Arrivals are dropped at the top, so the
  last few increments shrink.

The certificate certsyn finds (orange, dashed) lies on top of h: its certified value for
P(q ≥ 20) is 7.856e-6 against the exact 7.844e-6 (1.0015×).

## 4. The template: a dictionary of features

A template restricts F to a weighted sum of fixed functions, F = Σ_k a_k φ_k = Φa. Φ has one
row per state and one column per feature; only the K weights a are unknown. The features
mirror the structure in section 3.

### 4.1 Features of one queue

![The per-queue features: exponentials, split exponentials, ramps, indicators; and the singular values of a two-queue template](figures/certsyn/features.png)

For a queue with backlog q, capacity B and tail threshold b,
[`queue_features`](../../src/certsyn/basis.py) produces:

| family | formula | why |
|---|---|---|
| exponentials | exp(θ (q − B)) for θ on a grid | the exponential part of h |
| split exponentials | exp(θ (q − b)) 1{q < b} and exp(θ (q − B)) 1{q ≥ b} | lets F be exponential below b and something else above |
| ramps | (q − k)⁺ / B at knots k, including b | the linear part of h above b |
| indicators | 1{q ≥ b}, 1{q = 0}, 1{q ≥ B − 1} | the jump in the cost at b; the empty and full boundaries |

```python
def queue_features(q, cap, thetas, knots, splits=()):
    q = q.astype(float)
    feats, names = [], []
    for th in thetas:
        feats.append(np.exp(th * (q - cap)))                 # exp(θ(q − B))
        names.append(f"exp{th:g}")
        for k in splits:
            below = q < k
            feats.append(np.where(below, np.exp(th * (q - k)), 0.0))
            names.append(f"exp{th:g}<{k}")
            feats.append(np.where(~below, np.exp(th * (q - cap)), 0.0))
            names.append(f"exp{th:g}>={k}")
    for k in sorted(set(int(k) for k in list(knots) + list(splits))):
        if 0 <= k < cap:
            feats.append(np.maximum(q - k, 0.0) / cap)       # ramp (q − k)⁺ / B
            names.append(f"ramp{k}")
    for k in splits:
        feats.append((q >= k).astype(float))
        names.append(f"ge{k}")
    feats.append((q == 0).astype(float)); names.append("zero")
    feats.append((q >= cap - 1).astype(float)); names.append("full")
    return feats, names
```

The split at b is the cost's own guard used as a region boundary: the template is a
*piecewise* function, with one piece on each side of the guard. This is the one-dimensional
case of the guard-region templates in the proposal.

### 4.2 Several queues and modes: products and copies

With two queues, the relative value function depends on both backlogs jointly: flow 0's
future cost depends on how often it is served, which depends on whether flow 1 is backlogged.
[`build_basis`](../../src/certsyn/basis.py) therefore takes

- every single feature of every queue,
- every product of one feature of q0 with one feature of q1 (`order=2`),
- the constant 1,

and then **copies the whole set once per value of each mode variable**. For sched2 the mode
is the phase `on`, so the certificate is really two functions of (q0, q1), one per phase:

    F(q0, q1, on) = 1{on = 0} F_off(q0, q1) + 1{on = 1} F_on(q0, q1).

These are the mode-indexed potentials of the proposal. The sizes add up as follows for the
tail cost P(q0 ≥ 20):

| piece | count |
|---|---|
| features of q0 (4 rates × 3 exponentials, 4 ramps, 3 indicators) | 19 |
| features of q1 (5 exponentials, 1 ramp, 2 indicators) | 8 |
| constant + singles + products: 1 + 19 + 8 + 19 × 8 | 180 |
| × 2 phase values | **360 columns** |

The cost's target queue (here q0) gets the full feature set, with the split at the cost's
threshold. The other queue gets a smaller *support set* (emptiness, one ramp, five
exponentials), because it enters the target's value function only through how often the
target is served. That support set has to be rich enough, though: with three exponentials
instead of five, flow 1's loss certificate at P = 0.7 is 7.6× the exact value; with five it is
1.6× at the best of the rates tried.

```python
from certsyn.basis import build_basis

basis = build_basis(
    k, ["sched_ib0", "sched_ib1"],          # target queue first
    modes=["on"],                            # one copy per phase value
    thetas=[0.05, 0.3, 1.0],                 # rate grid for the target queue
    splits={"sched_ib0": [20]},              # region split at the tail threshold
    extra_thetas={"sched_ib0": [0.3866]},    # the tuned rate (section 6)
    queue_thetas={"sched_ib1": [0.05, 0.1, 0.3, 0.5, 1.0]},   # support set
    knots={"sched_ib1": [0]},
)
basis.K          # 360
basis.names[1]   # '[on=0]sched_ib0:exp0.05'
```

### 4.3 Orthonormalisation

Exponentials with nearby rates are almost the same function, so Φ is badly conditioned:
the singular values in the last panel of the figure above fall from about 10² to 10⁻⁵ and
then jump down to 10⁻¹³ and below. An LP over the raw columns returns huge cancelling
coefficients, and its reported optimum stops matching what the checker computes.
[`orthonormalise`](../../src/certsyn/basis.py) replaces Φ by an orthonormal basis Q of the
same span (SVD), dropping directions with singular value below 10⁻¹⁰ of the largest (360
columns become 288 for the scheduler). The certificate is the same kind of object, F = Q a;
only the coordinates change.

## 5. Fitting the weights: one linear program

Minimising g(F) over F = Q a is a linear program in (a, g):

    minimise g   subject to   c(s) + (P Q a)(s) − (Q a)(s) ≤ g   for every state s.

With D = PQ − Q precomputed (one sparse-dense product), the constraints are D a − g ≤ −c:

```python
def _solve_lp(D, c, rows, bound):
    K = D.shape[1]
    A = np.hstack([D[rows], -np.ones((len(rows), 1))])     # [D | −1] (a, g) ≤ −c
    obj = np.zeros(K + 1); obj[-1] = 1.0                    # minimise g
    bounds = [(-bound, bound) if bound else (None, None)] * K + [(None, None)]
    for method in ("highs-ds", "highs-ipm"):               # dual simplex, then interior point
        res = linprog(obj, A_ub=A, b_ub=-c[rows], bounds=bounds, method=method)
        if res.x is not None:
            break
    ...
    return res.x[:K], float(res.x[-1])
```

[`certify`](../../src/certsyn/certify.py) wraps this LP with the details that matter in
practice:

- **Scaling.** A tail of 10⁻⁶ is close to the solver's feasibility tolerance (10⁻⁷), so the
  cost is rescaled until the certified value is about 1, and the LP is solved again. Scaling c, a and
  g together changes nothing mathematically.
- **Breakdowns.** If both solvers fail (it happens for loss costs of 10⁻⁶ per step and
  below, before any rescaling), the cost is magnified by 10³ and the LP retried.
- **Large chains.** Above 20,000 states the LP starts on a subset of the states and adds the
  states the checker finds most violated (cutting planes). Below that, one LP over every state
  is faster.
- **The checker decides.** Whatever the LP returns, the certified value is
  `verify(P, c, F)[0]`. The LP's own optimum is reported only as `g_lp`.

**Where the bound is decided.** The certified value is the largest residual, so it is set by
the states where the template fits worst. The figure shows the residual of three certificates
for P(q ≥ 24) on the single queue, relative to the exact value:

![Residual c + PF − F of three certificates for P(q ≥ 24)](figures/certsyn/residuals.png)

- With exponentials on a fixed rate grid only (blue), a handful of states pin the residual at
  152.5× the exact value. The rest of the states have slack (drawn at the floor).
- Splitting the exponentials at b (orange) lowers the ceiling to 32.1×.
- Adding one exponential at a tuned rate (green, section 6) brings it to 1.00×. The residual
  is flat at the exact value over long stretches of states, which is what the relative value
  function would give everywhere.

The flat stretches are not an accident. The LP's dual solution is a probability distribution
over states, and it can put weight only on states where the residual reaches the maximum. If
the template contains h, π itself is a dual solution and the bound is exact.

## 6. Tuning the decay rate

The rate grid is fixed so that the problem stays an LP; the true decay rate is rarely on the
grid. certsyn adds **one extra exponential per target queue** whose rate θ is searched
outside the LP: every θ gives a complete, sound certificate, and the search keeps the one with
the smallest certified value.

![Certified bound as a function of the extra decay rate θ](figures/certsyn/theta-search.png)

For shallow thresholds (b = 12) the rate hardly matters. For deep ones the bound has a sharp
minimum at θ ≈ θ* = 0.588: at b = 27 it is 1.6× there and 30–60× elsewhere. The search is a
grid in log θ over [0.01, 3] followed by golden-section refinement around the best grid
point; for b = 20 it lands on θ = 0.5874 after 25 LPs.

```python
from certsyn.certify import certify_tuned

q = k.var("q_ib")
c = (q >= 20).astype(float)

def make_basis(th):                     # th = {"q_ib": θ}
    return build_basis(k, ["q_ib"], thetas=(0.05, 0.3, 1.0), splits={"q_ib": [20]},
                       extra_thetas={"q_ib": [th["q_ib"]]})

cert, th = certify_tuned(k.P, c, make_basis, ["q_ib"], "P(q >= 20)")
cert.g                   # 7.856e-06 (exact 7.844e-06)
th                       # {'q_ib': 0.5874...}
```

`certify_tuned` also takes `stop_below` and `give_up_above`, used by synthesis (section 8):
stop at the first certificate below a requirement, or give up when even the best grid point
is far above it.

**What each ingredient buys.** Across every threshold whose exact tail lies between
1.6 × 10⁻³ and 1.3 × 10⁻⁷:

![Certified / exact for three templates across thresholds on the single queue](figures/certsyn/ablation.png)

| template | certified / exact, b = 11 … 27 |
|---|---|
| exponentials on a fixed rate grid | 7 – 370 |
| + split at b | 1.4 – 78 |
| + split + tuned rate | 1.000 – 1.008 |

The single queue is a calibration, not a showcase: its tail is exactly geometric, so
Kingman's bound exp(−θ* b) is also exact there. The scheduler is where service depends on
the other queue's state and Kingman-type bounds do not apply.

## 7. The scheduler's certificate

On sched2 with P = 0.75, the certificate for P(q0 ≥ 20) certifies 3.61 × 10⁻⁴ against the
exact 2.46 × 10⁻⁴ (1.47×). The LP has 288 columns after orthonormalisation and 3,360 rows,
takes 33 s, and the rounding term in the certified value is 4.5 × 10⁻¹².

![The scheduler's certificate for P(q0 ≥ 20), one panel per phase](figures/certsyn/scheduler-certificate.png)

Reading the picture:

- F rises steeply once q0 passes the threshold 20 (dotted), as in the single queue.
- It is higher when flow 0's phase is on: a burst in progress means more time above the
  threshold ahead.
- It also depends on q1. When flow 1 is backlogged, flow 0 is served only with probability
  0.75, so it drains more slowly.
- F is **not unique**. Any function with the same largest residual certifies the same value,
  and the LP returns one of many. The bump around q1 ≈ 30 is where this F happens to put its
  slack, not a property of the queue.

The G1 gate ([`results/g1_gate.md`](../../experiments/certsyn/results/g1_gate.md)) certifies
every tail of both queues and both loss rates this way, at the synthesised P. The worst
certified/exact ratio among values between 10⁻⁶ and 10⁻³ is 1.65.

## 8. Synthesis: holes, requirements and an objective

A specification ([`experiments/certsyn/sched2.toml`](../../experiments/certsyn/sched2.toml))
names the holes and their candidate values, the costs, the requirements, and the objective:

```toml
program = "models/sched2.buffy"

[holes]
P = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]

[template]
queues = ["sched_ib0", "sched_ib1"]
modes = ["on"]
thetas = [0.05, 0.3, 1.0]

[[cost]]                       # flow 0's loss rate, as drops per arriving packet
name = "loss0"
reward = "drops0"
queue = "sched_ib0"
per = 0.5

# (loss1 likewise, per = 0.35)

[[cost]]                       # flow 0's backlog tail
name = "tail0"
tail = "sched_ib0"
at = 20

[[require]]
cost = "loss0"
max = 1e-5                     # (and loss1 <= 1e-5)

[objective]
minimise = "tail0"

[search]
support_thetas = [0.05, 0.1, 0.3, 0.5, 1.0]
workers = 4
give_up = 2.0
```

The searches nest like this:

```mermaid
flowchart TB
    subgraph H["hole search: coordinate-wise over candidate values, candidates in parallel"]
        direction TB
        C1["compile candidate, build kernel"] --> R["each requirement in turn:<br/>certify until below its bound"]
        R -->|"a requirement out of reach"| X["candidate rejected,<br/>nothing else certified"]
        R -->|"all met"| O["objective: certify as tightly as possible"]
    end
    subgraph T["per cost: decay-rate search"]
        direction LR
        G["log grid of θ"] --> S["golden section"]
    end
    subgraph L["per θ: one certificate"]
        direction LR
        LP["LP over template"] --> V["checker"]
    end
    R -.-> T
    O -.-> T
    T -.-> L
```

[`evaluate`](../../src/certsyn/synth.py) is the middle box. A candidate is accepted only on
the strength of its certificates, so every accepted candidate comes with proofs of its
requirements:

```python
ok = True
for c in spec.costs:
    if c.name in spec.require and c.name != spec.minimise:
        bound = spec.require[c.name]
        certs[c.name] = certify_cost(k, spec, c, grid=grid, refine=refine,
                                     stop_below=bound, give_up_above=give_up * bound)
        if certs[c.name].g > bound:
            ok = False                  # rejected; skip the remaining costs
            break
if ok:
    for c in spec.costs:
        if c.name not in certs:          # the objective (and any unconstrained cost)
            certs[c.name] = certify_cost(k, spec, c, grid=grid, refine=refine)
```

A requirement needs only *a* certificate below its bound, so its search stops at the first
one. Only the objective is tightened fully. Giving up on a requirement is a heuristic: it can
reject a candidate whose refined certificate would have been accepted, but it can never
accept a wrong one.

![Certified and exact loss rates and tail for each candidate P](figures/certsyn/synthesis.png)

What the figure shows (from the G1 gate run):

- **Left: requirements.** Raising P serves flow 0 more, so flow 0's loss (blue) falls and
  flow 1's (orange) rises.
  - Above the 10⁻⁵ line the solid certified curves track the exact dashed ones closely.
  - Below it they are deliberately loose: each certificate stopped as soon as it was under
    10⁻⁵.
  - Certified feasible: P = 0.65, 0.7 and 0.75.
  - Exact values would also allow P = 0.6, whose exact flow-0 loss (9.9 × 10⁻⁶) is just
    below the line. Its certificate, 1.18 × 10⁻⁵, is not.
- **Right: objective.** Flow 0's tail P(q0 ≥ 20) falls as P grows. Among the certified
  feasible candidates (shaded), the best is **P = 0.75**: a certified 3.61 × 10⁻⁴, against
  2.46 × 10⁻⁴ exact.
- **The same choice as exact values.** P = 0.8 truly breaks flow 1's requirement (exact
  1.2 × 10⁻⁵), so 0.75 is also the best grid value under the exact model.

From the command line:

```sh
export BUFFYC=/path/to/buffyc-mc
# one candidate: certify every cost for P = 0.75
PYTHONPATH=src .venv/bin/python -m certsyn certify experiments/certsyn/sched2.toml -D P=0.75
# the search: every candidate, then the best
PYTHONPATH=src .venv/bin/python -m certsyn synth experiments/certsyn/sched2.toml --out syn.json
```

## 9. Where things are in the code

| file | role |
|---|---|
| [`model.py`](../../src/certsyn/model.py) | compile with `buffyc-mc --target jani -D …`; build the chain with Storm; state valuations and reward vectors |
| [`basis.py`](../../src/certsyn/basis.py) | per-queue features, products, mode copies, orthonormalisation |
| [`certify.py`](../../src/certsyn/certify.py) | the checker, the LP, scaling and fallbacks, decay-rate search |
| [`synth.py`](../../src/certsyn/synth.py) | specifications, per-candidate evaluation, hole search |
| [`analysis.py`](../../src/certsyn/analysis.py) | exact stationary distribution and simulation (for comparison only, never used by certificates) |
| [`factored.py`](../../src/certsyn/factored.py) | templates of a fixed size for crossbars with large queues, checked without a list of states |
| [`ports.py`](../../src/certsyn/ports.py) | certificates for shared buffers with many ports, checked by dynamic programming |
| [`g1_gate.py`](../../experiments/certsyn/g1_gate.py) | the G1 experiment |
| [`figures.py`](../../experiments/certsyn/figures.py) | the figures in this note |

## 10. What the template approach does not cover yet

- **The general checker enumerates states.** It evaluates the residual at every reachable state. The
  templates are piecewise exponential-polynomial over guard regions, which is what a symbolic
  check per region (and a capacity B left as a parameter) would need, but that check is not
  built. Two special forms have a checker without a list of states, described in
  [`certsyn-larger-queues.md`](certsyn-larger-queues.md).
- **Number holes are searched on a grid,** one coordinate at a time. Holes and template weights
  are not optimised jointly. Holes filled with code are described in
  [`certsyn-code-holes.md`](certsyn-code-holes.md).
- **One module at a time.** A template certificate bounds stationary quantities of one module.
  Contracts for several programs that share a link are described in
  [`certsyn-larger-queues.md`](certsyn-larger-queues.md) and do not use templates.

To regenerate the figures:

```sh
BUFFYC=/path/to/buffyc-mc .venv/bin/python experiments/certsyn/figures.py
```
