# certsyn: literature that fixes the certificate design (2026-12-04)

This note backs the prototype in `src/certsyn/`. It follows the reading list of the proposal
*Certificate-Carrying Synthesis of Queueing Programs* (prob-net-perf,
`docs/proposals/certified-synthesis/`) and records only what decides the design of the first
milestone: **gate G1, certified tails within about 5x of the true ones at 10^-3 to 10^-6.**

## 1. Which certificate gives tight stationary tails?

**Average-cost (Poisson) inequality.** For a Markov chain with kernel P, a stationary
distribution pi and any function F with finite stationary mean, E_pi[PF - F] = 0. Hence, for a
cost c,

    E_pi[c]  <=  g   whenever   c(s) + (PF)(s) - F(s) <= g   for every state s.

This is the comparison theorem (Meyn & Tweedie, *Markov Chains and Stochastic Stability*, ch. 14)
and the "drift conditions bound stationary expectations" method of Glynn & Zeevi, *Bounding
stationary expectations of Markov processes* (IMS Collections 4, 2008). With c = 1{backlog >= b}
it bounds a stationary tail; with c = expected drops per step it bounds the loss rate.

**It is an LP, and its unrestricted optimum is exact.** For a finite chain, "maximise E_pi[c]
over stationary pi" is a linear program whose dual is "minimise g over (F, g) subject to the
inequality above". Strong duality makes the best F (the relative value function of c) give
exactly the stationary value. Restricting F to a template F = sum_k a_k phi_k keeps the problem an
LP in (a, g) and gives a *sound upper bound*; tightness is then a property of the template only.
LP bounds on stationary quantities of queueing networks go back to Kumar & Meyn (IEEE TAC 1996)
and Bertsimas, Paschalidis & Tsitsiklis (achievable-region LPs); Kuntz, Thomas, Stan & Barahona
(J. Chem. Phys. 2019) bound stationary distributions of chemical networks the same way.

**Why not geometric drift plus Markov's inequality.** The usual route, E[W(s')|s] <= (1 - d) W(s)
+ K with W = exp(theta V), gives P(V >= b) <= (K/d) exp(-theta b). For a queue with decay rate
theta*, d -> 0 as theta -> theta*, and optimising theta loses a factor of about e * theta* * b.
At P = 10^-6 (theta* b about 14) that is a factor of roughly 37: it fails G1 on its own. The
Bertsimas, Gamarnik & Tsitsiklis geometric bounds (Ann. Appl. Probab. 2001; MIT LIDS-P-2426, 1998)
have the right exponent but loose constants for the same reason. The Poisson-inequality form
avoids the loss because the indicator cost enters the LP directly.

**Kingman-type bounds** (Kingman 1964; martingale stochastic network calculus, Poloczek & Ciucu
2014) are tight for single queues with a sample-path service guarantee, but need a Lindley
recursion driven by a process that does not depend on the backlog. State-dependent schedulers
break that; they are the comparison baseline for the single-queue model, not the mechanism.

## 2. Templates

The relative value function of c = 1{q >= b} for a queue is, away from the boundaries, a sum of
exp(theta q) terms (theta a root of the increment's moment generating function, theta = 0
included) plus a linear part where the cost is paid. The template therefore uses, per queue,

- exponentials exp(theta (q - B)) on a fixed log-spaced theta grid (fixed theta keeps the LP
  linear; the grid replaces searching for theta*, as suggested for exponential templates by
  Wang, Sun, Fu, Chatterjee & Goharshady, PLDI 2021);
- ramps (q - k)^+ at a few knots, and boundary indicators 1{q = 0}, 1{q = B};

products of these across queues, and one copy per value of each mode variable (phases, scheduler
registers): the mode-indexed potentials of the proposal.

Two refinements were needed for deep tails (found on the single queue, where the exact tail is
known):

- **Region splits.** The relative value function of 1{q >= b} is exponential below b and close
  to linear above it. Each exponential is therefore also included restricted to each side of the
  threshold, exp(theta (q - b)) 1{q < b} and exp(theta (q - B)) 1{q >= b}, with a ramp and an
  indicator at b. Without the split, a single exponential has to fit both regions and the bound
  at 10^-6 was 10 to 600 times the true value; with it, about 1.0x. This is the guard-region
  template of the proposal, with the cost's own guard as the region.
- **A tuned decay rate.** One extra exponential per target queue, with theta chosen to minimise
  the certified bound (a log grid, then golden section). Every candidate theta gives a sound
  certificate, so this outer search only tightens the bound; it is the one-dimensional case of
  the bilinear (theta, a) problem that Wang et al. avoid by fixing theta.

Queues other than the target get a support set (emptiness, a linear term, five
exponentials): they matter to the target's value function only through how often it is served,
but that dependence must be captured. On the two-flow scheduler at P = 0.7, three exponentials
for the other queue leave flow 1's loss certificate about 7.6x above the true value; five
(rates 0.05, 0.1, 0.3, 0.5, 1) bring it to 1.6-2x, and flow 1's deep tails from up to 10x to
under 2x.
The basis is orthonormalised (SVD) before the LP, since exponentials on a theta grid are nearly
collinear.

**Coordinates from the program's guards, and where products of exponentials stop working.**
On the shared-buffer switch (`models/dt3.buffy`), a port's loss is decided by its admission
guard, which under Dynamic Thresholds (Choudhury & Hahne, IEEE/ACM ToN 1998) compares
u_i = AD q_i + AN S with AN M (S the total occupancy). An exponential template on (u_i, S)
(target u_i, split where the guard starts rejecting; S as support) is cheap and tight for
alpha <= 1: at M = 18 (1,980 states) it certifies the bursty port's loss within 1.33x in
12 s, where the three queues as coordinates give 1.08x in 93 s; at M = 30 (7,264 states)
1.3-2.1x in about 70 s per cost. For alpha >= 2 it fails: 4.2x at M = 21 and 11x at M = 30
with alpha = 4, and adding decreasing exponentials or other second coordinates does not help.

The exact relative value function h says why. With the two phases, (u_i, S) explains 99.4%
of h's stationary variance for the bursty port (98.5% for the steady port with its own u_i),
yet even an *arbitrary* function of (u_i, S, phases) certifies only within 3-3.8x: the
certificate is a worst case over states, and the few states where the split of S between the
other two ports matters decide it. Under strong sharing the ports are coupled through the
free buffer, and the certificate needs all three queues.

**Grid templates.** certsyn therefore also offers piecewise-linear certificates:
tensor-product hat functions on a grid over chosen coordinates, one copy per phase value
(`kind = "grid"` in the spec). The functions are local, so the LP is sparse and has no
rates to tune: one LP per bound. On the switch with alpha = 4 at M = 21 (6,936 states), a
grid over the three queues with knot spacing 2 (1 for the port whose loss is certified;
2,368 terms) certifies 1.40x above and 1.5x below the exact loss, in about 11 s per LP;
spacing 3 gives 4.9x, spacing 2 everywhere 2.6x. The price is size: the number of terms is
a fixed fraction of the states (about a third here), so these certificates are not compact
and the LP grows quickly; at 18,000 states one bound took more than ten minutes. Compact
certificates for strongly coupled shared state remain open; the composition of per-port
contracts through the shared free buffer is the natural next step.

**Lower bounds.** The same inequality read the other way, E_pi[c] >= min_s (c + PF - F)(s),
gives lower-bound certificates; certsyn computes them as cmax minus an upper bound of
cmax - c. A lower bound above a requirement *proves* the candidate violates it, so a search
can rule out a candidate for certain rather than for want of a certificate. On the birth-death
test chain the tuned lower bound matches the exact tail; on the switch at M = 24 the lower and
upper certificates bracket the exact loss rates within 1.5-1.8x on each side.

## 3. Search: learner and verifier

The LP can be solved on a subset of states; the verifier evaluates c + PF - F on every state and
adds the worst ones (cutting planes, i.e. the counterexample-guided learner-verifier loop of
Ravanbakhsh & Sankaranarayanan 2019 and Chatterjee et al. TACAS 2023). Soundness does not depend
on the LP solver: the certified value is *defined* as the verifier's maximum, plus a floating-point
error term. Holes in the program (Buffy constants) are searched outside the LP, one coordinate
at a time. A required cost is certified only until its bound is met, a candidate that fails a
requirement is certified no further, and only the objective is tightened. On the models here (up to a few thousand states) the LP over every state with the
dual simplex is faster than the cutting-plane loop, which starts from a random subset and needs
many rounds; the loop is used above 20,000 states.

**Lumping.** Buffy rewards count tail drops only where packets arrive, so the switch keeps a
rejected packet in its ingress buffer for one step, where the loss reward reads it, and then
discards it. The future does not read those packets: certsyn merges states that differ only
in such variables (`[lump]` in the spec) after checking exact lumpability (every state of a
class has the same probability of entering each class and the same rewards; it refuses
otherwise). A certificate F of the lumped chain lifts to F[class] on the program's own chain
with the same value. On the switch this removes 25-45% of the states.

**Sizing search.** When the objective is a hole (a buffer size), the search walks each
*variant* (an assignment of the other holes: a policy and its parameters) through the sized
hole's values in increasing order and stops at the first whose requirements are certified.
Candidates that fail are passed to the lower-bound check, so the result for a variant reads
"certified sufficient at M, proved insufficient up to M'". Variants are walked in parallel.

**Policy holes.** A policy hole is a Buffy constant used as the probability of a random draw
made at most once per time step, typically in a branch chosen by what the scheduler observes
(`models/sched3.buffy`: the probability of serving flow 0 in each of four short/long cells).
Every transition probability and reward is then affine in the holes, P(H) = P(H0) +
sum_k (H_k - H0_k) D_k. certsyn builds P(H0) and the D_k from K + 1 compilations at interior
values and checks the affine form exactly at one more random point, so a hole drawn twice in a
step (a product) or one that changes the reachable states is rejected, not approximated.

**Searching policy holes with certificates.** Three schemes, in the order tried:

1. *Alternation* (policy LP with the certificates fixed, then certificate LPs with the policy
   fixed; the proposal's learner-verifier loop). Each step keeps the other's solution valid,
   so the certified objective never increases, but it stalls: a certificate fitted to one
   policy carries no information about how the stationary distribution moves when the
   policy changes. On a toy queue with a limit on average service effort, the effort
   certificate at a uniform policy is the constant function, so with it fixed the policy LP
   must keep every service probability under the limit separately: it cannot trade effort
   between short and long queues, which is where the better policies are.
2. *A joint linearised step* (policy change and new template coefficients in one LP, the
   bilinear term dP (F_new - F_old) dropped, trust region on dP). It moves, but the dropped
   term is large because the LP is free to change F a lot, and steps are rejected until the
   trust region collapses.
3. *Dual-gradient trust-region steps* (used). The certified bound at a policy is the value of
   the certificate LP; its dual solution mu is a distribution over the states (the template's
   view of the stationary distribution), and by the envelope theorem the bound's derivative
   along hole k is mu . (dc/dH_k + D_k F). The dual comes free with the certificate LP. Each
   iteration linearises the log of every certified bound, takes the best move inside a trust
   region (a K-variable LP), certifies the trial policy, and accepts it only if the certified
   objective improves with every requirement certified. The gradient only guides: soundness
   rests on the certificates of the accepted policy, verified again on the chain Buffy
   compiles for it.

Two engineering points decide the run time. Each certificate LP over the scheduler's 3,360
states with the rich template (378 terms, needed for flow 1's loss) takes about 15 s with HiGHS
(primal or dual form, simplex or interior point; warm starts from the previous basis save at
most a factor of 2), so a trial costs one LP per cost that can bind; requirements with ample
slack keep their old certificate after a check. And a certificate's decay rate goes stale
when the policy moves: the first trial at threshold 8 lowered flow 0's tail 57-fold in exact
terms, but flow 1's loss certificate at the old rate read 1.3e-5 against an exact 7.0e-6. A
requirement that fails by up to 3x is therefore refitted (rate search, stopping at the
limit) before the trial is rejected.

The template has to see the policy's own boundaries. The four-cell scheduler changes
behaviour where either queue reaches T, so the relative value functions have a kink there on
both queues. Without a region boundary at T the certificates were 1.8-7.8x loose at good
policies, and no decay rate fixed it: at threshold 16 the search's final policy had a
certified tail 7.8x its exact value (6.1e-7) at every rate from 0.39 to 0.85, and at
threshold 8 flow 1's loss certificate read 1.8x its exact value, so every move toward the
optimum, where that requirement binds, was rejected and the search stalled after small steps.
With `[template] splits = { sched_ib0 = ["T"], sched_ib1 = ["T"] }` the same bounds are
1.13-1.37x of exact. A split on both queues multiplies the template by about 3.5 (360 to 1,260
terms), and each LP then takes 2-5 minutes, so the LPs of one trial policy run in parallel
and decay rates are fitted once (`start_fit`, `refit`, `final_fit`). Region boundaries are
mechanical to derive: they are the constants a guard compares a queue against.

Near the optimum a requirement caps the step, so halving the trust region proposes the same
policy again; certifying it again would give the same verdict, so the search skips any policy
already rejected under the current certificates. A requirement that fails narrowly at the
starting policy is refitted as at a trial; this matters when a run restarts from a policy it
reached with refitted rates, where the spec's starting rates certify flow 1's loss at 1.01e-5
against its 1e-5 limit. A requirement with no certificate yet is first certified on the
compact template (no extra splits) and kept if that is under a tenth of its limit: at
threshold 16, flow 0's loss (about 1e-11 against a 1e-5 limit) certifies at 3.6e-10 in 31 s
on the compact template, while its LP on the full template ran in HiGHS's simplex for over
an hour without finishing, past the 120 s time limit.

## 4. What the prototype does not do yet

- The verifier enumerates the module's reachable state space (built by Storm from the compiled
  JANI). The region-based symbolic encoding (Handelman/Farkas per guard region) is the next step;
  it is what lets certificates scale beyond enumeration and be parametric in a symbolic capacity.
- Contracts compose for one case, independent programs that feed one link
  ([`certsyn-larger-queues.md`](certsyn-larger-queues.md)). Longer paths, feedback and
  network-calculus envelopes are not covered.
- Number holes (a threshold, a buffer size, a policy variant) are compile-time constants
  searched by enumeration; probability holes are searched by dual-gradient steps, a local
  method (the joint problem is bilinear and the search can stop at a local optimum).
- Code holes ([`certsyn-code-holes.md`](certsyn-code-holes.md)) are conditions from a grammar and
  register updates from a list. Loops and new state are not synthesised.
- The pipeline model follows Domino and its Banzai machine (Sivaraman et al., *Packet
  Transactions*, SIGCOMM 2016): state is local to a stage, registers that depend on each other
  are updated together, and a program either fits or is rejected. Chipmunk (Gao et al., *Switch
  Code Generation Using Program Synthesis*, SIGCOMM 2020) synthesises switch code that implements
  a given program. certsyn searches for the program itself, under a performance objective, and
  uses a layout pass much simpler than Chipmunk's to decide what fits.
