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

## 4. What the prototype does not do yet

- The verifier enumerates the module's reachable state space (built by Storm from the compiled
  JANI). The region-based symbolic encoding (Handelman/Farkas per guard region) is the next step;
  it is what lets certificates scale beyond enumeration and be parametric in a symbolic capacity.
- Composition of module contracts and network-calculus envelopes is not started.
- Holes are compile-time constants searched by grid; the bilinear policy/certificate alternation
  is not implemented.
