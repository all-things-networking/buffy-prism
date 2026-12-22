"""Certificates for a shared buffer with many ports, checked one port at a time.

N equal ports share a buffer of M packets. Every port has an on-off source and sends at a constant
rate. Events happen one at a time (a packet arrives, a packet is sent, a source turns on or off),
each at its own rate. An admission rule takes or refuses each arriving packet. The number of
states grows exponentially with N, so the chain cannot be listed for many ports.

Both certificates have the form

    F = H(on, a, b, s) + sum over the ports k of f(p_k, on, x_k, s).

Here p is the phase of a port, x its queue length, and s the total. `on` counts the sources that
are on, and a and b the non-empty queues with the source off and on. An event at one port moves
s, and with it the term of every port. The rate of such moves follows from a, b and the numbers
of ports, by phase, that take their next packet. So once `on`, s and the number of ports of each
kind are fixed, the drift of F plus the cost is a sum over the ports. The kind of a port is its
phase, whether its queue is empty, and whether it takes its next packet. The extreme value over
all queue lengths that add up to s comes from dynamic programming over the ports. The time is
polynomial in N and M.

- Upper bound for one rule: the largest drift plus cost over all states.
- Lower bound for every rule: the smallest drift plus cost over all states, where each arriving
  packet is taken or refused, whichever makes the sum smaller.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import product

import numpy as np

from .factored import minimax

EPS = np.finfo(float).eps


@dataclass
class Ports:
    N: int
    M: int
    arrive: tuple = (0.2, 1.6)             # packets per unit of time with the source off, on
    send: float = 1.0
    up: float = 0.03                       # rates of turning on and off
    down: float = 0.12
    degree: int = 3                        # of the monomials in (on, a, b)
    rates: tuple = (0.15, 0.4, 1.0)        # of the exponentials in the total s

    def __post_init__(self):
        on = self.up / (self.up + self.down)
        self.load = self.N * ((1 - on) * self.arrive[0] + on * self.arrive[1])   # packets offered
        self.clock = self.N * (max(self.arrive) + self.send + self.up + self.down)
        self.contexts = [(on, a, b) for on in range(self.N + 1)
                         for a in range(self.N - on + 1) for b in range(on + 1)]
        # Numbers of busy ports: off and taking, off and refusing, on and taking, on and refusing.
        self.shapes = [z for z in product(range(self.N + 1), repeat=4) if sum(z) <= self.N]
        # The functions F is made of: H is a sum of products of a monomial in (on, a, b) and a
        # function of s, and f, for each phase, of a power of `on` and either any function of x or
        # a product of a function of x and one of s.
        s, M = np.arange(self.M + 1.0), self.M
        self.S = np.array([np.ones(M + 1), s / M, (s / M) ** 2, s == M, s == M - 1,
                           *(np.exp(r * (s - M)) for r in self.rates),
                           np.exp(-0.4 * s)], dtype=float)
        self.powers = [z for z in product(range(self.degree + 1), repeat=3)
                       if sum(z) <= self.degree]
        self.split = len(self.powers) * len(self.S)
        X = np.array([s / M, (s / M) ** 2, s == 0, np.exp(-0.3 * s), np.exp(-s),
                      np.exp(0.2 * (s - M)), np.exp(0.6 * (s - M))], dtype=float)
        joint = np.array([s / M, s == M, *(np.exp(r * (s - M)) for r in (0.2, 0.6))], dtype=float)
        self.V = np.concatenate([np.repeat(np.eye(M + 1)[:, :, None], M + 1, axis=2),
                                 np.einsum("xi,us->xuis", X, joint).reshape(-1, M + 1, M + 1)])
        self.K, self._cases = self.split + 2 * 3 * len(self.V), (None, None)

    def rule(self, admit) -> np.ndarray:
        """The rule admit(x, s) as a table; a full buffer refuses every packet."""
        x, s = np.indices((self.M + 1, self.M + 1))
        ok = np.broadcast_to(np.asarray(admit(x, s), dtype=bool), x.shape).copy()
        ok[:, self.M] = False
        return ok

    def longest(self, admit) -> int:
        """No queue grows beyond this under the rule."""
        if admit is None:
            return self.M
        x, _ = np.nonzero(np.triu(admit))
        return int(x.max()) + 1 if len(x) else 0

    def _counts(self, on, a, b):
        o, a, b = (np.asarray(v) / self.N for v in (on, a, b))
        return np.array([o ** i * a ** j * b ** k for i, j, k in self.powers])

    def _on(self, on):
        o = np.asarray(on) / self.N
        return np.array([np.ones_like(o), o, o * o])

    def tables(self, v):
        """(H[on, a, b, s], f[p, on, x, s]) for the coefficients v."""
        k = np.arange(self.N + 1)
        on, a, b = (z.ravel() for z in np.meshgrid(k, k, k, indexing="ij"))
        H = self._counts(on, a, b).T @ (v[:self.split].reshape(len(self.powers), -1) @ self.S)
        f = np.einsum("pow,oj,wxs->pjxs", v[self.split:].reshape(2, 3, -1), self._on(k), self.V)
        return H.reshape(self.N + 1, self.N + 1, self.N + 1, -1), f

    # --- the check --------------------------------------------------------------------------------

    def _shares(self, H, f):
        """What a port with x packets adds to the drift of F, as tables over (p, on, x, s): when
        a source turns on or off, when s grows or shrinks by one packet of any port, and when
        the port itself takes or sends a packet."""
        N, on = self.N, np.arange(self.N + 1)[:, None, None]
        more, less = np.zeros_like(f), np.zeros_like(f)
        more[:, :-1], less[:, 1:] = f[:, 1:] - f[:, :-1], f[:, :-1] - f[:, 1:]
        turn = np.zeros_like(f)
        turn[0, :-1] = self.up * (f[1, 1:] - f[0, :-1])
        turn[1, 1:] = self.down * (f[0, :-1] - f[1, 1:])
        for p in (0, 1):
            turn[p] += self.up * np.maximum(N - on - (p == 0), 0) * more[p]
            turn[p] += self.down * np.maximum(on - (p == 1), 0) * less[p]
        grow, shrink, take, send = (np.zeros_like(f) for _ in range(4))
        grow[..., :-1] = f[..., 1:] - f[..., :-1]
        shrink[..., 1:] = f[..., :-1] - f[..., 1:]
        take[:, :, :-1, :-1] = f[:, :, 1:, 1:] - f[:, :, :-1, 1:]
        send[:, :, 1:, 1:] = f[:, :, :-1, :-1] - f[:, :, 1:, :-1]
        return H, turn, grow, shrink, take, send

    def cases(self, shape, admit):
        """(on, i, j, s): all cases with these numbers of busy ports. i and j empty queues, with
        the source off and on, take their next packet."""
        (a1, a0, b1, b0), M, out = shape, self.M, []
        a, b = a1 + a0, b1 + b0
        for on in range(b, self.N - a + 1):
            off = self.N - on - a
            if admit is None:
                out += [(on, i, j) for i in range(off + 1) for j in range(on - b + 1)]
            else:
                out += [(on, off, on - b), (on, 0, 0)] if off + on - b else [(on, 0, 0)]
        s = np.arange(a + b, M + 1) if a + b else np.zeros(1, int)
        on, i, j = (np.repeat(z, len(s)) for z in np.array(out).T)
        s = np.tile(s, len(out))
        if admit is None:
            ok = (s < M) | (a1 + b1 + i + j == 0)
        else:                                          # every empty queue does what the rule says
            idle = self.N - a - b
            ok = (i + j > 0) == (admit[0, s] & (idle > 0))
            x = np.arange(M + 1)[:, None]
            need, room = np.zeros(M + 1), np.zeros(M + 1)
            busy = (x > 0) & (x <= self.longest(admit))
            for n, mine in ((a1 + b1, busy & admit), (a0 + b0, busy & ~admit)):
                if n:
                    need += n * np.where(mine, x, np.inf).min(axis=0)
                    room += n * np.where(mine, x, -np.inf).max(axis=0)
            ok &= (need[s] <= s) & (s <= room[s])
        return tuple(z[ok] for z in (on, i, j, s))

    def _parts(self, shares, shape, case, admit, cap):
        """(constant, parts): the drift plus the cost is the constant, which includes the empty
        queues, plus one share per busy port. `parts` has (shares by case and length, number of
        ports), and -inf (inf without a rule) for lengths that do not belong."""
        H, turn, grow, shrink, take, send = shares
        (a1, a0, b1, b0), (on, i, j, s), lam = shape, case, self.arrive
        a, b, N, bad = a1 + a0, b1 + b0, self.N, np.inf if admit is None else -np.inf
        up, down = np.minimum(s + 1, self.M), np.maximum(s - 1, 0)
        more, less = np.minimum(on + 1, N), np.maximum(on - 1, 0)
        base = H[on, a, b, s]
        rise, fall = lam[0] * (a1 + i) + lam[1] * (b1 + j), self.send * (a + b)

        def common(p):
            """The share of a port without its own packets, by case and length."""
            z = turn[p, on, :, s] + rise[:, None] * grow[p, on, :, s]
            return z + fall * shrink[p, on, :, s]
        const, parts = np.zeros(len(s)), []
        for p, idle, taking, busy in ((0, N - on - a, i, (a1, a0)), (1, on - b, j, (b1, b0))):
            flip, to = (self.down, less) if p else (self.up, more)
            one = (a, min(b + 1, N)) if p else (min(a + 1, N), b)
            z = common(p)
            const += idle * (z[:, 0] + flip * (H[to, a, b, s] - base))
            const += lam[p] * (idle - taking + taking * (
                take[p, on, 0, s] + H[on, one[0], one[1], up] - base))
            if not sum(busy):
                continue
            swap = (min(a + 1, N), b - 1) if p else (a - 1, min(b + 1, N))
            z = z + (flip * (H[to, swap[0], swap[1], s] - base))[:, None]
            left = np.repeat((H[on, a, b, down] - base)[:, None], self.M + 1, axis=1)
            left[:, 1] = H[on, a - (p == 0), b - (p == 1), down] - base         # it empties
            z = z + self.send * (send[p, on, :, s] + left)
            z[:, 0] = z[:, cap + 1:] = bad
            for n, takes in zip(busy, (True, False)):
                if n:
                    own = lam[p] * (take[p, on, :, s] + (H[on, a, b, up] - base)[:, None]) \
                        if takes else lam[p]
                    if admit is not None:
                        own = np.where(admit[:, s].T == takes, own, bad)
                    parts.append((z + own, n))
        return const, parts

    @staticmethod
    def _join(A, B):
        """max over a + b = r of A[a] + B[b], for every row."""
        out, n = np.full_like(A, -np.inf), A.shape[1]
        for b in range(n):
            np.maximum(out[:, b:], A[:, :n - b] + B[:, b:b + 1], out=out[:, b:])
        return out

    def _extreme(self, shares, shape, case, admit, cap):
        """The largest drift plus cost in every case (without a rule, minus the smallest)."""
        if not len(case[0]):
            return np.zeros(0)
        const, parts = self._parts(shares, shape, case, admit, cap)
        sign, total = -1.0 if admit is None else 1.0, None
        for A, n in parts:
            A = sign * A
            while n:                                   # n ports with this share, by doubling
                if n & 1:
                    total = A if total is None else self._join(total, A)
                n >>= 1
                if n:
                    A = self._join(A, A)
        return sign * const + (0.0 if total is None else total[np.arange(len(total)), case[3]])

    def check(self, v, admit=None, threads: int = 2):
        """(bound, worst). With a rule: a proved upper bound on the packets it loses per unit of
        time. With `admit` None: a proved lower bound on the packets that every rule loses.
        `worst` has the largest drift plus cost of every case, for each shape (for the lower
        bound, minus the smallest)."""
        (H, f), cap = self.tables(v), self.longest(admit)
        shares, key = self._shares(H, f), None if admit is None else admit.tobytes()
        if self._cases[0] != key or self._cases[1] is None:
            self._cases = key, [self.cases(z, admit) for z in self.shapes]
        with ThreadPoolExecutor(threads) as pool:
            worst = list(pool.map(lambda z: self._extreme(shares, *z, admit, cap),
                                  zip(self.shapes, self._cases[1])))
        size = np.abs(H).max() + self.N * np.abs(f).max() + 1
        top = max(float(w.max()) for w in worst if len(w))
        top += 100 * EPS * self.N * self.clock * size
        return (-top if admit is None else top), worst

    def lengths(self, v, admit, shape, case):
        """(P, X, take): for the given cases, phases and lengths of all ports that attain the
        extreme, and which ports take their next packet. The ports with the source off come
        first, and the empty queues first within a phase."""
        sign, n = -1.0 if admit is None else 1.0, self.M + 1
        _, parts = self._parts(self._shares(*self.tables(v)), shape, case, admit,
                               self.longest(admit))
        (a1, a0, b1, b0), (on, i, j, s) = shape, case
        rows, best, back = np.arange(len(s)), None, []
        for A, count in parts:
            for _ in range(count):
                if best is None:
                    best = sign * A
                    continue
                both = np.full((len(s), n, n), -np.inf)          # [r, y]: the new port has y
                for y in range(n):
                    both[:, y:, y] = best[:, :n - y] + sign * A[:, y:y + 1]
                back.append(both.argmax(axis=2))
                best = both.max(axis=2)
        busy = a1 + a0 + b1 + b0
        Y, r = np.zeros((len(s), busy), int), s.copy()
        for k in range(busy - 1, 0, -1):
            Y[:, k] = back[k - 1][rows, r]
            r -= Y[:, k]
        if busy:
            Y[:, 0] = r
        k, a, b = np.arange(self.N), a1 + a0, b1 + b0
        P = (k >= self.N - on[:, None]).astype(int)
        X, take, off = np.zeros(P.shape, int), np.zeros(P.shape, bool), self.N - on
        for q in range(busy):                          # the place of each busy port
            at = off - a + q if q < a else self.N - b + q - a
            X[rows, at] = Y[:, q]
            take[rows, at] = q < a1 or a <= q < a + b1
        take |= (k < i[:, None]) | ((k >= off[:, None]) & (k < (off + j)[:, None]))
        return P, X, take

    def value(self, v, P, X):
        """F in the given states."""
        return self._features(P.astype(int), X.astype(int)) @ v

    # --- linear programs --------------------------------------------------------------------------

    def _features(self, P, X):
        n, on, s, busy = len(X), P.sum(axis=1), np.minimum(X.sum(axis=1), self.M), X > 0
        c = self._counts(on, (busy & (P == 0)).sum(axis=1), (busy & (P == 1)).sum(axis=1))
        h = np.einsum("cn,sn->ncs", c, self.S[:, s]).reshape(n, -1)
        f, O, i = np.zeros((n, 2, 3, len(self.V))), self._on(on).T[:, :, None], np.arange(n)
        for k in range(self.N):
            f[i, P[:, k]] += O * self.V[:, X[:, k], s].T[:, None, :]
        return np.hstack([h, f.reshape(n, -1)])

    def rows(self, P, X, take):
        """(D, cost): the drift of every function in F and the cost, one row per state, if port
        k takes its next packet in the states with take[:, k]."""
        P, X, D, cost = P.astype(int), X.astype(int), 0.0, 0.0
        now, lam, total = self._features(P, X), np.array(self.arrive), 0.0
        for k in range(self.N):
            one = (np.arange(self.N) == k).astype(int)
            for rate, P2, X2 in ((lam[P[:, k]] * take[:, k], P, X + one * take[:, k:k + 1]),
                                 (self.send * (X[:, k] > 0), P, np.maximum(X - one, 0)),
                                 (np.where(P[:, k] == 1, self.down, self.up), P ^ one, X)):
                D = D + rate[:, None] * self._features(P2, X2)
                total = total + rate
            cost = cost + lam[P[:, k]] * ~take[:, k]
        return D - total[:, None] * now, cost

    def choose(self, v, P, X, admit=None):
        """Which ports take their next packet: as the rule says, or the cheaper choice."""
        s = X.sum(axis=1)
        if admit is not None:
            return admit[X, s[:, None]]
        (H, f), i, busy = self.tables(v), np.arange(len(X)), X > 0
        on, a, b = P.sum(axis=1), (busy & (P == 0)).sum(axis=1), (busy & (P == 1)).sum(axis=1)
        up, base, out = np.minimum(s + 1, self.M), H[on, a, b, s], np.zeros(X.shape, bool)
        g = [f[P[:, k], on] for k in range(self.N)]
        grow = sum(z[i, X[:, k], up] - z[i, X[:, k], s] for k, z in enumerate(g))
        for k, z in enumerate(g):
            first = X[:, k] == 0
            after = H[on, a + (first & (P[:, k] == 0)), b + (first & (P[:, k] == 1)), up]
            own = z[i, np.minimum(X[:, k] + 1, self.M), up] - z[i, X[:, k], up]
            out[:, k] = (s < self.M) & (after - base + own + grow < 1)
        return out

    def _random(self, cap, each, rng):
        """Random states of every context. Half of the busy queues are short."""
        P, X, N = [], [], self.N
        for on, a, b in self.contexts:
            Y = rng.integers(1, max(cap, 1) + 1, (6 * each, N))
            Y = np.where(rng.random(Y.shape) < 0.5, np.minimum(Y, rng.integers(1, 4, Y.shape)), Y)
            k = np.arange(N)
            Y[:, ~(((k >= N - on - a) & (k < N - on)) | (k >= N - b))] = 0
            Y = Y[Y.sum(axis=1) <= self.M][:each]
            P.append(np.tile((k >= N - on).astype(int), (len(Y), 1)))
            X.append(Y)
        return np.vstack(P), np.vstack(X)

    def _near(self, P, X, cap, rng):
        """Neighbours of states: one packet moved to another port, or one more or one less."""
        out, i = [], np.arange(len(X))
        for minus, plus in ((1, 1), (1, 0), (0, 1)):
            Y = X.copy()
            Y[i, rng.integers(0, self.N, len(X))] -= minus
            Y[i, rng.integers(0, self.N, len(X))] += plus
            ok = (Y >= 0).all(axis=1) & (Y <= cap).all(axis=1) & (Y.sum(axis=1) <= self.M)
            out.append((P[ok], Y[ok]))
        return tuple(np.vstack(z) for z in zip(*out))

    def prove(self, guess: float, states, admit=None, seconds: float = 120.0, each: int = 6,
              keep: int = 16_000, slack: float = 0.01, cutoff: float = 1e-8, most: int = 2500,
              threads: int = 2, like=None, log=lambda text: None):
        """Fit F by linear programs over a growing set of states, and check every solution in all
        states. `guess` is about the loss per unit of time, and `states` = (P, X) come from
        `simulate`. For the lower bound, `like` is a good rule, whose choices the first round
        assumes. Returns (bound as in `check`, coefficients)."""
        began, rng, cap = time.time(), np.random.default_rng(0), self.longest(admit)
        sign = -1.0 if admit is None else 1.0          # minimise the largest sign * (drift + cost)

        def rows(P, X, take):
            out = [self.rows(P[i:i + 1000], X[i:i + 1000], take[i:i + 1000])
                   for i in range(0, len(P), 1000)]
            D, c = (np.concatenate(z) for z in zip(*out))
            return sign * D, sign * c / guess + (2.0 if admit is None else 0.0)
        P, X = (np.vstack(z) for z in zip(states, self._random(cap, each, rng)))
        P, X = (np.vstack(z) for z in zip((P, X), self._near(P, X, cap, rng)))
        take = self.choose(np.zeros(self.K), P, X, like if admit is None else admit)
        D, c = rows(P, X, take)
        norm = np.maximum(np.abs(D).max(axis=0), 1e-9)
        e, V = np.linalg.eigh((D / norm).T @ (D / norm) / len(D))
        good = e > 1e-13 * e[-1]
        # `cutoff` limits the size of combinations that hardly vary over the states so far.
        Z = V[:, good] / np.sqrt(e[good] + cutoff * e[-1]) / norm[:, None]
        D, a, best, used = D @ Z, None, None, np.zeros(len(c), int)
        goal = 0.98                                    # neither bound can pass the loss itself
        shift = 2.0 if admit is None else 0.0

        def value(z):
            return z if admit is not None else shift - z
        for r in range(1000):
            # Aim a little beside the best value found so far. Many solutions then qualify, and
            # the interior-point method ends in the middle of them, away from every state's
            # limit. Such a solution is more often valid in states it has not seen.
            a, lp = minimax(D, c, np.ones(len(c)), low=goal, tol=2e-3, start=a)
            if lp > goal + 1e-3:
                goal = lp + slack
            used[D @ a + c > goal - 0.3] = r           # the last round in which a state mattered
            base, new = None if best is None else best[0], []
            for z in (1.0,) if best is None else (1.0, 0.5, 0.15):
                b = a if base is None else base + z * (a - base)
                w = Z @ b * guess
                bound, worst = self.check(w, admit, threads)
                top = sign * bound / guess + shift
                if best is None or top < best[1]:
                    best = (b, top)
                new.append(self._worst(w, admit, worst, (goal + 2e-3 - shift) * guess, each,
                                       most, rng))
            log(f"  round {r + 1}: {len(c)} states, {Z.shape[1]} terms, program "
                f"{value(lp):.4f}, proved {value(best[1]):.4f}  [{time.time() - began:.0f} s]")
            if best[1] <= goal + 5e-3 or time.time() - began > seconds:
                break
            if len(c) > keep:
                k = used > r - 3
                D, c, used = D[k], c[k], used[k]
            Q, Y = (np.vstack(z) for z in zip(*new))
            if len(Q):
                Q, Y = (np.vstack(z) for z in zip((Q, Y), self._near(Q, Y, cap, rng)))
            chosen = self.choose(Z @ a * guess, Q, Y, admit)
            if admit is None:                          # known states with their new best choices
                now = self.choose(Z @ a * guess, P, X)
                other = (now != take).any(axis=1)
                take = np.vstack([chosen, now])[:3 * keep]
                Q, Y, chosen, P, X = (np.vstack([Q, P[other]]), np.vstack([Y, X[other]]),
                                      np.vstack([chosen, now[other]]),
                                      np.vstack([Q, P])[:3 * keep], np.vstack([Y, X])[:3 * keep])
            if not len(Q):
                continue
            d, k = rows(Q, Y, chosen)
            d = d @ Z
            hot = d @ a + k > goal - 0.05
            D, c = np.vstack([D, d[hot]]), np.r_[c, k[hot]]
            used = np.r_[used, np.full(hot.sum(), r + 1)]
        return sign * (best[1] - shift) * guess, Z @ best[0] * guess

    def _worst(self, v, admit, worst, level, each, most, rng):
        """States with the largest drift: at most `each` cases per shape, `most` in all."""
        z = np.repeat(np.arange(len(worst)), [len(w) for w in worst])
        k = np.concatenate([np.arange(len(w)) for w in worst])
        w = np.concatenate(worst)
        hot = np.flatnonzero(w > level)
        hot = hot[np.lexsort((-w[hot], z[hot]))]
        hot = hot[np.arange(len(hot)) - np.searchsorted(z[hot], z[hot]) < each]
        if len(hot) > most:
            hot = hot[np.argsort(-w[hot])]
            hot = np.r_[hot[:most // 2], rng.choice(hot[most // 2:], most // 2, replace=False)]
        P, X = [np.zeros((0, self.N), int)], [np.zeros((0, self.N), int)]
        for q in np.unique(z[hot]):
            case = tuple(c[k[hot][z[hot] == q]] for c in self._cases[1][q])
            p, x, _ = self.lengths(v, admit, self.shapes[q], case)
            P.append(p)
            X.append(x)
        return np.vstack(P), np.vstack(X)

    # --- simulation ---------------------------------------------------------------------------------

    def simulate(self, admit, runs: int = 2000, steps: int = 20_000, seed: int = 0,
                 keep: int = 0):
        """(packets lost per unit of time, standard error, (P, X)). The loss is the rate at which
        arriving packets are refused, averaged over time. P and X hold about `keep` of the states
        seen."""
        rng, N = np.random.default_rng(seed), self.N
        X, P = np.zeros((runs, N), int), rng.random((runs, N)) < self.up / (self.up + self.down)
        S, rows, lam = np.zeros(runs, int), np.arange(runs), np.array(self.arrive)
        a, b = max(self.arrive), self.send
        top, cut, lost, seen = a + b + max(self.up, self.down), steps // 5, np.zeros(runs), []
        looks = range(cut + (-cut) % 8, steps, 8)
        for t in range(steps):
            k, u = rng.integers(0, N, runs), rng.random(runs) * top
            x, p = X[rows, k], P[rows, k]
            come = (u < lam[p.astype(int)]) & admit[x, S]
            gone = (u >= a) & (u < a + b) & (x > 0)
            step = come.astype(int) - gone
            X[rows, k] += step
            S += step
            turn = u >= a + b
            P[rows, k] = p ^ (turn & (u - a - b < np.where(p, self.down, self.up)))
            if t in looks:
                lost += (lam[P.astype(int)] * ~admit[X, S[:, None]]).sum(axis=1)
                pick = rng.random(runs) < keep / runs / len(looks)
                if pick.any():
                    seen.append((P[pick].astype(int), X[pick].copy()))
        x = lost / len(looks)
        states = tuple(np.vstack(z) for z in zip(*seen)) if seen else None
        return float(x.mean()), float(x.std(ddof=1) / runs ** 0.5), states
