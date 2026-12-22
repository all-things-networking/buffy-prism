"""Certificates for a shared buffer with many ports, checked one port at a time.

Classes of equal ports share a buffer of M packets. Every port has an on-off source and sends at a
constant rate. Events happen one at a time (a packet arrives, a packet is sent, a source turns on
or off), each at its own rate. An admission rule takes or refuses each arriving packet. The number
of states grows exponentially with the number of ports, so the chain cannot be listed for many.

Both certificates have the form

    F = H(counts, s) + sum over the classes c of g(c, on, s_c, s)
                     + sum over the ports k of f(t_k, on, x_k, s).

Here x is a port's queue length, s_c the total of a class and s the total of all. A port's type t
is its class and whether its source is on. The counts say, for each class, how many sources are
on, and how many queues are non-empty with the source off and with it on; `on` is the first of
these, for all classes. An event at one port moves s, and with it the term of every port. The rate
of such moves follows from the counts and the numbers of ports of each type that take their next
packet. So once these numbers and s are fixed, the drift of F plus the cost is a sum over the
ports and the classes. The extreme value over all queue lengths that add up to s comes from
dynamic programming, over the ports of a class and then over the classes. For a fixed number of
classes, the time is polynomial in the number of ports and in M. With one class, g is left out.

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


@dataclass(frozen=True)
class Kind:
    """n equal ports. Rates are per unit of time."""

    n: int
    arrive: tuple = (0.2, 1.6)             # packets with the source off, on
    send: float = 1.0
    up: float = 0.03                       # the source turns on, off
    down: float = 0.12

    @property
    def mean(self) -> float:
        on = self.up / (self.up + self.down)
        return (1 - on) * self.arrive[0] + on * self.arrive[1]


class Ports:
    """A switch. `kinds` is a number of equal ports, or a list of `Kind`."""

    def __init__(self, kinds, M: int, degree: int | None = None, rich: bool = False):
        self.kinds = [Kind(kinds)] if isinstance(kinds, int) else list(kinds)
        self.C, self.M, self.n = len(self.kinds), M, [k.n for k in self.kinds]
        self.N, C = sum(self.n), self.C
        self.cls = np.repeat(np.arange(C), self.n)     # the class of each port
        self.offered = np.array([k.n * k.mean for k in self.kinds])      # packets per unit of time
        self.lam = np.array([k.arrive for k in self.kinds], dtype=float)           # class, phase
        self.flip = np.array([(k.up, k.down) for k in self.kinds], dtype=float)    # class, phase
        self.send = np.array([k.send for k in self.kinds], dtype=float)
        self.clock = float(sum(k.n * (max(k.arrive) + k.send + k.up + k.down)
                               for k in self.kinds))
        # A table over the counts is flat: a count of class c moves its index by a fixed step.
        size = [n + 1 for n in self.n for _ in range(3)]                # on, a, b per class
        self.step = np.array([int(np.prod(size[i + 1:])) for i in range(3 * C)]).reshape(C, 3)
        self.counts = np.array(list(product(*(range(z) for z in size))))
        self.steps_on = np.array([int(np.prod([n + 1 for n in self.n[c + 1:]]))
                                  for c in range(C)])
        self.ons = np.array(list(product(*(range(n + 1) for n in self.n))))
        # The functions F is made of: H is a sum of products of a monomial in the counts and a
        # function of s. f is a sum, for each type, of products of a monomial in the numbers of
        # sources that are on and either any function of x or a function of x times one of s.
        s = np.arange(M + 1.0)
        self.S = np.array([np.ones(M + 1), s / M, (s / M) ** 2, s == M, s == M - 1,
                           *(np.exp(r * (s - M)) for r in (0.15, 0.4, 1.0)),
                           np.exp(-0.4 * s)], dtype=float)
        degree = degree or (3 if C == 1 else 2)
        self.powers = np.array([z for z in product(range(degree + 1), repeat=3 * C)
                                if sum(z) <= degree])
        self.powers_on = np.array([z for z in product(range(3), repeat=C)
                                   if sum(z) <= (2 if C == 1 else 1)])
        self.scale = np.repeat(1.0 / np.array(self.n), 3)
        X = np.array([s / M, (s / M) ** 2, s == 0, np.exp(-0.3 * s), np.exp(-s),
                      np.exp(0.2 * (s - M)), np.exp(0.6 * (s - M))], dtype=float)
        joint = np.array([s / M, s == M, *(np.exp(r * (s - M)) for r in (0.2, 0.6))], dtype=float)
        if rich:
            X = np.vstack([X, s == 1, np.exp(-0.1 * s)])
            joint = np.vstack([joint, (s / M) ** 2, s == M - 1, np.exp(0.1 * (s - M)),
                               np.exp(1.5 * (s - M))])
        self.V = np.concatenate([np.repeat(np.eye(M + 1)[:, :, None], M + 1, axis=2),
                                 np.einsum("xi,us->xuis", X, joint).reshape(-1, M + 1, M + 1)])
        self.split = len(self.powers) * len(self.S)
        self.R = 2 * C + (C if C > 1 else 0)            # the rows of f: types, then classes
        self.K = self.split + self.R * len(self.powers_on) * len(self.V)
        # Busy ports by type and by whether they take their next packet: (off, on) x (yes, no).
        each = [[z for z in product(range(n + 1), repeat=4) if sum(z) <= n] for n in self.n]
        self.shapes = [np.array(z).reshape(C, 2, 2) for z in product(*each)]
        self._cases = None, None

    def rule(self, *admit) -> np.ndarray:
        """The rule as a table by class, x and s, from one function of (x, s) per class (or one
        for all). A full buffer refuses every packet."""
        x, s = np.indices((self.M + 1, self.M + 1))
        admit = admit * self.C if len(admit) == 1 else admit
        ok = np.stack([np.broadcast_to(np.asarray(f(x, s), dtype=bool), x.shape) for f in admit])
        ok[:, :, self.M] = False
        return ok

    def longest(self, admit) -> list[int]:
        """No queue of each class grows beyond this under the rule."""
        if admit is None:
            return [self.M] * self.C
        tops = [np.nonzero(np.triu(z))[0] for z in admit]
        return [int(x.max()) + 1 if len(x) else 0 for x in tops]

    def _monomials(self, counts, powers, scale):
        z = np.asarray(counts) * scale
        return np.prod(z[:, None, :] ** powers[None], axis=2)            # cases x monomials

    def tables(self, v):
        """(H[counts, s], f[row, on, x, s]) for the coefficients v, with flat counts and `on`.
        The rows of f are the types and then the classes, whose x is the total of the class."""
        H = self._monomials(self.counts, self.powers, self.scale) @ (
            v[:self.split].reshape(len(self.powers), -1) @ self.S)
        g = np.einsum("tow,wxs->toxs", v[self.split:].reshape(
            self.R, len(self.powers_on), -1), self.V)
        O = self._monomials(self.ons, self.powers_on, self.scale[::3])
        return H, np.einsum("jo,toxs->tjxs", O, g)

    # --- the check --------------------------------------------------------------------------------

    def _shares(self, H, f):
        """What a port or a class with x packets adds to the drift of F, as tables over (row, on,
        x, s): when a source turns on or off, when s grows or shrinks by one packet of any port,
        and what comes on top when the packet is its own."""
        turn = np.zeros_like(f)
        for c in range(self.C):
            on, d = self.ons[:, c], self.steps_on[c]
            up, down = np.flatnonzero(on < self.n[c]), np.flatnonzero(on > 0)
            turn[2 * c, up] += self.flip[c, 0] * (f[2 * c + 1, up + d] - f[2 * c, up])
            turn[2 * c + 1, down] += self.flip[c, 1] * (f[2 * c, down - d] - f[2 * c + 1, down])
            for t in range(self.R):                    # the other sources of this class
                off = np.maximum(self.n[c] - on - (t == 2 * c), 0)[:, None, None]
                turn[t, up] += self.flip[c, 0] * off[up] * (f[t, up + d] - f[t, up])
                rest = np.maximum(on - (t == 2 * c + 1), 0)[:, None, None]
                turn[t, down] += self.flip[c, 1] * rest[down] * (f[t, down - d] - f[t, down])
        grow, shrink, take, send = (np.zeros_like(f) for _ in range(4))
        grow[..., :-1] = f[..., 1:] - f[..., :-1]
        shrink[..., 1:] = f[..., :-1] - f[..., 1:]
        take[:, :, :-1, :-1] = f[:, :, 1:, 1:] - f[:, :, :-1, 1:]
        send[:, :, 1:, 1:] = f[:, :, :-1, :-1] - f[:, :, 1:, :-1]
        return H, turn, grow, shrink, take, send

    def cases(self, shape, admit):
        """(on, idle, s): all cases with these busy ports. `on` counts the sources by class, and
        `idle` the empty queues by class and phase that take their next packet."""
        M, C, busy, out = self.M, self.C, shape.sum(axis=2), []
        for on in product(*(range(busy[c, 1], self.n[c] - busy[c, 0] + 1) for c in range(C))):
            empty = [z for c in range(C) for z in (self.n[c] - on[c] - busy[c, 0],
                                                   on[c] - busy[c, 1])]
            if admit is None:
                out += [(*on, *z) for z in product(*(range(e + 1) for e in empty))]
            else:                                      # each class takes at all its empty queues
                out += [(*on, *(e * z[i // 2] for i, e in enumerate(empty)))
                        for z in {tuple(int(q and sum(empty[2 * c:2 * c + 2]) > 0)
                                        for c, q in enumerate(z))
                                  for z in product((0, 1), repeat=C)}]
        total = int(shape.sum())
        s = np.arange(total, M + 1) if total else np.zeros(1, int)
        out = np.repeat(np.array(out), len(s), axis=0)
        s = np.tile(s, len(out) // len(s))
        on, idle = out[:, :C], out[:, C:].reshape(-1, C, 2)
        if admit is None:
            ok = (s < M) | (shape[:, :, 0].sum() + idle.sum(axis=(1, 2)) == 0)
        else:
            ok, x = np.ones(len(s), bool), np.arange(M + 1)[:, None]
            need, room = np.zeros(M + 1), np.zeros(M + 1)
            for c, cap in enumerate(self.longest(admit)):
                empty = self.n[c] - busy[c].sum()
                ok &= (idle[:, c].sum(axis=1) > 0) == (admit[c, 0, s] & (empty > 0))
                for n, mine in zip(shape[c].sum(axis=0), (admit[c], ~admit[c])):
                    if n:
                        mine = mine & (x > 0) & (x <= cap)
                        need += n * np.where(mine, x, np.inf).min(axis=0)
                        room += n * np.where(mine, x, -np.inf).max(axis=0)
            ok &= (need[s] <= s) & (s <= room[s])
        return on[ok], idle[ok], s[ok]

    def _parts(self, shares, shape, case, admit, caps, cost):
        """(constant, parts, whole): the drift plus the cost is the constant, which includes the
        empty queues, plus one share per busy port and one per class. `parts` has, by class,
        (shares by case and length, number of ports), and -inf (inf without a rule) for lengths
        that do not belong. `whole` has, by class, the shares by case and total, or None."""
        H, turn, grow, shrink, take, send = shares
        (on, idle, s), busy = case, shape.sum(axis=2)
        M, bad, last = self.M, np.inf if admit is None else -np.inf, len(H) - 1
        up, down = np.minimum(s + 1, M), np.maximum(s - 1, 0)
        j = on @ self.steps_on
        i = on @ self.step[:, 0] + int((busy * self.step[:, 1:]).sum())
        base = H[i, s]

        def moved(d, t):                               # H after a move, minus H (or a dummy)
            return H[np.clip(i + d, 0, last), t] - base
        come = ((shape[:, :, 0] + idle) * self.lam).sum(axis=2)            # by case and class
        gone = busy.sum(axis=1) * self.send
        rise, fall = come.sum(axis=1), float(gone.sum())
        const, parts, whole = np.zeros(len(s)), [], []
        for c in range(self.C):
            parts.append([])
            t = 2 * self.C + c
            whole.append(None if self.C == 1 else
                         turn[t, j, :, s] + rise[:, None] * grow[t, j, :, s]
                         + come[:, c:c + 1] * take[t, j, :, s] + fall * shrink[t, j, :, s]
                         + gone[c] * send[t, j, :, s])
            for p in (0, 1):
                t, lam, rate = 2 * c + p, self.lam[c, p], self.flip[c, p]
                empty = (on[:, c] if p else self.n[c] - on[:, c]) - busy[c, p]
                turns = self.step[c, 0] * (1 - 2 * p)
                z = turn[t, j, :, s] + rise[:, None] * grow[t, j, :, s] + \
                    fall * shrink[t, j, :, s]
                const += empty * (z[:, 0] + rate * moved(turns, s))
                const += lam * (cost[c] * (empty - idle[:, c, p]) + idle[:, c, p] * (
                    take[t, j, 0, s] + moved(self.step[c, 1 + p], up)))
                if not busy[c, p]:
                    continue
                z = z + rate * moved(turns + self.step[c, 2 - p] - self.step[c, 1 + p],
                                     s)[:, None]
                left = np.repeat(moved(0, down)[:, None], M + 1, axis=1)
                left[:, 1] = moved(-self.step[c, 1 + p], down)                 # it empties
                z = z + self.send[c] * (send[t, j, :, s] + left)
                z[:, 0] = z[:, caps[c] + 1:] = bad
                for n, takes in zip(shape[c, p], (True, False)):
                    if n:
                        own = lam * (take[t, j, :, s] + moved(0, up)[:, None]) if takes \
                            else lam * cost[c]
                        if admit is not None:
                            own = np.where(admit[c][:, s].T == takes, own, bad)
                        parts[c].append((z + own, int(n)))
        return const, parts, whole

    @staticmethod
    def _join(A, B):
        """max over a + b = r of A[a] + B[b], for every row."""
        out, n = np.full_like(A, -np.inf), A.shape[1]
        for b in range(n):
            np.maximum(out[:, b:], A[:, :n - b] + B[:, b:b + 1], out=out[:, b:])
        return out

    def _extreme(self, shares, shape, case, admit, caps, cost):
        """The largest drift plus cost in every case (without a rule, minus the smallest)."""
        if not len(case[2]):
            return np.zeros(0)
        const, parts, whole = self._parts(shares, shape, case, admit, caps, cost)
        sign, total = -1.0 if admit is None else 1.0, None
        for mine, extra in zip(parts, whole):
            one = None
            for A, n in mine:
                A = sign * A
                while n:                               # n ports with this share, by doubling
                    if n & 1:
                        one = A if one is None else self._join(one, A)
                    n >>= 1
                    if n:
                        A = self._join(A, A)
            if one is None:                            # the class has no packets
                if extra is not None:
                    const = const + extra[:, 0]
                continue
            if extra is not None:
                one = one + sign * extra
            total = one if total is None else self._join(total, one)
        return sign * const + (0.0 if total is None else total[np.arange(len(total)), case[2]])

    def _cost(self, cost):
        return np.ones(self.C) if cost is None else np.asarray(cost, dtype=float)

    def check(self, v, admit=None, cost=None, threads: int = 2):
        """(bound, worst). `cost` is what a lost packet costs, by class (default 1). With a rule:
        a proved upper bound on its cost per unit of time. With `admit` None: a proved lower
        bound on the cost of every rule. `worst` has the largest drift plus cost of every case,
        for each shape (for the lower bound, minus the smallest)."""
        (H, f), caps, cost = self.tables(v), self.longest(admit), self._cost(cost)
        shares, key = self._shares(H, f), "every rule" if admit is None else admit.tobytes()
        if self._cases[0] != key:
            self._cases = key, [self.cases(z, admit) for z in self.shapes]
        with ThreadPoolExecutor(threads) as pool:
            worst = list(pool.map(lambda z: self._extreme(shares, *z, admit, caps, cost),
                                  zip(self.shapes, self._cases[1]), chunksize=8))
        size = np.abs(H).max() + self.N * np.abs(f).max() + cost.max()
        top = max(float(w.max()) for w in worst if len(w))
        top += 100 * EPS * self.N * self.clock * size
        return (-top if admit is None else top), worst

    def lengths(self, v, admit, shape, case, cost=None):
        """(P, X, take): for the given cases, phases and lengths of all ports that attain the
        extreme, and which ports take their next packet. Within a class, the ports with the
        source off come first, and the empty queues first within a phase."""
        sign, n = -1.0 if admit is None else 1.0, self.M + 1
        _, parts, whole = self._parts(self._shares(*self.tables(v)), shape, case, admit,
                                      self.longest(admit), self._cost(cost))
        on, idle, s = case
        rows = np.arange(len(s))

        def join(best, A):
            """(the best sums, and which part of each sum is A's)"""
            both = np.full((len(s), n, n), -np.inf)              # [r, y]: A has y of r
            for y in range(n):
                both[:, y:, y] = best[:, :n - y] + A[:, y:y + 1]
            return both.max(axis=2), both.argmax(axis=2)
        inner, outer, best = [], [], None
        for mine, extra in zip(parts, whole):
            one, back = None, []
            for A, count in mine:
                for _ in range(count):
                    if one is None:
                        one = sign * A
                    else:
                        one, b = join(one, sign * A)
                        back.append(b)
            inner.append(back)
            if one is None:
                outer.append(None)
                continue
            one = one if extra is None else one + sign * extra
            best, b = (one, None) if best is None else join(best, one)
            outer.append(b)
        Y, r, q = np.zeros((len(s), int(shape.sum())), int), s.copy(), int(shape.sum())
        for c in reversed(range(self.C)):
            mine = sum(count for _, count in parts[c])
            if not mine:
                continue
            u = r if outer[c] is None else outer[c][rows, r]     # the total of this class
            r = r - u
            for k in range(mine - 1, 0, -1):
                q -= 1
                Y[:, q] = inner[c][k - 1][rows, u]
                u = u - Y[:, q]
            q -= 1
            Y[:, q] = u
        P = np.zeros((len(s), self.N), int)
        X, take, q, first = np.zeros(P.shape, int), np.zeros(P.shape, bool), 0, 0
        for c in range(self.C):
            off, busy = self.n[c] - on[:, c], shape[c].sum(axis=1)
            k = np.arange(self.n[c])
            block = slice(first, first + self.n[c])
            P[:, block] = k >= off[:, None]
            take[:, block] = (k < idle[:, c, :1]) | (
                (k >= off[:, None]) & (k < off[:, None] + idle[:, c, 1:]))
            for p, end in ((0, off), (1, np.full(len(s), self.n[c]))):
                for u in range(busy[p]):
                    at = first + end - busy[p] + u
                    X[rows, at], take[rows, at] = Y[:, q], u < shape[c, p, 0]
                    q += 1
            first += self.n[c]
        return P, X, take

    # --- linear programs --------------------------------------------------------------------------

    def _count(self, P, X):
        """The counts and the numbers of sources that are on, one row per state."""
        out = []
        for c in range(self.C):
            p, busy = P[:, self.cls == c], X[:, self.cls == c] > 0
            out += [p.sum(axis=1), (busy & (p == 0)).sum(axis=1), (busy & (p == 1)).sum(axis=1)]
        return np.stack(out, axis=1)

    def _features(self, P, X):
        n, s, z = len(X), np.minimum(X.sum(axis=1), self.M), self._count(P, X)
        h = np.einsum("nc,sn->ncs", self._monomials(z, self.powers, self.scale),
                      self.S[:, s]).reshape(n, -1)
        O = self._monomials(z[:, ::3], self.powers_on, self.scale[::3])[:, :, None]
        f, i = np.zeros((n, self.R, len(self.powers_on), len(self.V))), np.arange(n)
        for k in range(self.N):
            f[i, 2 * self.cls[k] + P[:, k]] += O * self.V[:, X[:, k], s].T[:, None, :]
        for t in range(2 * self.C, self.R):
            own = np.minimum(X[:, self.cls == t - 2 * self.C].sum(axis=1), self.M)
            f[i, t] = O * self.V[:, own, s].T[:, None, :]
        return np.hstack([h, f.reshape(n, -1)])

    def value(self, v, P, X):
        """F in the given states."""
        return self._features(P.astype(int), X.astype(int)) @ v

    def rows(self, P, X, take, cost=None):
        """(D, c): the drift of every function in F and the cost, one row per state, if port k
        takes its next packet in the states with take[:, k]."""
        P, X, cost, D, out = P.astype(int), X.astype(int), self._cost(cost), 0.0, 0.0
        now, total = self._features(P, X), 0.0
        for k, c in enumerate(self.cls):
            one, lam = (np.arange(self.N) == k).astype(int), self.lam[c][P[:, k]]
            for rate, P2, X2 in ((lam * take[:, k], P, X + one * take[:, k:k + 1]),
                                 (self.send[c] * (X[:, k] > 0), P, np.maximum(X - one, 0)),
                                 (self.flip[c][P[:, k]], P ^ one, X)):
                D = D + rate[:, None] * self._features(P2, X2)
                total = total + rate
            out = out + cost[c] * lam * ~take[:, k]
        return D - total[:, None] * now, out

    def choose(self, v, P, X, admit=None, cost=None):
        """Which ports take their next packet: as the rule says, or the cheaper choice."""
        if admit is not None:
            s = X.sum(axis=1)
            return np.stack([admit[c][X[:, k], s] for k, c in enumerate(self.cls)], axis=1)
        return self.change(v, P, X) < self._cost(cost)[self.cls]

    def change(self, v, P, X):
        """How much F grows if port k takes a packet, by state and port; inf in a full buffer."""
        (H, f), z, s, i = self.tables(v), self._count(P, X), X.sum(axis=1), np.arange(len(X))
        at, j = z @ self.step.ravel(), z[:, ::3] @ self.steps_on
        up, out = np.minimum(s + 1, self.M), np.full(X.shape, np.inf)
        t = [2 * c + P[:, k] for k, c in enumerate(self.cls)]
        grow = sum(f[t[k], j, X[:, k], up] - f[t[k], j, X[:, k], s] for k in range(self.N))
        more = np.zeros((len(X), self.C))              # what the total of the class adds
        for r in range(2 * self.C, self.R):
            own = X[:, self.cls == r - 2 * self.C].sum(axis=1)
            grow = grow + f[r, j, own, up] - f[r, j, own, s]
            more[:, r - 2 * self.C] = f[r, j, np.minimum(own + 1, self.M), up] - f[r, j, own, up]
        for k, c in enumerate(self.cls):
            first = (X[:, k] == 0) * self.step[c][1 + P[:, k]]
            own = f[t[k], j, np.minimum(X[:, k] + 1, self.M), up] - f[t[k], j, X[:, k], up]
            out[:, k] = np.where(s < self.M, H[at + first, up] - H[at, s] + own + grow
                                 + more[:, c], np.inf)
        return out

    def _random(self, caps, each, rng):
        """Random states of every combination of counts. Half of the busy queues are short."""
        ok = np.all([self.counts[:, 3 * c + 1] <= self.n[c] - self.counts[:, 3 * c]
                     for c in range(self.C)] +
                    [self.counts[:, 3 * c + 2] <= self.counts[:, 3 * c]
                     for c in range(self.C)], axis=0)
        z = np.repeat(self.counts[ok], 6 * each, axis=0)
        P, X = np.zeros((len(z), self.N), int), np.zeros((len(z), self.N), int)
        for k, c in enumerate(self.cls):
            i, (on, a, b) = k - int(sum(self.n[:c])), z[:, 3 * c:3 * c + 3].T
            y = rng.integers(1, max(caps[c], 1) + 1, len(z))
            y = np.where(rng.random(len(z)) < 0.5, np.minimum(y, rng.integers(1, 4, len(z))), y)
            off = self.n[c] - on
            P[:, k] = i >= off
            X[:, k] = y * (((i >= off - a) & (i < off)) | (i >= self.n[c] - b))
        fits = X.sum(axis=1) <= self.M
        group = np.repeat(np.arange(ok.sum()), 6 * each)[fits]
        k = np.arange(len(group)) - np.searchsorted(group, group) < each
        return P[fits][k], X[fits][k]

    def _near(self, P, X, caps, rng):
        """Neighbours of states: one packet moved to another port, or one more or one less."""
        out, i, caps = [], np.arange(len(X)), np.array(caps)[self.cls]
        for minus, plus in ((1, 1), (1, 0), (0, 1)):
            Y = X.copy()
            Y[i, rng.integers(0, self.N, len(X))] -= minus
            Y[i, rng.integers(0, self.N, len(X))] += plus
            ok = (Y >= 0).all(axis=1) & (Y <= caps).all(axis=1) & (Y.sum(axis=1) <= self.M)
            out.append((P[ok], Y[ok]))
        return tuple(np.vstack(z) for z in zip(*out))

    def prove(self, guess: float, states, admit=None, cost=None, seconds: float = 120.0,
              each: int = 20, keep: int = 16_000, slack: float = 0.01, cutoff: float = 1e-6,
              most: int = 6000, threads: int = 2, like=None, log=lambda text: None):
        """Fit F by linear programs over a growing set of states, and check every solution in all
        states. `guess` is about the cost per unit of time, and `states` = (P, X) come from
        `simulate`. For the lower bound, `like` is a good rule, whose choices the first round
        assumes. Returns (bound as in `check`, coefficients)."""
        began, rng, caps = time.time(), np.random.default_rng(0), self.longest(admit)
        sign = -1.0 if admit is None else 1.0          # minimise the largest sign * (drift + cost)
        shift = 2.0 if admit is None else 0.0

        def rows(P, X, take):
            out = [self.rows(P[i:i + 1000], X[i:i + 1000], take[i:i + 1000], cost)
                   for i in range(0, len(P), 1000)]
            D, c = (np.concatenate(z) for z in zip(*out))
            return sign * D, sign * c / guess + shift

        def value(z):
            return z if admit is not None else shift - z
        P, X = (np.vstack(z) for z in zip(states, self._random(caps, each, rng)))
        P, X = (np.vstack(z) for z in zip((P, X), self._near(P, X, caps, rng)))
        take = self.choose(None, P, X, like if admit is None else admit)
        D, c = rows(P, X, take)
        norm = np.maximum(np.abs(D).max(axis=0), 1e-9)
        e, V = np.linalg.eigh((D / norm).T @ (D / norm) / len(D))
        good = e > 1e-13 * e[-1]
        # `cutoff` limits the size of combinations that hardly vary over the states so far.
        Z = V[:, good] / np.sqrt(e[good] + cutoff * e[-1]) / norm[:, None]
        D, a, best, used = D @ Z, None, None, np.zeros(len(c), int)
        goal, reach = 0.98, None                       # neither bound can pass the cost itself
        for r in range(1000):
            # Aim a little beside the best value found so far. Many solutions then qualify, and
            # the interior-point method ends in the middle of them, away from every state's
            # limit. Such a solution is more often valid in states it has not seen. Once there is
            # a fair proof, every coefficient stays within `reach` of it.
            near = best is not None and best[1] < goal + 2
            if near:
                reach = reach or 1.0
                step, lp = minimax(D, c + D @ best[0], np.ones(len(c)), most=reach, low=goal,
                                   tol=2e-3)
                a, free = best[0] + step, np.abs(step).max() < 0.9 * reach
            else:
                a, lp = minimax(D, c, np.ones(len(c)), low=goal, tol=2e-3, start=a)
                free = True
            if lp > goal + 1e-3 and free:
                goal = lp + slack
            used[D @ a + c > goal - 0.3] = r           # the last round in which a state mattered
            base, new, had = None if best is None else best[0], [], best
            for z in (1.0,) if best is None else (1.0, 0.5, 0.15):
                b = a if base is None else base + z * (a - base)
                w = Z @ b * guess
                bound, worst = self.check(w, admit, cost, threads)
                top = sign * bound / guess + shift
                if best is None or top < best[1]:
                    best = (b, top)
                new.append(self._worst(w, admit, cost, worst, (goal + 2e-3 - shift) * guess, each,
                                       most, rng))
                if z == 1.0 and near:
                    reach *= 2.0 if top < had[1] else 0.3
            log(f"  round {r + 1}: {len(c)} states, {Z.shape[1]} terms, program "
                f"{value(lp):.4f}, proved {value(best[1]):.4f}"
                f"{f', reach {reach:.2g}' if near else ''}  [{time.time() - began:.0f} s]")
            if best[1] <= goal + 5e-3 or time.time() - began > seconds:
                break
            if len(c) > keep:
                k = used > r - 5
                D, c, used = D[k], c[k], used[k]
            Q, Y = (np.vstack(z) for z in zip(*new))
            if len(Q):
                Q, Y = (np.vstack(z) for z in zip((Q, Y), self._near(Q, Y, caps, rng)))
            chosen = self.choose(Z @ a * guess, Q, Y, admit, cost)
            if admit is None:                          # known states with their new best choices
                now = self.choose(Z @ a * guess, P, X, None, cost)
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

    def _worst(self, v, admit, cost, worst, level, each, most, rng):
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
            p, x, _ = self.lengths(v, admit, self.shapes[q], case, cost)
            P.append(p)
            X.append(x)
        return np.vstack(P), np.vstack(X)

    # --- simulation ---------------------------------------------------------------------------------

    def simulate(self, admit, runs: int = 2000, steps: int = 20_000, seed: int = 0,
                 keep: int = 0):
        """(packets lost per unit of time by class, standard errors, (P, X)). The loss is the
        rate at which arriving packets are refused, averaged over time. P and X hold about `keep`
        of the states seen."""
        rng, N, cls = np.random.default_rng(seed), self.N, self.cls
        start = self.flip[:, 0] / self.flip.sum(axis=1)
        X, P = np.zeros((runs, N), int), rng.random((runs, N)) < start[cls]
        S, rows, a, b = np.zeros(runs, int), np.arange(runs), self.lam.max(), self.send.max()
        top, cut, seen = a + b + self.flip.max(), steps // 5, []
        looks, lost = range(cut + (-cut) % 8, steps, 8), np.zeros((runs, self.C))
        for t in range(steps):
            k, u = rng.integers(0, N, runs), rng.random(runs) * top
            x, p, c = X[rows, k], P[rows, k].astype(int), cls[k]
            come = (u < self.lam[c, p]) & admit[c, x, S]
            gone = (u >= a) & (u < a + self.send[c]) & (x > 0)
            step = come.astype(int) - gone
            X[rows, k] += step
            S += step
            P[rows, k] = p ^ ((u >= a + b) & (u < a + b + self.flip[c, p]))
            if t in looks:
                refused = self.lam[cls, P.astype(int)] * ~admit[cls, X, S[:, None]]
                for c in range(self.C):
                    lost[:, c] += refused[:, cls == c].sum(axis=1)
                pick = rng.random(runs) < keep / runs / len(looks)
                if pick.any():
                    seen.append((P[pick].astype(int), X[pick].copy()))
        x = lost / len(looks)
        states = tuple(np.vstack(z) for z in zip(*seen)) if seen else None
        return x.mean(axis=0), x.std(axis=0, ddof=1) / runs ** 0.5, states
