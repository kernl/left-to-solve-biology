"""Certified upper bound beta <= 4231/10000 for the random-RNA base-pair constant (see README.md).

First-moment bound over *canonical* maximum structures only. For a string x pick, among its maximum structures, one
of largest total span sum(j - i). It is
  (S) saturated: two unpaired bases in the same loop at distance >= 4 never pair (else add that pair), and
  (W) not widenable: for a pair (i, j) and an unpaired k in the loop that contains (i, j), x_k does not pair with x_j
      if k < i, nor with x_i if k > j (else replace (i, j) by (k, j) or (i, k): same count, larger span).
So u^N(x) <= sum over structures M obeying S and W on x of u^|M|, and E[u^N(X_n)] <= W_n(u), the sum over structures
M on n positions of u^|M| * P(X compatible with M and S, W hold). A finite automaton per loop (letters of earlier
unpaired bases, last 3 letters, left letters of earlier child pairs, hairpin counter) makes sum_n W_n z^n the least
fixed point of a positive polynomial system. Any rational Y with F(Y) <= Y bounds it, so W_n <= Y_ext z^-n and
beta <= log(1/z) / log(u). Floats only choose Y; every inequality is checked in exact integer arithmetic.
"""
import random
from fractions import Fraction
import numpy as np

A, C, G, U = range(4)
PAIRS = [(A, U), (U, A), (G, C), (C, G), (G, U), (U, G)]
COMP = [[(a, b) in PAIRS for b in range(4)] for a in range(4)]
UU = 80                                  # u in E[u^N]
Z = Fraction(15665, 100000)              # z, the certified point
ZF = 0.15672                             # z' > z where the floating-point fixed point is computed
P_NUM, P_DEN = 4231, 10000               # claimed beta <= P_NUM / P_DEN


def partners(mask):
    """Bit mask of the letters that pair with some letter of mask."""
    m = 0
    for y in range(4):
        if mask >> y & 1:
            for x in range(4):
                if COMP[x][y]:
                    m |= 1 << x
    return m


def automaton():
    """States (F, B, window, cnt) of one loop, read left to right:
    F    letters of unpaired bases of this loop that every later unpaired base of the loop must not pair with (S):
         those at distance >= 4 in the same run, and all bases of earlier runs (a child pair spans >= 5 positions);
    B    left letters x_i of earlier child pairs (i, j): later unpaired bases must not pair with them (W, k > j);
    window  letters of the last (at most 3) unpaired bases of the current run;
    cnt  min(3, number of positions read), a child counting 3, for the minimum hairpin of an inner loop.
    Returns states, letter transitions (s, t), child transitions (s, t, number of letter pairs (a, b) leading there)."""
    start = (0, 0, (), 0)
    idx, states, tx, tc = {start: 0}, [start], [], {}

    def get(s):
        if s not in idx:
            idx[s] = len(states)
            states.append(s)
        return idx[s]

    i = 0
    while i < len(states):
        F, B, win, cnt = states[i]
        forb = partners(F) | partners(B)
        for x in range(4):                       # an unpaired base with letter x
            if forb >> x & 1:
                continue
            w2, F2 = win + (x,), F
            if len(w2) > 3:
                F2 |= 1 << w2[0]
                w2 = w2[1:]
            tx.append((i, get((F2, B, w2, min(cnt + 1, 3)))))
        before = F                               # letters of every unpaired base of the loop so far
        for y in win:
            before |= 1 << y
        for a, b in PAIRS:                       # a child pair (i, j) with x_i = a, x_j = b
            if partners(before) >> b & 1:        # W with k < i
                continue
            t = get((before, B | (1 << a), (), 3))
            tc[(i, t)] = tc.get((i, t), 0) + 1
        i += 1
    return states, tx, [(s, t, k) for (s, t), k in tc.items()]


STATES, TX, TC = automaton()
NS = len(STATES)
END_IN = [1 if s[3] >= 3 else 0 for s in STATES]   # an inner loop holds >= 3 positions


def series(n_max, u):
    """Exact coefficients W_0..W_n_max of the exterior series at weight u (self-test). Positions carry z, an unpaired
    letter 1/4, a pair (a, b) u/16 times z^2 and its inner loop."""
    q = Fraction(1, 4)
    L = [[Fraction(0)] * NS for _ in range(n_max + 1)]   # L[m][s]: inner loop from s, m positions
    E = [[Fraction(0)] * NS for _ in range(n_max + 1)]
    Pm = [Fraction(0)] * (n_max + 1)                     # child pair spanning m positions
    for m in range(n_max + 1):
        if m >= 2:
            Pm[m] = Fraction(u, 16) * L[m - 2][0]
        for s in range(NS):
            L[m][s] = Fraction(END_IN[s]) if m == 0 else Fraction(0)
            E[m][s] = Fraction(1) if m == 0 else Fraction(0)
    for m in range(1, n_max + 1):     # recompute in order of m: child spans >= 5 < m, letters m-1
        if m >= 2:
            Pm[m] = Fraction(u, 16) * L[m - 2][0]
        for s in reversed(range(NS)):
            pass
        newL, newE = [Fraction(0)] * NS, [Fraction(0)] * NS
        for s, t in TX:
            newL[s] += q * L[m - 1][t]
            newE[s] += q * E[m - 1][t]
        for s, t, k in TC:
            for c in range(5, m + 1):
                if Pm[c]:
                    newL[s] += k * Pm[c] * L[m - c][t]
                    newE[s] += k * Pm[c] * E[m - c][t]
        L[m], E[m] = newL, newE
    return [E[m][0] for m in range(n_max + 1)]


def structures(n):
    """All secondary structures on 0..n-1 (minimum hairpin 3), as tuples of pairs."""
    memo = {}

    def rec(i, j):
        if (i, j) in memo:
            return memo[(i, j)]
        if j - i < 4:
            out = [()]
        else:
            out = list(rec(i + 1, j))
            for k in range(i + 4, j + 1):
                for s1 in rec(i + 1, k - 1):
                    for s2 in rec(k + 1, j):
                        out.append(((i, k),) + s1 + s2)
        memo[(i, j)] = out
        return out
    return rec(0, n - 1)


def loops(n, pairs):
    """For a structure: loop of each unpaired position, and the loop that contains each pair."""
    partner = {}
    for i, j in pairs:
        partner[i], partner[j] = j, i
    loop_of, child_of = {}, {}

    def walk(i, j, lid):
        k = i
        while k <= j:
            if k in partner and partner[k] > k:
                child_of[(k, partner[k])] = lid
                walk(k + 1, partner[k] - 1, (k, partner[k]))
                k = partner[k] + 1
            else:
                loop_of[k] = lid
                k += 1
    walk(0, n - 1, None)
    return loop_of, child_of


def rules_hold(x, pairs):
    """S and W, checked directly on a string and a structure."""
    loop_of, child_of = loops(len(x), pairs)
    by = {}
    for k, lid in loop_of.items():
        by.setdefault(lid, []).append(k)
    for ps in by.values():
        for a in ps:
            for b in ps:
                if b - a >= 4 and COMP[x[a]][x[b]]:
                    return False
    for (i, j), lid in child_of.items():
        for k in by.get(lid, []):
            if (k < i and COMP[x[k]][x[j]]) or (k > j and COMP[x[k]][x[i]]):
                return False
    return True


def self_test():
    # 1. the automaton counts exactly the (structure, string) pairs obeying S and W, for n <= 8 (u = 3)
    u, n_max = 3, 8
    ser = series(n_max, u)
    for n in range(n_max + 1):
        st = structures(n)
        total = Fraction(0)
        for code in range(4 ** n):
            x = [(code >> (2 * p)) & 3 for p in range(n)]
            for m in st:
                if all(COMP[x[i]][x[j]] for i, j in m) and rules_hold(x, m):
                    total += Fraction(u) ** len(m)
        assert total / 4 ** n == ser[n], (n, total / 4 ** n, ser[n])
    # 2. a maximum structure of largest total span obeys S and W (random strings, exact DP)
    rng = random.Random(7)
    for _ in range(200):
        n = rng.randrange(5, 40)
        x = [rng.randrange(4) for _ in range(n)]
        best = {}

        def opt(i, j):    # (pairs, span) lexicographic maximum on [i, j], with a structure
            if j - i < 4:
                return (0, 0, ())
            if (i, j) in best:
                return best[(i, j)]
            r = opt(i + 1, j)
            for k in range(i + 4, j + 1):
                if COMP[x[i]][x[k]]:
                    a, b = opt(i + 1, k - 1), opt(k + 1, j)
                    cand = (1 + a[0] + b[0], (k - i) + a[1] + b[1], ((i, k),) + a[2] + b[2])
                    if cand[:2] > r[:2]:
                        r = cand
            best[(i, j)] = r
            return r
        assert rules_hold(x, opt(0, n - 1)[2])
    return n_max


def float_fixed_point(z, u):
    """Least fixed point at z by Kleene iteration in floating point (only used to choose the certificate)."""
    sx = np.array([s for s, t in TX]); tx = np.array([t for s, t in TX])
    sc = np.array([s for s, t, k in TC]); tcc = np.array([t for s, t, k in TC]); kc = np.array([k for s, t, k in TC], float)
    end = np.array(END_IN, float)
    L, E = np.zeros(NS), np.zeros(NS)
    for _ in range(200000):
        P = u / 16 * z * z * L[0]
        L2 = end + z / 4 * np.bincount(sx, L[tx], NS) + P * np.bincount(sc, kc * L[tcc], NS)
        E2 = 1 + z / 4 * np.bincount(sx, E[tx], NS) + P * np.bincount(sc, kc * E[tcc], NS)
        if np.abs(L2 - L).max() <= 1e-15 * L2.max() and np.abs(E2 - E).max() <= 1e-15 * E2.max():
            return L2, E2, u / 16 * z * z * L2[0]
        L, E = L2, E2
    raise SystemExit('no convergence')


def certify():
    """Exact check, at z = Z, that Y = (L, E, P) rounded up from the fixed point at z' > z satisfies F(Y) <= Y."""
    L, E, P = float_fixed_point(ZF, UU)
    D = 1 << 40                                   # Y components are integers / D, rounded up
    Li = [int(np.ceil(v * D)) + 1 for v in L]
    Ei = [int(np.ceil(v * D)) + 1 for v in E]
    # P is chosen at z itself (smallest integer allowed by (c)), so states with only child moves keep a margin
    Pi = -(-(UU * Z.numerator ** 2 * Li[0]) // (16 * Z.denominator ** 2))
    zn, zd = Z.numerator, Z.denominator
    # (c) P >= (u/16) z^2 L_0        <=>  16 zd^2 Pi >= u zn^2 Li[0]
    assert 16 * zd * zd * Pi >= UU * zn * zn * Li[0]
    # (a), (b): end + (z/4) sum L_t + P sum k L_t <= L_s, scaled by 4 zd D^2
    accL = [0] * NS; accE = [0] * NS; chL = [0] * NS; chE = [0] * NS
    for s, t in TX:
        accL[s] += Li[t]; accE[s] += Ei[t]
    for s, t, k in TC:
        chL[s] += k * Li[t]; chE[s] += k * Ei[t]
    worst = Fraction(1)
    for s in range(NS):
        for endv, acc, ch, Y in ((END_IN[s], accL[s], chL[s], Li[s]), (1, accE[s], chE[s], Ei[s])):
            lhs = endv * 4 * zd * D * D + zn * acc * D + 4 * zd * Pi * ch
            rhs = 4 * zd * D * Y
            assert lhs <= rhs, s
            worst = min(worst, Fraction(rhs - lhs, rhs))
    # beta <= log(1/z)/log(u) <= P_NUM/P_DEN  <=>  u^P_NUM * z^P_DEN >= 1
    assert UU ** P_NUM * zn ** P_DEN >= zd ** P_DEN
    return NS, Ei[0], worst


if __name__ == '__main__':
    n_tested = self_test()
    ns, e0, worst = certify()
    print(f'self-test: automaton = brute force for n <= {n_tested}; max-span maximum structures obey S, W')
    print(f'{ns} automaton states; u = {UU}, z = {Z}; exact supersolution checked (min relative slack {float(worst):.2e})')
    print(f'E[{UU}^N(X_n)] <= {e0}/2^40 * z^-n for all n, so beta <= log(1/z)/log({UU}) <= {P_NUM}/{P_DEN}')
    print('{"interval": ["0", "%d/%d"]}' % (P_NUM, P_DEN))
