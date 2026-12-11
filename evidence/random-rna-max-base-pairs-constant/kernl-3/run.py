"""Certified enclosure L <= beta <= U of the random-RNA base-pair constant (see README.md).

U (upper bound, as in PR #64 / kernl-1): first moment over canonical maximum structures, counted by a loop automaton.
L (lower bound, new): fold the two ends of the string onto each other; an alignment of x_1..x_m with the reversed
tail whose aligned letters pair is a secondary structure, and a window strategy with an exact integer Bellman
certificate shows E[N(X_{2m+3})] >= LAM m - O(1), hence beta >= LAM / 2.
"""
import sys
import time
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




# =================================================================================================================
# Lower bound
T0 = time.time()


H, D = 5, 20                                 # window length, largest offset
LAM = Fraction(6715, 10000)                  # certified: E[L_m] >= LAM m - O(1), so beta >= LAM / 2
ITERS = 300
SBITS = 16                                   # V = round(v * 2Q * 2^SBITS)
PAIR_OK = np.zeros((4, 4), bool)
for a, b in PAIRS:
    PAIR_OK[a, b] = True
Wn = 4 ** H
O = 2 * D + 1
xs = np.arange(Wn)
MATCH = PAIR_OK[(xs & 3)[:, None], (xs & 3)[None, :]]        # front letters pair


def log(msg):
    print(f'[{time.time() - T0:6.1f} s] {msg}', file=sys.stderr)


# A state is (o, xw, yw): o + D in 0..2D, xw / yw = the next H letters of X / Y, letter i at base-4 digit i.
# Moves: match (o, x0 x1.., y0 y1..) -> (o, x1.. x', y1.. y'), 2 letters used, reward 1 - LAM, x', y' new uniform;
#        skip X -> (o + 1, x1.. x', yw), 1 letter used, reward -LAM/2; skip Y -> (o - 1, xw, y1.. y'), likewise.
def bellman(v, lam):
    """Floating point: max over moves of [reward + mean of v over the new letters], for every state."""
    vx = v.reshape(O, 4, Wn // 4, Wn).mean(1)                  # new last X letter averaged
    vxy = vx.reshape(O, Wn // 4, 4, Wn // 4).mean(2)          # and new last Y letter
    vy = v.reshape(O, Wn, 4, Wn // 4).mean(2)
    out = np.empty_like(v)
    for o in range(O):
        best = np.where(MATCH, (1 - lam) + np.repeat(np.repeat(vxy[o], 4, 0), 4, 1), -np.inf)
        if o + 1 < O:
            np.maximum(best, -lam / 2 + np.repeat(vx[o + 1], 4, 0), out=best)
        if o - 1 >= 0:
            np.maximum(best, -lam / 2 + np.repeat(vy[o - 1], 4, 1), out=best)
        out[o] = best
    return out


def bellman_rows(V, unit):
    """Exact version, one offset at a time: yields (o, 16 * max over moves of [reward] + sums over new letters)."""
    Vx = V.reshape(O, 4, Wn // 4, Wn).sum(1)
    Vxy = Vx.reshape(O, Wn // 4, 4, Wn // 4).sum(2)
    Vy = V.reshape(O, Wn, 4, Wn // 4).sum(2)
    rm, rs = unit
    neg = np.iinfo(np.int64).min // 4
    for o in range(O):
        best = np.where(MATCH, rm + np.repeat(np.repeat(Vxy[o], 4, 0), 4, 1), neg)
        if o + 1 < O:
            np.maximum(best, rs + 4 * np.repeat(Vx[o + 1], 4, 0), out=best)
        if o - 1 >= 0:
            np.maximum(best, rs + 4 * np.repeat(Vy[o - 1], 4, 1), out=best)
        yield o, best


def zip_self_test(v, trials=200, m=300):
    """Run the greedy strategy (w.r.t. v) on random strings; check that its matches give a valid secondary structure
    of x (nested, span >= 4, allowed pairs) and that the bookkeeping of windows and offsets is right."""
    rng = random.Random(5)
    for _ in range(trials):
        n = 2 * m + 3
        x = [rng.randrange(4) for _ in range(n)]
        X, Y = x[:m], x[::-1][:m]                      # Y_j = x_{n+1-j} (1-based)
        p = q = 0
        pairs = []
        Xp = X + [rng.randrange(4) for _ in range(H)]  # letters beyond m only fill windows (never matched)
        Yp = Y + [rng.randrange(4) for _ in range(H)]
        while max(p, q) < m - H:
            xw = sum(Xp[p + i] << (2 * i) for i in range(H))
            yw = sum(Yp[q + i] << (2 * i) for i in range(H))
            o = p - q + D
            assert 0 <= o < O
            cand = []
            if PAIR_OK[Xp[p], Yp[q]]:
                cand.append((1 - float(LAM) + np.mean([v[o, (xw >> 2) | (a << 2 * (H - 1)), (yw >> 2) | (b << 2 * (H - 1))]
                                                       for a in range(4) for b in range(4)]), 'm'))
            if o + 1 < O:
                cand.append((-float(LAM) / 2 + np.mean([v[o + 1, (xw >> 2) | (a << 2 * (H - 1)), yw] for a in range(4)]), 'x'))
            if o - 1 >= 0:
                cand.append((-float(LAM) / 2 + np.mean([v[o - 1, xw, (yw >> 2) | (b << 2 * (H - 1))] for b in range(4)]), 'y'))
            move = max(cand)[1]
            if move == 'm':
                pairs.append((p + 1, n - q))           # 1-based positions i = p+1 and n+1-(q+1)
                p += 1; q += 1
            elif move == 'x':
                p += 1
            else:
                q += 1
        used = [t for pr in pairs for t in pr]
        assert len(used) == len(set(used)) and max(p, q) <= m
        for i, j in pairs:
            assert j - i >= 4 and (x[i - 1], x[j - 1]) in PAIRS and i <= m < m + 4 <= j
            for k, l in pairs:
                assert not (i < k < j < l)


def lower_bound():
    """Certified beta >= LAM/2 (zipper strategy); returns LAM/2."""
    # floating-point value iteration (only chooses V)
    lam32 = np.float32(float(LAM))
    v = np.zeros((O, Wn, Wn), np.float32)
    for it in range(ITERS):
        t = bellman(v, lam32)
        gmin = float((t - v).min())
        v = t - t[D, 0, 0]
        del t
    log(f'value iteration: {ITERS} steps, last min gain {gmin:.2e} (float)')
    zip_self_test(v)
    log('self-test: greedy runs give valid secondary structures')

    # exact check: V = round(v * 2Q * 2^SBITS); 16 * [2Q * 2^SBITS * reward] + sums over new letters >= 16 V
    P, Q = LAM.numerator, LAM.denominator
    S = 2 * Q * (1 << SBITS)
    vmax = float(np.abs(v).max())
    assert 32 * (vmax * S + 1) + 32 * S < 2 ** 62, vmax                     # every int64 below stays in range
    V = np.empty((O, Wn, Wn), np.int64)
    for o in range(O):                                                     # any integer V is a valid certificate
        V[o] = np.rint(v[o].astype(np.float64) * S).astype(np.int64)
    del v
    match_r = 16 * (2 * Q - 2 * P) * (1 << SBITS)                           # 16 * 2Q * 2^SBITS * (1 - LAM)
    skip_r = -16 * P * (1 << SBITS)                                        # 16 * 2Q * 2^SBITS * (-LAM / 2)
    gap = None
    for o, best in bellman_rows(V, (match_r, skip_r)):
        g = int((best - 16 * V[o]).min())
        gap = g if gap is None else min(gap, g)
    log(f'exact: min over all {O * Wn * Wn} states of 16 (T(V) - V) = {gap}')
    assert gap >= 0, 'the certificate fails: lower LAM or iterate more'
    # T(V) >= V with reward [match] - LAM (cx + cy)/2: Z_t = sum of rewards + V(state_t) / (2Q 2^SBITS) is a
    # submartingale under the greedy strategy, so up to the bounded stopping time tau = first time max(cx, cy) >= m - H:
    # E[matches] >= LAM E[(cx + cy)/2] - (max V - min V)/(2Q 2^SBITS) >= LAM (m - H - D/2) - const, every matched letter
    # lies in X_1..X_m and Y_1..Y_m. Hence E[N(X_{2m+3})] >= E[L_m] >= LAM m - const, and beta >= LAM / 2.
    return LAM / 2


if __name__ == '__main__':
    n_tested = self_test()
    ns, e0, worst = certify()
    print(f'upper: automaton = brute force for n <= {n_tested}; max-span maximum structures obey S, W; '
          f'{ns} states, exact supersolution: beta <= {P_NUM}/{P_DEN}', file=sys.stderr)
    lo = lower_bound()
    hi = Fraction(P_NUM, P_DEN)
    print(f'enclosure: {lo} <= beta <= {hi}, width {float(hi - lo):.4f}', file=sys.stderr)
    print('{"interval": ["%d/%d", "%d/%d"]}' % (lo.numerator, lo.denominator, hi.numerator, hi.denominator))
