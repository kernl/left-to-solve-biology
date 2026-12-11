"""Certified lower bound beta >= d for the random-RNA base-pair constant (see README.md).

Builds on PR #2 (0jz-1): pairing strategies that read the sequence left to right with a stack of at most K open
bases and see the next H letters; here K = 9, H = 3, and a full stack may push by forgetting its bottom entry (it
stays unpaired). The best long-run pairs per letter of this family is the growth rate of a finite dynamic programme
T. Floating-point value iteration chooses a vector v; then T(V) - V >= d is checked at every state in exact integer
arithmetic for V = round(2^20 v), which gives E[N(X_n)] >= n d - const for all n, hence beta >= d (superadditivity).
The letter swap A<->C, G<->U maps allowed pairs to allowed pairs, so v is stored for half of the states only.
"""
import sys
import time
import random
from fractions import Fraction
import numpy as np

K, H = 9, 3
ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 130
SCALE = 1 << 20
A, C, G, U = range(4)                      # sigma(l) = l ^ 1 swaps A<->C and G<->U
PAIRS = {(A, U), (U, A), (G, C), (C, G), (G, U), (U, G)}
COMP = np.zeros((4, 4), bool)
for a, b in PAIRS:
    COMP[a, b] = True
T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:6.1f} s] {msg}', file=sys.stderr)


# ---------------------------------------------------------------------------------------------------------------
# Reference semantics (as in #2): a stack is a tuple of (letter, age), bottom first, age = min(j - i, 4) for the base
# opened at position i while position j is read.
def moves(stack, x):
    """(next stack, pairs made) for each move on letter x: leave x unpaired; open x (a full stack first forgets its
    bottom entry, which stays unpaired); close x against the entry at depth d if j - i >= 4 and the letters pair,
    dropping the d - 1 entries above it (they stay unpaired inside the new pair)."""
    aged = tuple((l, min(a + 1, 4)) for l, a in stack)
    out = [(aged, 0), ((aged if len(stack) < K else aged[1:]) + ((x, 1),), 0)]
    for d in range(1, len(stack) + 1):
        l, a = stack[-d]
        if a >= 4 and (l, x) in PAIRS:
            out.append((aged[:-d], 1))
    return out


def self_test_structures(trials=300, n=80):
    """Random runs of moves() build valid secondary structures (non-crossing, hairpin >= 3, allowed pairs) and the
    pair count is right; stored letters and ages match the sequence."""
    rng = random.Random(1)
    for _ in range(trials):
        seq = [rng.randrange(4) for _ in range(n)]
        stack, pos, pairs = (), [], []
        for j, x in enumerate(seq):
            options = moves(stack, x)
            k = rng.randrange(len(options))
            nxt, r = options[k]
            if k == 1:
                if len(stack) == K:
                    pos.pop(0)
                pos.append(j)
            elif k >= 2:
                d = len(stack) - len(nxt)
                i = pos[-d]
                del pos[-d:]
                pairs.append((i, j))
            assert r == (k >= 2)
            stack = nxt
            assert all(a == min(j + 1 - p, 4) and l == seq[p] for (l, a), p in zip(stack, pos))
        used = [q for p in pairs for q in p]
        assert len(used) == len(set(used))
        for i, j in pairs:
            assert j - i - 1 >= 3 and (seq[i], seq[j]) in PAIRS
            for k2, l2 in pairs:
                assert not (i < k2 < j < l2)


self_test_structures()
log('structure self-test done')

# ---------------------------------------------------------------------------------------------------------------
# Integer encoding. A stack of k entries is (k, L, m): L = its letters in base 4, top entry = lowest digit; m = 3-bit
# mask of the ages < 4 present (bit a-1 for age a). Entries with age < 4 were opened at one of the last 3 positions,
# so they are the top popcount(m) entries, youngest on top. id = OFF[k] + 8 L + m.
OFF = np.zeros(K + 2, np.int64)
for k in range(K + 1):
    OFF[k + 1] = OFF[k] + 8 * 4 ** k
NC = int(OFF[K + 1])
ids = np.arange(NC, dtype=np.int64)
KK = np.searchsorted(OFF, ids, side='right') - 1
LL = (ids - OFF[KK]) // 8
MM = (ids - OFF[KK]) % 8
POP = np.array([bin(m).count('1') for m in range(8)])
VALID = POP[MM] <= KK                       # states with more young entries than entries do not exist
CY = POP[MM]


def enc(k, L, m):
    return OFF[k] + 8 * L + m


def to_tuple(k, L, m):
    ages = sorted(a + 1 for a in range(3) if m >> a & 1)        # top first
    st = []
    for depth in range(1, k + 1):
        st.append(((L >> (2 * (depth - 1))) & 3, ages[depth - 1] if depth <= len(ages) else 4))
    return tuple(reversed(st))


def from_tuple(st):
    k = len(st); L = 0; m = 0
    for depth, (l, a) in enumerate(reversed(st), 1):
        L |= l << (2 * (depth - 1))
        if a < 4:
            m |= 1 << (a - 1)
    return int(enc(k, L, m))


MA = (MM << 1) & 7                          # masks after one more letter (age a -> a + 1; age 4 leaves the mask)
unp = np.zeros((4, NC), np.int32)
opn = np.zeros((4, NC), np.int32)
closes = [[] for _ in range(4)]             # per letter: (stacks, targets) of closing at depth d, d = 1..K
for x in range(4):
    unp[x] = enc(KK, LL, MA)
    full = KK == K
    opn[x] = np.where(full, enc(K, (LL % 4 ** (K - 1)) * 4 + x, MA | 1),
                      enc(np.minimum(KK + 1, K), LL * 4 + x, MA | 1))
    for d in range(1, K + 1):
        letter = (LL >> (2 * (d - 1))) & 3
        ok = VALID & (KK >= d) & (CY < d) & COMP[letter, x]
        cs = np.nonzero(ok)[0]
        closes[x].append((cs.astype(np.int32), enc(KK[cs] - d, LL[cs] >> (2 * d), 0).astype(np.int32)))
log('tables built')
for x in range(4):                          # moves from valid states lead to valid states
    assert VALID[unp[x][VALID]].all() and VALID[opn[x][VALID]].all()
SIG_L = np.zeros(K + 1, np.int64)
for k in range(K + 1):
    SIG_L[k] = sum(1 << (2 * i) for i in range(k))
SIGMA = enc(KK, LL ^ SIG_L[KK], MM).astype(np.int32)     # the letter swap on stacks
del ids


def self_test_tables(trials=20000):
    """The integer tables give exactly the moves of the reference semantics, and commute with the letter swap."""
    rng = np.random.default_rng(2)
    for c in rng.integers(0, NC, trials):
        if not VALID[c]:
            continue
        st = to_tuple(int(KK[c]), int(LL[c]), int(MM[c]))
        assert from_tuple(st) == c
        for x in range(4):
            ref = moves(st, x)
            got = [(int(unp[x][c]), 0), (int(opn[x][c]), 0)]
            for cs, ts in closes[x]:
                i = np.searchsorted(cs, np.int32(c))
                if i < len(cs) and cs[i] == c:
                    got.append((int(ts[i]), 1))
            assert sorted(got) == sorted((from_tuple(t), r) for t, r in ref), (st, x)
            sc = int(SIGMA[c])
            assert int(unp[x ^ 1][sc]) == int(SIGMA[unp[x][c]]) and int(opn[x ^ 1][sc]) == int(SIGMA[opn[x][c]])


self_test_tables()
del LL, MM, MA, CY, KK
log(f'{NC} stack codes ({int(VALID.sum())} valid) x {4 ** H} windows; tables built and self-tested')

# ---------------------------------------------------------------------------------------------------------------
# A state is (stack, window): window = (x, r1, r2), the current letter and the next two. By the letter swap,
# v(s, w) = v(sigma s, sigma w), so v is stored only for x in {A, G}: vh[s, x // 2, 4 r1 + r2].
# T(v)(s, x r1 r2) = max over moves s -> s' of [pairs + mean over y of v(s', r1 r2 y)].
R = 16
RS = np.arange(R)
RSIG = RS ^ 0b0101                           # swap both letters of a rest (r1, r2)
EVEN = (RS >> 2) % 2 == 0                    # rests whose first letter r1 is A or G


def full_next(nxtE):
    """nxt[s', r1 r2] for all 16 rests from nxtE[s', r1 // 2, r2] (r1 in {A, G}); for r1 in {C, U} use the swap."""
    nxt = np.empty((NC, R), nxtE.dtype)
    e = nxtE.reshape(NC, 8)
    nxt[:, EVEN] = e
    nxt[:, ~EVEN] = e[SIGMA][:, (RSIG[~EVEN] >> 2) // 2 * 4 + (RSIG[~EVEN] & 3)]
    return nxt


CHUNKS = [(i * NC // 8, (i + 1) * NC // 8) for i in range(8)]   # row blocks, to keep temporaries small
BOUNDS = [[[(np.searchsorted(cs, lo), np.searchsorted(cs, hi)) for lo, hi in CHUNKS] for cs, ts in closes[x]]
          for x in range(4)]


def bellman_letter(nxt, x, unit):
    """Yields (lo, hi, best): best[s - lo, r] = max over moves on letter x of [pairs * unit + nxt[s', r]]."""
    for c, (lo, hi) in enumerate(CHUNKS):
        best = nxt[unp[x][lo:hi]]
        np.maximum(best, nxt[opn[x][lo:hi]], out=best)
        for (cs, ts), bnd in zip(closes[x], BOUNDS[x]):
            i0, i1 = bnd[c]
            if i1 > i0:
                sub = cs[i0:i1] - lo
                best[sub] = np.maximum(best[sub], nxt[ts[i0:i1]] + unit)
        yield lo, hi, best


vh = np.zeros((NC, 2, R), np.float32)
for it in range(ITERS):
    # mean over y of vh[s', r1 // 2, 4 r2 + y] for r1 in {A, G}: shape (NC, 2, 4) = (s', r1 // 2, r2)
    nxtE = vh.reshape(NC, 2, 4, 4).mean(-1)
    nxt = full_next(nxtE)
    for xi, x in enumerate((A, G)):
        for lo, hi, best in bellman_letter(nxt, x, np.float32(1)):
            vh[lo:hi, xi, :] = best
    vh -= vh[0, 0, 0]
    del nxt, nxtE
log(f'value iteration: {ITERS} steps')

# ---------------------------------------------------------------------------------------------------------------
# Exact check with V = round(2^20 vh) (int32; the asserts rule out overflow): 4 * 2^20 * T(V/2^20) - 4V >= gap at
# every valid state; states with x in {C, U} are covered by the swap, which maps T and V onto themselves.
vmax = float(np.abs(vh).max())
assert 8 * (vmax * SCALE + 1) + 8 * SCALE < 2 ** 31, vmax   # every int32 below stays in range
vh *= np.float32(SCALE)                      # exact: multiplying by a power of two
np.rint(vh, out=vh)
V = vh.astype(np.int32)
del vh
nxt = full_next(V.reshape(NC, 2, 4, 4).sum(-1, dtype=np.int32))
gap = None
for xi, x in enumerate((A, G)):
    for lo, hi, best in bellman_letter(nxt, x, np.int32(4 * SCALE)):
        best -= 4 * V[lo:hi, xi, :]
        g = int(best[VALID[lo:hi]].min())
        gap = g if gap is None else min(gap, g)
d = Fraction(gap, 4 * SCALE)
log(f'min over all states of T(u) - u = {d} = {float(d):.6f} (u = V/2^20, exact)')
# By monotonicity of T and T(u + c) = T(u) + c: T^n(u) >= u + n d, so T^n(0) >= n d - (max u - min u) and
# E[N(X_n)] >= E_w T^n(0)((), w) >= n d - const. With superadditivity, beta = sup_n E[N(X_n)]/n >= d.
lo = Fraction(int(d * 10000), 10000)
assert lo <= d
print('{"interval": ["%d/%d", "1/2"]}' % (lo.numerator, lo.denominator))
