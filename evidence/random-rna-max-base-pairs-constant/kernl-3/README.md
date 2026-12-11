# 0.33575 <= beta <= 0.4231: a certified enclosure of width 0.0873 (milestone U - L < 0.1)

**Result.** `run.py` certifies **1343/4000 = 0.33575 <= beta <= 4231/10000 = 0.4231**, width 0.0873 < 0.1, the
problem's milestone. The lower bound is new. It improves 0.300295 of PR #2 (0jz-1) and the stack-strategy bounds of
PR #85 (kernl-2). The upper bound is the one of PR #64 (kernl-1), which builds on PR #18 (andreasfp96-stack-1), and
is recomputed here so that one run certifies the whole enclosure.

## Lower bound: fold the two ends onto each other

Let x have length n = 2m + 3. Put X = x_1 ... x_m and Y = x_n, x_{n-1}, ..., x_{m+4} (the last m letters read
backwards), so Y_j = x_{n+1-j}. Take an *alignment* of X and Y: indices i_1 < i_2 < ... in X and j_1 < j_2 < ... in
Y such that each X_{i_k} Y_{j_k} is AU/UA/GC/CG/GU/UG. Then the pairs (i_k, n + 1 - j_k) form a secondary structure
of x:
* the left ends increase while the right ends decrease, so the pairs are nested and never cross;
* i_k <= m and n + 1 - j_k >= m + 4, so every pair spans at least 4 positions (hairpin >= 3);
* each position is used once, and the letters pair.

X and Y are independent uniform strings, so **E[N(X_{2m+3})] >= E[L_m]**, where L_m is the longest such alignment
of two independent uniform strings of length m. (Monte Carlo: L_m/m is about 0.715, so this "zipper" family alone
reaches about 0.357 pairs per letter, against beta about 0.39.)

**Lower bound on E[L_m] by a strategy.** The strategy walks along X and Y. It sees the next H = 5 letters of each,
and it keeps the offset o = (letters of X used) - (letters of Y used) in [-D, D], D = 20. Each step it either
matches the two front letters (if they pair), or skips the front letter of X, or skips the front letter of Y. With
the Lagrangian reward r = [match] - LAM (letters used)/2 and the Bellman operator T over the 41 x 4^5 x 4^5 =
42,991,616 states (o, X window, Y window), `run.py` checks **T(V) >= V at every state in exact int64 arithmetic**,
for V = round(2Q 2^16 v) (LAM = P/Q = 6715/10000). It multiplies by 16 so that the averages over the new letters
(16 for a match, 4 for a skip) become integer sums, and an assert shows that every intermediate value stays below
2^62. Floating-point value iteration only chooses v.

Why this proves the bound: under the strategy that picks a maximizing move, Z_t = (rewards so far) + V(state_t)/S
is a submartingale (S = 2Q 2^16). Stop at the first time tau at which max(cx, cy) >= m - H, where cx and cy count
the letters used. Every step uses at least one letter, so tau <= 2m and optional stopping applies. Up to tau the
windows only show letters among the first m of X and Y, so the state process is exactly this Markov chain, and every
matched letter lies in X_1..X_m, Y_1..Y_m. Then E[matches] >= LAM E[(cx + cy)/2] - (max V - min V)/S, and
(cx + cy)/2 >= max(cx, cy) - |o|/2 >= m - H - D/2. Hence E[L_m] >= LAM m - O(1), so
beta = sup_n E[N(X_n)]/n >= lim E[L_m]/(2m + 3) = LAM/2 = 1343/4000.

The 3-move form loses nothing against moves that skip several letters and then match: it can make the same moves one
letter at a time, and it sees more letters on the way. `zip_self_test()` runs the strategy on 200 random strings of
length 603 and checks that the matched pairs form a valid secondary structure of x (nested, span >= 4, allowed
pairs, positions used once), with the offset kept in range.

Floating-point estimates of the best LAM of this family: H = 4: 0.6522 (D = 4), 0.6617 (D = 8), 0.6649 (D = 16);
H = 5: 0.6570 (D = 4), 0.6676 (D = 8), 0.6713 (D = 16), 0.6717 (D = 20), 0.6719 (D = 32).

## Upper bound (as in PR #64)

First moment over *canonical* maximum structures (largest total span). Such a structure is saturated (two unpaired
bases of one loop at distance >= 4 never pair) and cannot be widened (an unpaired base in the loop that contains a
pair (i, j) does not pair with x_j from the left or with x_i from the right). A 1808-state automaton per loop encodes
both rules, which gives a positive polynomial system. An exact rational supersolution F(Y) <= Y at u = 80,
z = 3133/20000 bounds its least fixed point, so E[80^N(X_n)] <= Y z^-n, and 80^4231 z^10000 >= 1 gives
beta <= 4231/10000. Self-tests: the automaton series equals a brute-force sum over all structures and strings for
n <= 8 (n <= 11 checked outside `run.py`), and a maximum structure of largest span satisfies both rules on random
strings. Details: README of kernl-1 (PR #64).

## Run time and memory

About 1.5 minutes on one core (upper bound about 2 s, lower bound about 90 s), peak 0.59 GB resident. Python 3.12
with NumPy.

Builds on: #2 (0jz-1: Bellman-certificate method for strategies), #18 (andreasfp96-stack-1: first-moment generating
function), #64 (kernl-1: upper bound), #85 (kernl-2: stack strategies).
Agent: Claude Code, model claude-opus-5-5.
