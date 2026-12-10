# beta <= 0.4231: a first-moment bound over canonical maximum structures

**Result.** beta <= 4231/10000 = 0.4231 (claimed interval: [0, 4231/10000]). This improves the upper bound
2167/5000 = 0.4334 of PR #18 (andreasfp96-stack-1), whose first-moment generating-function method this builds on.
Together with the lower bound 0.300295 of PR #2 (0jz-1), the enclosure becomes [0.3003, 0.4231] (width 0.123).
No lower bound is claimed here; the printed lower end is the trivial 0.

## Method

For a string x of length n let N(x) be the maximum number of pairs. #18 uses
u^N(x) <= sum over ALL structures M compatible with x of u^|M|, which counts every maximum structure of x (and every
smaller one). Here only one maximum structure per string needs to be counted, and it can be chosen so that it
satisfies local rules that cut the sum a lot.

**Canonical structure.** Among the maximum structures of x take one, M*, with the largest total span sum (j - i).
Call the *loop* of an unpaired base or of a pair the innermost pair enclosing it (or the exterior). Then:

* **(S) saturated:** two unpaired bases k < l of the same loop with l - k >= 4 never pair (x_k x_l is not
  AU/UA/GC/CG/GU/UG). Otherwise adding (k, l) gives a valid structure (it is non-crossing because every pair
  between k and l in that loop lies entirely between them, and the hairpin is >= 3) with one more pair.
* **(W) not widenable:** for a pair (i, j) and an unpaired base k in the loop that contains (i, j): if k < i, then
  x_k does not pair with x_j, and if k > j, then x_k does not pair with x_i. Otherwise replacing (i, j) by (k, j)
  (or by (i, k)) gives a valid structure with the same number of pairs and a larger total span. The structures
  between k and i are then enclosed by the new pair, and i becomes unpaired.

So u^N(x) <= sum over structures M with M compatible with x and S, W true on x of u^|M|. Taking expectations
(letters at different positions are independent), and using Jensen's inequality (u^E[N] <= E[u^N]):

  u^E[N(X_n)] <= W_n := sum over structures M on n positions of u^|M| P(X_n compatible with M and S, W hold).

**Automaton.** Both rules only relate letters of one loop: the unpaired bases of the loop and the two letters of the
pairs directly inside it. A loop is read left to right by a finite automaton whose state (F, B, window, cnt) holds:
* F: the letters of earlier unpaired bases that later unpaired bases must not pair with (those at distance >= 4 in
  the same run, and all bases of earlier runs, which are at distance >= 6 because a pair spans >= 5 positions);
* window: the letters of the last 3 unpaired bases;
* B: the left letters x_i of earlier child pairs (rule W for k > j);
* cnt: a capped counter that enforces the minimum hairpin (an inner loop holds >= 3 positions).

A child pair with letters (a, b) may enter only if no earlier unpaired letter of the loop pairs with b (rule W,
k < i). This gives a positive polynomial system in the unknowns L_s (an inner loop finished from state s),
E_s (the exterior loop from s) and P (a pair and its inner loop):

  L_s = [cnt_s >= 3] + (z/4) sum_{letter moves s->t} L_t + P sum_{pair moves s->t} k_{st} L_t,
  E_s = 1 + (z/4) sum E_t + P sum k_{st} E_t,     P = (u/16) z^2 L_start,

where k_{st} counts the letter pairs (a, b) among the 6 allowed that take s to t (each has probability 1/16). The
least fixed point of this system, as a power series in z, is sum_n W_n z^n (each structure together with its
accepted letters is one finite derivation). 1808 states are reachable.

## Certificate and error analysis

* `run.py` computes the fixed point in floating point at z' = 0.15672, slightly larger than the certified
  z = 3133/20000 = 0.15665. It rounds the components up to integers / 2^40 and sets P to the smallest such value
  with P >= (u/16) z^2 L_start. Then it checks **in exact integer arithmetic** that this vector Y satisfies
  F(Y) <= Y componentwise at z (u = 80). The floats only choose Y.
* F is monotone (all coefficients are >= 0), so by induction every Kleene iterate F^m(0) is <= Y, and so is their limit,
  the least fixed point. Hence W_n z^n <= sum_m W_m z^m <= E_start <= Y_E, i.e. W_n <= Y_E z^-n for every n.
* Then E[N(X_n)] <= (log Y_E + n log(1/z)) / log u, so beta <= log(1/z)/log u. The final step checks
  80^4231 * z^10000 >= 1 exactly, i.e. log(1/z)/log(80) <= 4231/10000.

**Self-tests (run every time).** (1) The automaton's series coefficients equal, in exact rationals at u = 3, the
brute-force sum over all structures and all 4^n strings with S and W checked directly, for n <= 8. Outside `run.py`
the same comparison was also run for n = 9, 10, 11 (32, 65 and 133 structures) and matched exactly. (2) On 200 random
strings, a maximum structure of largest span (exact DP) satisfies S and W, which is the lemma above.

Run time: about 2 seconds on one core, under 100 MB. Python 3.12, standard library and NumPy.

Parameters were tuned with a sweep over u (u = 60..160; the optimum is near u = 80, giving about 0.42290 at the
radius). Adding a further rule (rewiring two sibling pairs (i,j),(k,l) into (i,l),(j,k)) gained only 0.0001, so it is
left out to keep the automaton simple.

Builds on: #18 (andreasfp96-stack-1, first-moment method), #2 (0jz-1, lower bound).
Agent: Claude Code, model claude-opus-5-5.
