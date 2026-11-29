Review this addition to a quantization refiner before it is used. Reply in at most 8 numbered points, each labelled measured, inference or guess; lead with any correctness bug.

Context: the refiner (excerpt below: its docstring, candidate pickers and refine loop) changes only grid indices and signs of IQ2_S / IQ3_XXS blocks (llama.cpp formats; groups of 8 or 4 weights share a grid index; IQ3_XXS signs have a parity constraint across a pair of groups) to minimise J = tr(E H E^T), E = dequantized - target weights, H = G + 0.1 diag G, G the input Gram of one expert. It starts from llama-quantize's codes and runs coordinate-descent sweeps over groups. The new code adds an optional start: one GPTQ/LDLQ-style error-feedback pass over the groups in the same order, keeping block scales, then the usual sweeps. Questions: is the derivation (H = U U^T with U upper, group target t = w - f U_b^{-1}, metric U_b U_b^T) right for this column order; is reusing the pickers via Rg = (cur - t) Gb exact for both formats, including the IQ2_S sign heuristics and the IQ3_XXS partner parity; anything numerically fragile (zero input columns, the ridge); are the tests adequate; and is the output-gain floor (anchored at whatever start is used) a problem when the start is the feedback pass.

=== diff ===
diff --git a/scripts/refine-codes.py b/scripts/refine-codes.py
index 7a4a81c..76f6df3 100644
--- a/scripts/refine-codes.py
+++ b/scripts/refine-codes.py
@@ -516,6 +516,53 @@ def refine(f: Fmt, raw: np.ndarray, w: np.ndarray, g: np.ndarray, max_sweeps: in
     return raw, dq, sweeps
 
 
+# ---- error-feedback start (--init ldlq, amendment 27 note 3) ------------------------------------------------------
+# One pass over the groups in the refiner's order, keeping d and the sub-block scales. With H = U U^T (U upper
+# triangular), J = sum_j (sum_{i<=j} e_i U_ij)^2, so group k's own terms are ||e_k U_b + f||^2 with f = E_done U[:, k]
+# from the groups already set. The best code for group k given them is the candidate nearest to the target
+# t = w_k - f U_b^-1 under the metric U_b U_b^T; later groups then compensate in turn. The pickers rank by
+# v^T Gb v + 2 v.(Rg - Gb cur), so Gb = U_b U_b^T and Rg = (cur - t) Gb give exactly that ranking.
+
+def upper_factor(h: np.ndarray, ridge_rel: float = 1e-6) -> np.ndarray:
+    """U upper triangular with h + ridge I = U U^T (ridge = ridge_rel * mean diag h, for zero input columns)."""
+    n = h.shape[0]
+    a = h + ridge_rel * float(np.mean(np.diag(h))) * np.eye(n)
+    lo = np.linalg.cholesky(a[::-1, ::-1])  # a reversed = L L^T, so a = (P L P)(P L P)^T with P L P upper
+    return np.ascontiguousarray(lo[::-1, ::-1])
+
+
+def ldlq_start(f: Fmt, raw: np.ndarray, w: np.ndarray, h: np.ndarray, ridge_rel: float = 1e-6) -> np.ndarray:
+    """raw uint8 [rows, row_bytes] (not modified), w float32 [rows, cols], h float64 [cols, cols] symmetric.
+    Returns new raw: every group's code chosen in one error-feedback pass; d and scale bits unchanged."""
+    raw = raw.copy()
+    db, idx, neg = fields(f, raw)
+    dq = values(f, db, idx, neg)
+    w64 = w.astype(np.float64)
+    u = upper_factor(h, ridge_rel)
+    k, ngroups = f.k, db.shape[1]
+    S = np.zeros_like(w64)  # E_done @ U, over the groups already set
+    ridge = ridge_rel * float(np.mean(np.diag(h)))
+    with np.errstate(all="ignore"):
+        for gi in range(ngroups):
+            c = slice(gi * k, gi * k + k)
+            ub = u[c, c]
+            gb = ub @ ub.T
+            t = w64[:, c] - np.linalg.solve(ub.T, S[:, c].T).T  # w - f U_b^-1, f = S[:, c]
+            cur = dq[:, c].astype(np.float64)
+            rg = (cur - t) @ gb
+            if f.qtype == Q.IQ2_S:
+                ci, cn = _pick_iq2s(f, gb, rg, cur, db[:, gi], neg[:, gi], ridge)
+                cn = _polish_iq2s(f, gb, rg, cur, db[:, gi], ci, cn)
+            else:
+                ci, cn = _pick_iq3xxs(f, gb, rg, cur, db[:, gi], neg[:, gi ^ 1])
+            v = db[:, gi, None] * f.grid[ci] * np.where(cn, np.float32(-1), np.float32(1))
+            rows = np.arange(raw.shape[0])
+            set_group(f, raw, rows, gi, ci, cn)
+            idx[:, gi], neg[:, gi], dq[:, c] = ci, cn, v
+            S += (v.astype(np.float64) - w64[:, c]) @ u[c, :]
+    return raw
+
+
 # ---- driver -------------------------------------------------------------------------------------------------------
 
 _W: dict = {}
@@ -548,6 +595,7 @@ def _worker_init(quant, bf16, grams):
 def _one(job):
     layer, e, sweeps, tol, ridge_rel, shrink, min_tokens, gain_guard, *rest = job
     scales = bool(rest and rest[0])  # amendment 20; 8-field jobs (older callers) run codes only
+    init = rest[1] if len(rest) > 1 else "quant"  # amendment 27 note 3
     n = f"blk.{layer}.ffn_gate_up_exps.weight"
     tq, tb = _W["q"][n], _W["b"][n]
     f = FMTS[tq.tensor_type]
@@ -571,7 +619,15 @@ def _one(job):
                else f"{neg_d} blocks with negative d (sign rule assumes d > 0)")
         rec.update(skipped=why, sweeps=[], seconds=round(time.time() - t0, 2))
         return layer, e, raw0, rec
-    raw1, dq1, sw = refine(f, raw0, w, h, sweeps, tol, ridge_rel, g_report=g, gain_guard=gain_guard, scales=scales)
+    start = raw0
+    if init == "ldlq":
+        start = ldlq_start(f, raw0, w, h, ridge_rel)
+        validate(f, start)
+        e0 = decode(f, raw0).astype(np.float64) - w64
+        e1 = decode(f, start).astype(np.float64) - w64
+        with np.errstate(all="ignore"):
+            rec["ldlq"] = {"J_quant": float(np.sum(e0 * (e0 @ h))), "J_ldlq": float(np.sum(e1 * (e1 @ h)))}
+    raw1, dq1, sw = refine(f, start, w, h, sweeps, tol, ridge_rel, g_report=g, gain_guard=gain_guard, scales=scales)
     if gain_guard and sw and sw[-1]["min_row_ogain_change"] < -1e-9:
         raise AssertionError(f"layer {layer} expert {e}: a row's output gain fell by {sw[-1]['min_row_ogain_change']:.3g}")
     validate(f, raw1, dq1)
@@ -602,6 +658,9 @@ def main() -> None:
                     help="drop amendment 9c's per-row output-gain floor (offline record only)")
     ap.add_argument("--scales", action="store_true",
                     help="amendment 20: after each sweep's code moves, also move sub-block scales and fp16 d (scale_step)")
+    ap.add_argument("--init", choices=("quant", "ldlq"), default="quant",
+                    help="start from --quant's codes, or from one error-feedback pass over them (amendment 27 note 3); "
+                         "with ldlq the output-gain floor is anchored at the ldlq codes")
     ap.add_argument("--workers", type=int, default=1, help="experts refined in parallel processes")
     ap.add_argument("--out", default="models/refined/gu-refined-6-20.gguf")
     ap.add_argument("--min-free", type=int, default=30)
@@ -631,7 +690,7 @@ def main() -> None:
            "layers": {str(l): {"type": qt[f"blk.{l}.ffn_gate_up_exps.weight"].tensor_type.name, "experts": []}
                       for l in args.layers}}
     del qt
-    jobs = [(l, e, args.sweeps, args.tol, args.ridge, args.shrink, args.min_tokens, args.gain_guard, args.scales)
+    jobs = [(l, e, args.sweeps, args.tol, args.ridge, args.shrink, args.min_tokens, args.gain_guard, args.scales, args.init)
             for l in args.layers for e in experts]
     t0 = time.time()
 
diff --git a/tests/test_refine_codes.py b/tests/test_refine_codes.py
index f3cc332..7dfe605 100644
--- a/tests/test_refine_codes.py
+++ b/tests/test_refine_codes.py
@@ -451,3 +451,48 @@ def test_refine_with_scales_moves_scales_and_tracks_the_objective(qt, guard):
         gain = lambda q: np.einsum("ri,ri->r", q.astype(np.float64), u) / np.einsum("ri,ri->r", w.astype(np.float64), u)
         assert np.all(gain(dq1) >= gain(dq) - 1e-12)
     rc.validate(f, out1, dq1)
+
+
+# (6) amendment 27 note 3: the error-feedback start
+def test_upper_factor():
+    rng = np.random.default_rng(7)
+    h = correlated_gram(24, 500, rng)
+    u = rc.upper_factor(h, 0.0)
+    assert np.allclose(np.tril(u, -1), 0)
+    np.testing.assert_allclose(u @ u.T, h, rtol=1e-10, atol=1e-8 * np.abs(h).max())
+
+
+def _j(f, raw, w, h):
+    e = rc.decode(f, raw).astype(np.float64) - w.astype(np.float64)
+    return float(np.sum(e * (e @ h)))
+
+
+@pytest.mark.parametrize("qt", TYPES)
+def test_ldlq_diagonal_equals_one_sweep(qt):
+    """With a diagonal objective the groups decouple, so the pass equals one unguarded coordinate sweep."""
+    f = rc.FMTS[qt]
+    rng = np.random.default_rng(8)
+    raw = random_raw(f, 10, 2, rng)
+    w = (rc.decode(f, raw) + 0.004 * rng.standard_normal((10, 512))).astype(np.float32)
+    h = np.diag(rng.uniform(0.5, 2.0, 512))
+    a = rc.ldlq_start(f, raw, w, h, 0.0)
+    b, _, _ = rc.refine(f, raw, w, h, max_sweeps=1, tol=0.0, gain_guard=False)
+    assert _j(f, a, w, h) == pytest.approx(_j(f, b, w, h), rel=1e-9)
+
+
+@pytest.mark.parametrize("qt", TYPES)
+def test_ldlq_feedback_beats_rounding_blind_to_correlation(qt):
+    """On strongly correlated inputs the pass beats the same pass under diag(h) (no feedback), scored under h,
+    beats a random start, keeps d and scale bits, and stays representable."""
+    f = rc.FMTS[qt]
+    rng = np.random.default_rng(9)
+    raw = random_raw(f, 12, 2, rng)
+    w = (rc.decode(f, raw) + 0.004 * rng.standard_normal((12, 512))).astype(np.float32)
+    h = correlated_gram(512, 2000, rng)
+    a = rc.ldlq_start(f, raw, w, h)
+    d = rc.ldlq_start(f, raw, w, np.diag(np.diag(h)))
+    assert _j(f, a, w, h) < 0.9 * _j(f, d, w, h)
+    assert _j(f, a, w, h) < _j(f, raw, w, h)
+    rc.validate(f, a)
+    m = rc.fixed_bits_mask(f, raw.shape[1])
+    np.testing.assert_array_equal(a & m, raw & m)

=== refiner excerpt ===
"""Code-level refinement of IQ2_S / IQ3_XXS gate_up experts under the full input Gram (Addendum H amendment 9).

    python scripts/refine-codes.py [--quant models/v2a.gguf] [--bf16 models/Inkling-2-Mini-BF16.gguf]
        [--grams models/grams/gu-6-20] [--layers 6 20] [--experts 0:128:1] [--workers 4]
        [--out models/refined/gu-refined-6-20.gguf]

Keeps every block's fp16 d and 4-bit sub-block scales; changes only grid indices and signs. Per expert, with
E = dequantized minus BF16 (all 2304 rows at once, float64) and the full symmetric Gram G (gram-error.py's
symmetrise of the upper triangle), the objective is J = tr(E H E^T) with H = G + shrink * Diag(G), separable over
rows; R = E H. Amendment 9b guards (defaults): shrink = 0.1, and only experts with at least --min-tokens = 2304
Gram tokens are refined (fewer tokens than inputs means a rank-deficient G); the others keep --quant's bytes, as do
experts with any negative fp16 block scale d (legal, but the IQ2_S sign rule assumes d > 0; none occur in v2m).
Amendment 9c (default; --no-gain-guard drops it): a move is accepted only if dJ < 0 and the row's output gain
(q_r H w_r^T) / (w_r H w_r^T) does not fall below its llama-quantize value; candidates that would break it are left
out of the ranking, so each row takes its best feasible candidate (H w_r^T is precomputed per expert; a move
changes the numerator by d . (H w_r^T)[idx]). --shrink 0 --min-tokens 0 --no-gain-guard gives amendment 9 as first
registered. Below, "G" in the search means H.

One group = the values that share one grid index: 8 inputs for IQ2_S, 4 for IQ3_XXS. For group columns idx, all
rows at once:
  delta* = -solve(G[idx,idx] + ridge I, R[:,idx]^T)^T, ridge = 1e-6 * mean(diag G) (used for delta* only)
  IQ2_S candidates (Astra review point 1): all 1024 grid magnitudes, each with three sign patterns per row:
    (i) target: sign(current + delta*) (current sign where that is exactly 0);
    (ii) separable: weight by weight, the sign that minimises the row's exact dJ with the group's other weights held
      at their current values: dJ_i = H_ii v_i^2 + 2 v_i (R_i - H_ii cur_i) + const, v_i = db * m_i * s_i; the
      square does not depend on the sign, so s_i = -sign(db * (R_i - H_ii cur_i)) (current sign where that is 0).
      Every grid magnitude m_i is positive, so this pattern is the same for all 1024 magnitudes; IQ2_S stores the
      8 signs freely (no parity), so every pattern is representable;
    (iii) current: the code's own signs.
    The ranked winner over these 3 x 1024 candidates then gets a sign polish: single sign flips of the winner, weights
    0..7 in order, each taken if it lowers the exact dJ (and keeps the output-gain floor when guarded), repeated
    until no flip helps (at most 16 passes). The separable rule ignores the coupling H_ij between new values of the
    same group, so on its own it can flip two correlated weights together and lose; the polish then finds the
    single flip (Astra's example: 205.8 -> 17).
  IQ3_XXS candidates: all 256 grids x the 8 sign patterns whose parity keeps the 8-value sign word even (the
    partner group of the word is held fixed; ksigns stores 7 bits and sets the 8th to make the count of minus
    signs even). Exhaustive, so delta* is not needed there.
  Candidates are ranked by the expansion dJ(v) = v^T Gb v + 2 v.(R_idx - Gb cur) + const (one BLAS product);
  the winner per row is then scored exactly, dJ = 2 d.R[:,idx] + d G[idx,idx] d with d = v - cur in weight units
  (v = db * grid * sign in float32, exactly as gguf-py decodes it; float64 arithmetic, unregularised G), and
  accepted if dJ < 0. Accepted rows update E[:, idx], R += d G[idx, :] and the raw block bytes.
Output-gain floor (amendment 9c; Astra review point 3): per row the change of the numerator q_r H w_r^T from
llama-quantize's value is tracked from 0 as the sum of the accepted moves' d . (H w_r^T)[idx], and a move is taken
only if that change stays >= 0 (comparing the full numerator with its start lets float rounding hide a tiny loss).
Processing order: groups by ascending input column (block 0 group 0, 1, ..., then block 1, ...), all rows in
parallel; experts in ascending index. A sweep visits every group once; R and J are recomputed from E at each
sweep start; sweeps repeat until (J_before - J_after) / J_before < 1e-4 or 4 sweeps (J under H).

Outputs: a GGUF holding only blk.L.ffn_gate_up_exps.weight for the given layers (type, shape and byte layout as in
--quant; written to a per-process .part, then renamed) and a JSON log next to it, both carrying the same run id (the
GGUF as refine.run_id), so a log is attributed to a file only when they match (per layer and expert: J under H and under G,
J / tr(W H W^T) as relreg_*, J_G / tr(W G W^T) as rel_*, null where the denominator is not > 0 (Astra review point 2),
before/after each sweep, the output gain at the start and end of each sweep, accepted moves, the tracked J from the summed accepted dJ, seconds). Every expert is
checked: the decoder equals gguf-py's dequantize bit for bit before and after, d and scale bits are unchanged,
and every group decodes to a representable code.
"""

import argparse
import importlib.util
import json
def _feasible(score, lin_u, thr):
    """Mask candidates whose output-gain numerator would fall below the row's floor (amendment 9c)."""
    return score if thr is None else np.where(lin_u >= thr[:, None], score, np.inf)


def _pick_iq2s(f, Gb, Rg, cur, db, neg_cur, ridge, uw=None, thr=None):
    """uw [rows, k] = (H w_r^T) on the group's columns, thr [rows]: with both, only candidates with v . uw >= thr are
    ranked (the output-gain guard); rows with no feasible candidate return an arbitrary one, rejected later."""
    with np.errstate(all="ignore"):  # Accelerate's BLAS raises spurious FP flags under numpy on macOS
        return _pick_iq2s_(f, Gb, Rg, cur, db, neg_cur, ridge, uw, thr)


def _iq2s_sign_patterns(Gb, Rg, cur, db, neg_cur, ridge):
    """The documented IQ2_S sign patterns [target, separable, current], each bool [rows, k] (True = minus)."""
    k = Gb.shape[0]
    with np.errstate(all="ignore"):
        try:
            delta = -np.linalg.solve(Gb + ridge * np.eye(k), Rg.T).T
        except np.linalg.LinAlgError:  # singular group (possible with --ridge 0): least-squares target instead
            delta = -np.linalg.lstsq(Gb + ridge * np.eye(k), Rg.T, rcond=None)[0].T
    tgt = cur + delta
    negt = np.where(tgt == 0, neg_cur, tgt < 0)
    lin = db.astype(np.float64)[:, None] * (Rg - np.diag(Gb) * cur)  # sign s_i minimises 2 s_i * lin_i
    negs = np.where(lin == 0, neg_cur, lin > 0)
    return [negt, negs, np.asarray(neg_cur, dtype=bool)]


def _pick_iq2s_(f, Gb, Rg, cur, db, neg_cur, ridge, uw, thr):
    k = f.k
    b = Rg - cur @ Gb
    iu, ju = np.triu_indices(k)
    coef = np.where(iu == ju, 1.0, 2.0)
    P = f.grid[:, iu].astype(np.float64) * f.grid[:, ju]  # [n_grid, k(k+1)/2]
    B = np.hstack([P, f.grid.astype(np.float64)])
    d64 = db.astype(np.float64)[:, None]
    rows = np.arange(len(cur))
    best_s = np.full(len(cur), np.inf)
    best_i = np.zeros(len(cur), dtype=np.int64)
    best_n = np.zeros((len(cur), k), dtype=bool)
    for negp in _iq2s_sign_patterns(Gb, Rg, cur, db, neg_cur, ridge):
        sig = np.where(negp, -1.0, 1.0)
        feat = Gb[iu, ju] * coef * sig[:, iu] * sig[:, ju]  # [rows, k(k+1)/2]
        A = np.hstack([d64 ** 2 * feat, 2 * d64 * sig * b])
        score = A @ B.T
        if thr is not None:
            score = _feasible(score, (d64 * sig * uw) @ f.grid.T.astype(np.float64), thr)
        i = np.argmin(score, axis=1)
        s = score[rows, i]
        better = s < best_s  # ties keep the earlier pattern
        best_s[better], best_i[better], best_n[better] = s[better], i[better], negp[better]
    return best_i, best_n


def _polish_iq2s(f, Gb, Rg, cur, db, ci, cn, uw=None, thr=None, max_passes=16):
    """Single sign flips of the IQ2_S winner (grid index ci, signs cn): weight i flips if that lowers the exact
    dJ = 2 d.R + d G d (d = v - cur) and, with thr, keeps v . uw >= thr. Returns the new signs [rows, k]."""
    with np.errstate(all="ignore"):
        cn = np.array(cn, dtype=bool)
        v = (db[:, None] * f.grid[ci] * np.where(cn, np.float32(-1), np.float32(1))).astype(np.float64)
        d = v - cur
        Gd = d @ Gb
        lin = np.einsum("ri,ri->r", v, uw) if thr is not None else None
        for _ in range(max_passes):
            moved = False
            for i in range(f.k):
                dl = -2 * v[:, i]
                ch = 2 * dl * (Rg[:, i] + Gd[:, i]) + dl * dl * Gb[i, i]
                ok = ch < 0
                if thr is not None:
                    ok &= lin + dl * uw[:, i] >= thr
                if not ok.any():
                    continue
                a = np.nonzero(ok)[0]
                v[a, i] = -v[a, i]
                d[a, i] += dl[a]
                Gd[a] += dl[a, None] * Gb[i][None]
                if lin is not None:
                    lin[a] += dl[a] * uw[a, i]
                cn[a, i] = ~cn[a, i]
                moved = True
            if not moved:
                break
    return cn


_PATS = np.array([[(p >> i) & 1 for i in range(4)] for p in range(16)], dtype=bool)
_PATS_BY_PAR = [_PATS[np.array([bin(p).count("1") % 2 == q for p in range(16)])] for q in (0, 1)]  # 8 each


def _pick_iq3xxs(f, Gb, Rg, cur, db, neg_partner, uw=None, thr=None):
    with np.errstate(all="ignore"):
        return _pick_iq3xxs_(f, Gb, Rg, cur, db, neg_partner, uw, thr)


def _pick_iq3xxs_(f, Gb, Rg, cur, db, neg_partner, uw, thr):
    n_grid = f.grid.shape[0]
    b = Rg - cur @ Gb
    par = neg_partner.sum(axis=1) % 2  # this group's parity must equal the partner's for an even word
    cidx = np.zeros(len(cur), dtype=np.int64)
    cneg = np.zeros((len(cur), f.k), dtype=bool)
    d64 = db.astype(np.float64)
    for q in (0, 1):
        r = np.nonzero(par == q)[0]
        if len(r) == 0:
            continue
        pats = _PATS_BY_PAR[q]  # [8, 4]
        cv = (np.where(pats, -1.0, 1.0)[:, None, :] * f.grid[None].astype(np.float64)).reshape(-1, f.k)  # [8*n_grid, k]
        qc = np.einsum("ci,ci->c", cv @ Gb, cv)
        A = np.hstack([(d64[r] ** 2)[:, None], 2 * d64[r][:, None] * b[r]])
        B = np.vstack([qc[None], cv.T])
        score = A @ B
        if thr is not None:
            score = _feasible(score, d64[r][:, None] * (uw[r] @ cv.T), thr[r])
        best = np.argmin(score, axis=1)
        cidx[r] = best % n_grid
        cneg[r] = pats[best // n_grid]
    return cidx, cneg


# ---- scale step (amendment 20, --scales) --------------------------------------------------------------------------
# value = ((d * (0.5 + s) * c) * grid) * sign in float32, c = 0.25 (IQ2_S, s per 16 values) or 0.5 (IQ3_XXS, s per
# 32 values, the top nibble of each aux word). The step changes only s nibbles and fp16 d, never codes or signs.

def _sub_len(f: Fmt) -> int:
    return 16 if f.qtype == Q.IQ2_S else 32

def refine(f: Fmt, raw: np.ndarray, w: np.ndarray, g: np.ndarray, max_sweeps: int = 4, tol: float = 1e-4,
           ridge_rel: float = 1e-6, g_report: np.ndarray | None = None, gain_guard: bool = True, scales: bool = False):
    """raw uint8 [rows, row_bytes] (not modified), w float32 [rows, cols] (the target), g float64 [cols, cols]
    symmetric, the matrix of the objective. With g_report, also logs J under that matrix (JG_before/after).
    gain_guard (amendment 9c): a move is accepted only if dJ < 0 and the row's output gain
    (q_r g w_r^T) / (w_r g w_r^T) stays >= its starting value; candidates breaking that are not ranked.
    Returns (new raw, new values float32, list of per-sweep dicts)."""
    raw = raw.copy()
    db, idx, neg = fields(f, raw)
    dq = values(f, db, idx, neg)
    w64 = w.astype(np.float64)
    E = dq.astype(np.float64) - w64
    with np.errstate(all="ignore"):
        U = w64 @ g  # rows of g w_r^T (g symmetric)
    den_r = np.einsum("ri,ri->r", w64, U)
    num0 = np.einsum("ri,ri->r", dq.astype(np.float64), U)  # the starting (llama-quantize) numerators
    gch = np.zeros(len(num0))  # tracked change of each row's numerator from num0 (Astra point 3)
    ridge = ridge_rel * float(np.mean(np.diag(g)))
    k, ngroups = f.k, db.shape[1]
    sweeps = []
    for s in range(max_sweeps):
        t0 = time.time()
        with np.errstate(all="ignore"):  # Accelerate's BLAS raises spurious FP flags under numpy on macOS
            R = E @ g
        j0 = float(np.sum(E * R))
        if g_report is not None:
            with np.errstate(all="ignore"):
                jg0 = float(np.sum(E * (E @ g_report)))
        num_start = np.einsum("ri,ri->r", dq.astype(np.float64), U)  # this sweep's starting numerators
        tracked, acc_n, blocked = j0, 0, 0
        for gi in range(ngroups):
            c = slice(gi * k, gi * k + k)
            Gb, Rg, cur = g[c, c], R[:, c], dq[:, c].astype(np.float64)
            uw = U[:, c]
            thr = np.einsum("ri,ri->r", cur, uw) - gch if gain_guard else None
            with np.errstate(all="ignore"):
                if f.qtype == Q.IQ2_S:
                    ci, cn = _pick_iq2s(f, Gb, Rg, cur, db[:, gi], neg[:, gi], ridge, uw, thr)
                    cn = _polish_iq2s(f, Gb, Rg, cur, db[:, gi], ci, cn, uw, thr)
                else:
                    ci, cn = _pick_iq3xxs(f, Gb, Rg, cur, db[:, gi], neg[:, gi ^ 1], uw, thr)
                v = db[:, gi, None] * f.grid[ci] * np.where(cn, np.float32(-1), np.float32(1))  # float32, as decode
                dd = v.astype(np.float64) - cur
                dj = 2 * np.sum(dd * Rg, axis=1) + np.einsum("ri,ri->r", dd @ Gb, dd)
                dnum = np.einsum("ri,ri->r", dd, uw)
            ok = dj < 0
            if gain_guard:
                keep = gch + dnum >= 0
                blocked += int(np.sum(ok & ~keep))
                ok &= keep
            a = np.nonzero(ok)[0]
            if len(a) == 0:
                continue
            dq[a, c] = v[a]
            E[a, c] = v[a].astype(np.float64) - w64[a, c]
            with np.errstate(all="ignore"):
                R[a] += dd[a] @ g[c, :]
            set_group(f, raw, a, gi, ci[a], cn[a])
            idx[a, gi], neg[a, gi] = ci[a], cn[a]
            gch[a] += dnum[a]
            tracked += float(dj[a].sum())
            acc_n += len(a)
        sc_s = sc_d = sc_b = 0
        if scales:
            sc_s, sc_d, sc_b, sc_dj = scale_step(f, raw, dq, E, R, U, w64, g, gch, gain_guard)
            tracked += sc_dj
            db, idx, neg = fields(f, raw)  # the code search of the next sweep uses the new scales
        with np.errstate(all="ignore"):
            j1 = float(np.sum(E * (E @ g)))
        num_now = np.einsum("ri,ri->r", dq.astype(np.float64), U)  # recomputed, not tracked
        pos = den_r > 0
        sweeps.append({"sweep": s + 1, "J_before": j0, "J_after": j1, "J_tracked": tracked, "accepted": acc_n,
                       "gain_blocked": blocked, "scale_moves": sc_s, "d_moves": sc_d, "scale_gain_blocked": sc_b, "ogain_before": _ratio(num_start.sum(), den_r.sum()),
                       "ogain_after": _ratio(num_now.sum(), den_r.sum()),
                       "min_row_ogain_change": float(np.min((num_now[pos] - num0[pos]) / den_r[pos])) if pos.any() else 0.0,
                       "seconds": round(time.time() - t0, 2)})
        if g_report is not None:
            with np.errstate(all="ignore"):
                sweeps[-1].update(JG_before=jg0, JG_after=float(np.sum(E * (E @ g_report))))
        if j0 <= 0 or (j0 - j1) / j0 < tol:
            break
    return raw, dq, sweeps


# ---- error-feedback start (--init ldlq, amendment 27 note 3) ------------------------------------------------------
# One pass over the groups in the refiner's order, keeping d and the sub-block scales. With H = U U^T (U upper
# triangular), J = sum_j (sum_{i<=j} e_i U_ij)^2, so group k's own terms are ||e_k U_b + f||^2 with f = E_done U[:, k]
# from the groups already set. The best code for group k given them is the candidate nearest to the target
# t = w_k - f U_b^-1 under the metric U_b U_b^T; later groups then compensate in turn. The pickers rank by
# v^T Gb v + 2 v.(Rg - Gb cur), so Gb = U_b U_b^T and Rg = (cur - t) Gb give exactly that ranking.

