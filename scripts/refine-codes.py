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

Outputs: a GGUF holding only blk.L.ffn_<kind>_exps.weight (--kind gate_up or down) for the given layers (type, shape and byte layout as in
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
import os
import sys
import time
from pathlib import Path

import numpy as np

import gguf
from gguf import GGMLQuantizationType as Q
from gguf import quants as gq
from gguf.quants import dequantize

_spec = importlib.util.spec_from_file_location("gram_error", Path(__file__).resolve().parent / "gram-error.py")
ge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ge)

QK_K = 256
KSIGNS = np.frombuffer(gq.IQ2_XXS.ksigns, dtype=np.uint8)
POPC = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class Fmt:
    def __init__(self, qtype, k, bsize, cls, qk=QK_K, grid=None):
        self.qtype, self.k, self.bsize, self.qk = qtype, k, bsize, qk
        self.gpb = qk // k  # groups per block
        if grid is None:
            cls.init_grid()
            grid, levels = cls.grid, cls.grid_map
        else:
            levels = np.unique(grid)
        self.grid = np.ascontiguousarray(np.reshape(grid, (-1, k)), dtype=np.float32)  # [n_grid, k], unsigned
        self.levels = np.array(levels, dtype=np.float32)
        assert gq.GGML_QUANT_SIZES[qtype] == (qk, bsize)


FMTS = {Q.IQ2_S: Fmt(Q.IQ2_S, 8, 82, gq.IQ2_S), Q.IQ3_XXS: Fmt(Q.IQ3_XXS, 4, 98, gq.IQ3_XXS),
        Q.IQ2_XXS: Fmt(Q.IQ2_XXS, 8, 66, gq.IQ2_XXS), Q.IQ2_XS: Fmt(Q.IQ2_XS, 8, 74, gq.IQ2_XS),
        Q.IQ1_S: Fmt(Q.IQ1_S, 8, 50, gq.IQ1_S),
        Q.Q2_0: Fmt(Q.Q2_0, 1, 18, None, qk=64, grid=[[-1.0], [0.0], [1.0], [2.0]])}  # value d * (q - 1), q = idx
SMALL = (Q.IQ1_S, Q.Q2_0)  # no signs, every grid ranked (_pick_small)
IQ2X = (Q.IQ2_XXS, Q.IQ2_XS)  # 8 values per grid index, 7 stored sign bits, the 8th sets even parity per group
EVEN8 = np.array([[(p >> i) & 1 for i in range(8)] for p in range(256) if bin(p).count("1") % 2 == 0], dtype=bool)
TOPK = 16  # grids kept per sign proposal before the exhaustive sign search (amendment 33)


def _aux(b: np.ndarray) -> np.ndarray:
    """IQ3_XXS scales_and_signs as uint32 [rows, nb, 8] from blocks [rows, nb, 98] (little endian, unaligned)."""
    s = b[..., 66:98].reshape(*b.shape[:-1], 8, 4).astype(np.uint32)
    return s[..., 0] | (s[..., 1] << 8) | (s[..., 2] << 16) | (s[..., 3] << 24)


def fields(f: Fmt, raw: np.ndarray):
    """raw uint8 [rows, nb * bsize] -> (db float32 [rows, ngroups], idx int64 [rows, ngroups], neg bool [rows, ngroups, k]).
    db is computed exactly as gguf-py computes it; neg marks a minus sign."""
    rows = raw.shape[0]
    b = raw.reshape(rows, -1, f.bsize)
    nb = b.shape[1]
    d = b[..., :2].copy().view(np.float16).reshape(rows, nb, 1).astype(np.float32)
    g = np.arange(f.gpb)
    if f.qtype == Q.IQ2_S:
        qs, sg, qh, sc = b[..., 2:34], b[..., 34:66], b[..., 66:74], b[..., 74:82]
        idx = qs.astype(np.int64) | (((qh[..., g // 4] >> (2 * (g % 4)).astype(np.uint8)) & 3).astype(np.int64) << 8)
        s = (sc[..., g // 4] >> (4 * ((g % 4) // 2)).astype(np.uint8)) & 0x0F  # uint8
        db = d * (np.float32(0.5) + s) * np.float32(0.25)
        neg = ((sg[..., None] >> np.arange(8, dtype=np.uint8)) & 1).astype(bool)
    elif f.qtype in IQ2X:
        if f.qtype == Q.IQ2_XXS:  # per 32 values: 4 grid bytes, then a uint32 of 4 x 7 sign bits and the scale nibble
            w2 = b[..., 2:66].copy().view(np.uint32).reshape(rows, nb, 8, 2)
            idx = w2[..., 0].copy().view(np.uint8).reshape(rows, nb, 32).astype(np.int64)
            a = w2[..., 1][..., g // 4]
            db = d * (np.float32(0.5) + (a >> 28).astype(np.float32)) * np.float32(0.25)
            sidx = (a >> (7 * (g % 4)).astype(np.uint32)) & 127
        else:  # IQ2_XS: per group a uint16 of 9-bit grid index and 7 sign bits; scale nibbles per 16 values
            qs = b[..., 2:66].copy().view(np.uint16).reshape(rows, nb, 32)
            idx = (qs & 511).astype(np.int64)
            s = (b[..., 66:74][..., g // 4] >> (4 * ((g // 2) % 2)).astype(np.uint8)) & 0x0F
            db = d * (np.float32(0.5) + s) * np.float32(0.25)
            sidx = (qs >> 9).astype(np.uint32)
        byte = KSIGNS[sidx]
        neg = ((byte[..., None] >> np.arange(8, dtype=np.uint8)) & 1).astype(bool)
    elif f.qtype == Q.Q2_0:  # 64 values per block: fp16 d, then 16 bytes of 2-bit codes, value d * (q - 1)
        q = (b[..., 2:18, None] >> np.array([0, 2, 4, 6], dtype=np.uint8)) & 3
        idx = q.reshape(rows, nb, 64).astype(np.int64)
        db = np.broadcast_to(d, (rows, nb, 64))
        neg = np.zeros((rows, nb, 64, 1), dtype=bool)
    elif f.qtype == Q.IQ1_S:  # 32 low index bytes; per 32 values a uint16: 4 x 3 high index bits, 3-bit scale, delta sign
        qh = b[..., 34:50].copy().view(np.uint16).reshape(rows, nb, 8)
        a = qh[..., g // 4]
        idx = b[..., 2:34].astype(np.int64) | (((a >> (3 * (g % 4)).astype(np.uint16)) & 7).astype(np.int64) << 8)
        db = d * (2 * ((a >> 12) & 7) + 1)  # float32 * uint16, as gguf-py
        neg = np.zeros((rows, nb, f.gpb, f.k), dtype=bool)  # no sign bits; the delta is in offsets()
    else:
        idx = b[..., 2:66].astype(np.int64)
        aux = _aux(b)  # [rows, nb, 8]
        a = aux[..., g // 8]  # per group
        db = d * (np.float32(0.5) + (a >> 28).astype(np.float32)) * np.float32(0.5)
        byte = KSIGNS[(a >> (7 * ((g % 8) // 2)).astype(np.uint32)) & 127]  # 8 sign bits of the word
        nib = (byte >> (4 * (g % 2)).astype(np.uint8)) & 0x0F
        neg = ((nib[..., None] >> np.arange(4, dtype=np.uint8)) & 1).astype(bool)
    return db.reshape(rows, -1), idx.reshape(rows, -1), neg.reshape(rows, -1, f.k)


def offsets(f: Fmt, raw: np.ndarray):
    """IQ1_S only: the delta (+-0.125) added to every grid value, float32 [rows, ngroups], from the sign bit of each
    32-value word; None for the other types. Refinement keeps it fixed (it sits with the scale bits)."""
    if f.qtype != Q.IQ1_S:
        return None
    b = raw.reshape(raw.shape[0], -1, f.bsize)
    qh = b[..., 34:50].copy().view(np.uint16).reshape(raw.shape[0], -1, 8)
    dl = np.where((qh & np.uint16(0x8000)) == 0, np.float32(0.125), np.float32(-0.125))
    return np.repeat(dl, 4, axis=2).reshape(raw.shape[0], -1)


def gvals(f: Fmt, db, idx, neg, off=None) -> np.ndarray:
    """float32 values of groups: db [..], idx [..], neg [.., k], off [..] or None; gguf-py's operation order
    (db * grid * sign; IQ1_S: db * (grid + delta))."""
    sign = np.where(neg, np.float32(-1), np.float32(1))
    if off is None:
        return db[..., None] * f.grid[idx] * sign
    return db[..., None] * (f.grid[idx] + off[..., None]) * sign


def values(f: Fmt, db: np.ndarray, idx: np.ndarray, neg: np.ndarray, off=None) -> np.ndarray:
    """Dequantized float32 values [rows, ngroups * k], same operation order as gguf-py."""
    return gvals(f, db, idx, neg, off).reshape(db.shape[0], -1)


def decode(f: Fmt, raw: np.ndarray) -> np.ndarray:
    return values(f, *fields(f, raw), off=offsets(f, raw))


def set_group(f: Fmt, raw: np.ndarray, rows: np.ndarray, gi: int, idx: np.ndarray, neg: np.ndarray) -> None:
    """In place: give group gi (global group index along the row) of the given rows the grid index idx [n] and the
    signs neg [n, k] (True = minus). Leaves d, scales and every other group's bits unchanged."""
    blk, g = divmod(gi, f.gpb)
    o = blk * f.bsize
    idx = np.asarray(idx, dtype=np.int64)
    bits = (np.asarray(neg, dtype=np.uint8) << np.arange(f.k, dtype=np.uint8)).sum(axis=1).astype(np.uint8)
    if f.qtype == Q.IQ2_S:
        if np.any((idx < 0) | (idx >= 1024)):
            raise ValueError("IQ2_S grid index out of range")
        raw[rows, o + 2 + g] = (idx & 0xFF).astype(np.uint8)
        raw[rows, o + 34 + g] = bits
        q, sh = o + 66 + g // 4, 2 * (g % 4)
        raw[rows, q] = (raw[rows, q] & np.uint8(~(3 << sh) & 0xFF)) | (((idx >> 8) & 3) << sh).astype(np.uint8)
    elif f.qtype in IQ2X:
        if np.any(POPC[bits] % 2):
            raise ValueError(f"{f.qtype.name} sign group with an odd number of minus signs is not representable")
        s7 = (bits & 127).astype(np.uint32)
        if f.qtype == Q.IQ2_XXS:
            if np.any((idx < 0) | (idx >= 256)):
                raise ValueError("IQ2_XXS grid index out of range")
            sb, l = divmod(g, 4)
            raw[rows, o + 2 + 8 * sb + l] = idx.astype(np.uint8)
            w = o + 2 + 8 * sb + 4
            s = raw[rows, w:w + 4].astype(np.uint32)
            aux = s[:, 0] | (s[:, 1] << 8) | (s[:, 2] << 16) | (s[:, 3] << 24)
            aux = (aux & np.uint32(~(127 << (7 * l)) & 0xFFFFFFFF)) | (s7 << np.uint32(7 * l))
            for i in range(4):
                raw[rows, w + i] = ((aux >> np.uint32(8 * i)) & 0xFF).astype(np.uint8)
        else:
            if np.any((idx < 0) | (idx >= 512)):
                raise ValueError("IQ2_XS grid index out of range")
            v = idx.astype(np.uint32) | (s7 << np.uint32(9))
            raw[rows, o + 2 + 2 * g] = (v & 0xFF).astype(np.uint8)
            raw[rows, o + 3 + 2 * g] = ((v >> 8) & 0xFF).astype(np.uint8)
    elif f.qtype == Q.Q2_0:
        if np.any(bits):
            raise ValueError("Q2_0 has no sign bits")
        if np.any((idx < 0) | (idx >= 4)):
            raise ValueError("Q2_0 code out of range")
        q, sh = o + 2 + g // 4, 2 * (g % 4)
        raw[rows, q] = (raw[rows, q] & np.uint8(~(3 << sh) & 0xFF)) | (idx.astype(np.uint8) << np.uint8(sh))
    elif f.qtype == Q.IQ1_S:
        if np.any(bits):
            raise ValueError("IQ1_S has no sign bits")
        if np.any((idx < 0) | (idx >= 2048)):
            raise ValueError("IQ1_S grid index out of range")
        raw[rows, o + 2 + g] = (idx & 0xFF).astype(np.uint8)
        q, sh = o + 34 + 2 * (g // 4), 3 * (g % 4)
        word = raw[rows, q].astype(np.uint16) | (raw[rows, q + 1].astype(np.uint16) << 8)
        word = (word & np.uint16(~(7 << sh) & 0xFFFF)) | (((idx >> 8) & 7).astype(np.uint16) << np.uint16(sh))
        raw[rows, q] = (word & 0xFF).astype(np.uint8)
        raw[rows, q + 1] = (word >> 8).astype(np.uint8)
    else:
        if np.any((idx < 0) | (idx >= 256)):
            raise ValueError("IQ3_XXS grid index out of range")
        raw[rows, o + 2 + g] = idx.astype(np.uint8)
        w = o + 66 + 4 * (g // 8)
        s = raw[rows, w:w + 4].astype(np.uint32)
        aux = s[:, 0] | (s[:, 1] << 8) | (s[:, 2] << 16) | (s[:, 3] << 24)
        l, h = (g % 8) // 2, g % 2
        byte = KSIGNS[(aux >> np.uint32(7 * l)) & 127]
        byte = (byte & np.uint8(~(0x0F << (4 * h)) & 0xFF)) | (bits << np.uint8(4 * h))
        if np.any(POPC[byte] % 2):
            raise ValueError("IQ3_XXS sign word with an odd number of minus signs is not representable")
        aux = (aux & np.uint32(~(127 << (7 * l)) & 0xFFFFFFFF)) | ((byte.astype(np.uint32) & 127) << np.uint32(7 * l))
        for i in range(4):
            raw[rows, w + i] = ((aux >> np.uint32(8 * i)) & 0xFF).astype(np.uint8)


def fixed_bits_mask(f: Fmt, row_bytes: int) -> np.ndarray:
    """uint8 mask [row_bytes] of the bits refinement must not touch (d, scales)."""
    m = np.zeros((row_bytes // f.bsize, f.bsize), dtype=np.uint8)
    m[:, :2] = 0xFF
    if f.qtype == Q.IQ2_S:
        m[:, 74:82] = 0xFF
    elif f.qtype == Q.IQ2_XXS:
        m[:, 2 + 8 * np.arange(8) + 7] = 0xF0  # top nibble of each sub-block's sign word = the scale
    elif f.qtype == Q.IQ2_XS:
        m[:, 66:74] = 0xFF
    elif f.qtype == Q.Q2_0:
        pass  # only d
    elif f.qtype == Q.IQ1_S:
        m[:, 35:50:2] = 0xF0  # bits 12-15 of each little-endian qh word: the 3-bit scale and the delta sign
    else:
        m[:, 66 + 3:98:4] = 0xF0  # top 4 bits of each little-endian uint32 = the sub-block scale
    return m.reshape(-1)


def validate(f: Fmt, raw: np.ndarray, ref: np.ndarray | None = None) -> None:
    """Every group decodes to a representable code: gguf-py's dequantize equals our decode bit for bit, every value
    is finite and equals db * level * (+-1) for a level of the grid map, and IQ3_XXS sign words have even parity."""
    db, idx, neg = fields(f, raw)
    off = offsets(f, raw)
    mine = values(f, db, idx, neg, off)
    theirs = dequantize(raw, f.qtype).reshape(mine.shape)
    if not np.array_equal(mine.view(np.uint32), theirs.astype(np.float32).view(np.uint32)):
        raise AssertionError("decode differs from gguf-py dequantize")
    if ref is not None and not np.array_equal(mine.view(np.uint32), ref.view(np.uint32)):
        raise AssertionError("decode differs from the tracked values")
    if not np.all(np.isfinite(mine)):
        raise AssertionError("non-finite values")
    lv = np.abs(mine).reshape(*db.shape, f.k)
    if off is None:
        cand = np.abs(db)[..., None, None] * f.levels  # [rows, ngroups, 1, n_levels]; |d|, as a negative fp16 d is legal
    else:  # IQ1_S: db * (level + delta)
        cand = np.abs(db[..., None, None] * (f.levels + off[..., None, None]))
    if not np.all(np.any(lv[..., None] == cand, axis=-1)):
        raise AssertionError("a value is not db * level")
    if f.qtype == Q.IQ3_XXS:
        word = neg.reshape(neg.shape[0], -1, 2 * f.k).sum(axis=2)
        if np.any(word % 2):
            raise AssertionError("odd sign parity")
    if f.qtype in IQ2X and np.any(neg.sum(axis=-1) % 2):
        raise AssertionError("odd sign parity")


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


def _parity_fix(neg, cost):
    """In rows with an odd count of minus signs, flip the sign whose cost is smallest (even parity is required)."""
    neg = np.array(neg, dtype=bool)
    r = np.nonzero(neg.sum(axis=1) % 2 == 1)[0]
    if len(r):
        neg[r, np.argmin(cost[r], axis=1)] ^= True
    return neg


def _pick_iq2x(f, Gb, Rg, cur, db, neg_cur, ridge, uw=None, thr=None, topk=TOPK):
    with np.errstate(all="ignore"):
        return _pick_iq2x_(f, Gb, Rg, cur, db, neg_cur, ridge, uw, thr, topk)


def _pick_iq2x_(f, Gb, Rg, cur, db, neg_cur, ridge, uw, thr, topk):
    """IQ2_XXS / IQ2_XS (amendment 33). 32768 or 65536 codes per group are too many to rank for every row, so:
    (1) three sign proposals, each made even: the target sign(cur + delta*), the separable sign rule (as IQ2_S), and
    the current signs; under each, all grids are ranked and the best topk kept; (2) every kept grid with all 128
    even sign patterns is ranked exactly; (3) with the winner's signs, all grids are ranked once more, and a new best
    grid is tried with all 128 sign patterns. Ranking: dJ(v) = v Gb v + 2 v.b + const, b = Rg - cur Gb, v = db *
    grid * sign. With uw/thr only candidates with v . uw >= thr are ranked (the output-gain guard)."""
    n = len(cur)
    G = f.grid.astype(np.float64)
    sg = np.where(EVEN8, -1.0, 1.0)  # [128, 8]
    iu, ju = np.triu_indices(8)
    gv = Gb[iu, ju] * np.where(iu == ju, 1.0, 2.0)
    P = G[:, iu] * G[:, ju]  # [n_grid, 36]
    B = np.hstack([P, G])
    b = Rg - cur @ Gb
    d = db.astype(np.float64)
    try:
        delta = -np.linalg.solve(Gb + ridge * np.eye(8), Rg.T).T
    except np.linalg.LinAlgError:
        delta = -np.linalg.lstsq(Gb + ridge * np.eye(8), Rg.T, rcond=None)[0].T
    tgt = cur + delta
    lin = d[:, None] * (Rg - np.diag(Gb) * cur)
    negd = (d < 0)[:, None]  # a stored minus sign flips the value only where d > 0 (Sol 2026-12-03 point 4)
    props = [_parity_fix(np.where(tgt == 0, neg_cur, (tgt < 0) ^ negd), np.abs(tgt)),
             _parity_fix(np.where(lin == 0, neg_cur, lin > 0), np.abs(lin)),
             np.asarray(neg_cur, dtype=bool)]
    topk = max(1, min(int(topk), G.shape[0]))
    rows = np.arange(n)
    B32 = B.astype(np.float32)

    def all_grids(neg, guard=True):  # [n, n_grid] float32 ranking scores with fixed signs (a shortlist only)
        sig = np.where(neg, -1.0, 1.0)
        A = np.hstack([d[:, None] ** 2 * gv * sig[:, iu] * sig[:, ju], 2 * d[:, None] * sig * b]).astype(np.float32)
        sc = A @ B32.T
        if guard and thr is not None:  # feasibility in float64 (Sol point 2)
            sc = np.where((d[:, None] * sig * uw) @ G.T >= thr[:, None], sc, np.float32(np.inf))
        return sc

    # step (2) ranks in float32 for speed; the best few float32 candidates are then scored exactly in float64
    # (Sol point 3), and refine() / ldlq_rows() check the winner exactly once more
    f32 = np.float32
    Qtab = ((P * gv) @ (sg[:, iu] * sg[:, ju]).T).astype(f32)  # [n_grid, 128]: (grid*sign) Gb (grid*sign)
    G32, sg32, b32, d32 = G.astype(f32), sg.astype(f32), b.astype(f32), d.astype(f32)

    def signs_of(T):  # T [n, K] grid indices -> float32 scores [n, K, 128], guard in float64
        sc = d32[:, None, None] ** 2 * Qtab[T] + 2 * d32[:, None, None] * ((b32[:, None, :] * G32[T]) @ sg32.T)
        if thr is not None:
            lu = d[:, None, None] * ((uw[:, None, :] * G[T]) @ sg.T)
            sc = np.where(lu >= thr[:, None, None], sc, np.float32(np.inf))
        return sc

    def exact(gi, si):  # gi, si [n, m] grid and sign-pattern indices -> float64 scores [n, m], guard applied
        v = d[:, None, None] * G[gi] * sg[si]
        sc = np.einsum("rmi,ij,rmj->rm", v, Gb, v) + 2 * np.einsum("rmi,ri->rm", v, b)
        if thr is not None:
            sc = np.where(np.einsum("rmi,ri->rm", v, uw) >= thr[:, None], sc, np.inf)
        return sc

    def best_of(T, m):  # the m best float32 candidates over grids T, rescored exactly -> (grid, pattern, score)
        sc = signs_of(T).reshape(n, -1)
        m = min(m, sc.shape[1])
        top = np.argpartition(sc, m - 1, axis=1)[:, :m] if m < sc.shape[1] else np.tile(np.arange(sc.shape[1]), (n, 1))
        gi, si = T[rows[:, None], top // 128], top % 128
        ex = exact(gi, si)
        k = np.argmin(ex, axis=1)
        return gi[rows, k], si[rows, k], ex[rows, k]

    # grids are shortlisted without the guard (a grid infeasible under one sign proposal can be feasible under
    # another of its 128 patterns, which step (2) ranks with the guard) and, when guarded, also with it
    guards = (False, True) if thr is not None else (False,)
    T = np.hstack([np.argpartition(all_grids(p, gd), topk - 1, axis=1)[:, :topk] if topk < G.shape[0]
                   else np.tile(np.arange(G.shape[0]), (n, 1)) for p in props for gd in guards])
    ci, si, best = best_of(T, 4)
    for _ in range(2):  # step (3), twice
        T2 = np.stack([np.argmin(all_grids(EVEN8[si], gd), axis=1) for gd in guards], axis=1)
        g2, s2, e2 = best_of(T2, 4)
        better = e2 < best
        ci, si, best = np.where(better, g2, ci), np.where(better, s2, si), np.where(better, e2, best)
    return ci, EVEN8[si].copy()


def _pick_small(f, Gb, Rg, cur, db, off=None, uw=None, thr=None, m=4):
    """IQ1_S (amendment 33 path check, item 5) and Q2_0 (off None, k = 1): all grids ranked in float64, with d, the
    scale and the IQ1_S delta of the group fixed. v = db * (grid + o); dJ(v) = v Gb v + 2 v.b + const, b = Rg - cur Gb, expanded so that the
    per-grid terms are shared by all rows. The m best are then rescored exactly from their float32 values, and with
    uw/thr only candidates with v . uw >= thr (direct dot product) can win; the ranking applies the guard with a
    relative slack of 1e-9 so that boundary cases reach the exact check (Sol 2026-12-04 points 2 and 3)."""
    with np.errstate(all="ignore"):
        n = len(cur)
        G = f.grid.astype(np.float64)
        if off is None:
            off = np.zeros(len(cur), dtype=np.float32)
        d, o = db.astype(np.float64), off.astype(np.float64)
        b = Rg - cur @ Gb
        Qg = np.einsum("gi,ij,gj->g", G, Gb, G)
        Lg = G @ Gb.sum(axis=1)
        score = (d * d)[:, None] * (Qg[None] + 2 * o[:, None] * Lg[None]) + 2 * d[:, None] * (b @ G.T)
        if thr is not None:
            lu = d[:, None] * (uw @ G.T + (o * uw.sum(axis=1))[:, None])
            score = np.where(lu >= (thr - 1e-9 * np.abs(thr))[:, None], score, np.inf)
        m = min(m, G.shape[0])
        top = np.argpartition(score, m - 1, axis=1)[:, :m]  # [n, m]
        v = gvals(f, np.repeat(db[:, None], m, 1), top, np.zeros((n, m, f.k), dtype=bool),
                  np.repeat(off[:, None], m, 1) if f.qtype == Q.IQ1_S else None).astype(np.float64)
        dd = v - cur[:, None, :]
        ex = 2 * np.einsum("rmi,ri->rm", dd, Rg) + np.einsum("rmi,ij,rmj->rm", dd, Gb, dd)
        ex = np.where(np.isfinite(np.take_along_axis(score, top, 1)), ex, np.inf)
        if thr is not None:  # the form of refine's final check, which decides: gch + dd.uw >= -slack
            gch = np.einsum("ri,ri->r", cur, uw) - thr
            dn = np.einsum("rmi,ri->rm", dd, uw)
            ex = np.where(gch[:, None] + dn >= -1e-12 * (np.abs(gch)[:, None] + np.abs(dn)), ex, np.inf)
        k = np.argmin(ex, axis=1)
        return top[np.arange(n), k], np.zeros((n, f.k), dtype=bool)


# ---- scale step (amendment 20, --scales) --------------------------------------------------------------------------
# value = ((d * (0.5 + s) * c) * grid) * sign in float32, c = 0.25 (IQ2_S, s per 16 values) or 0.5 (IQ3_XXS, s per
# 32 values, the top nibble of each aux word). The step changes only s nibbles and fp16 d, never codes or signs.

def _sub_len(f: Fmt) -> int:
    if f.qtype in IQ2X or f.qtype in SMALL:
        raise NotImplementedError(f"--scales is not implemented for {f.qtype.name}")
    return 16 if f.qtype == Q.IQ2_S else 32


def _set_scale(f: Fmt, raw: np.ndarray, rows: np.ndarray, m: int, s: np.ndarray) -> None:
    """In place: sub-block scale m (global along the row) of the given rows := s (0..15)."""
    per = QK_K // _sub_len(f)
    blk, j = divmod(m, per)
    s = np.asarray(s, dtype=np.uint8) & 0x0F
    if f.qtype == Q.IQ2_S:
        b, sh = blk * f.bsize + 74 + j // 2, 4 * (j % 2)
        raw[rows, b] = (raw[rows, b] & np.uint8(~(0x0F << sh) & 0xFF)) | (s << np.uint8(sh))
    else:
        b = blk * f.bsize + 66 + 4 * j + 3  # top byte of the little-endian aux word
        raw[rows, b] = (raw[rows, b] & np.uint8(0x0F)) | (s << np.uint8(4))


def _set_d(f: Fmt, raw: np.ndarray, rows: np.ndarray, blk: int, d16: np.ndarray) -> None:
    o = blk * f.bsize
    raw[rows, o:o + 2] = np.asarray(d16, dtype=np.float16).reshape(-1, 1).view(np.uint8)


def _block_values(f: Fmt, raw_rows: np.ndarray, blk: int) -> np.ndarray:
    """Exact float32 values [rows, 256] of block blk, through the same decode as everywhere else."""
    return decode(f, np.ascontiguousarray(raw_rows[:, blk * f.bsize:(blk + 1) * f.bsize]))


def _accept(ok, dj, dnum, gch, gain_guard):
    if gain_guard:
        keep = gch + dnum >= 0
        return ok & keep, int(np.sum(ok & ~keep))
    return ok, 0


def scale_step(f: Fmt, raw, dq, E, R, U, w64, g, gch, gain_guard=True):
    """One pass over every sub-block scale (all 16 nibble values scored exactly), then every block's fp16 d (the
    closed-form optimum d* = d - (y.R)/(y g y) with y = dv/dd, then the fp16 values next to d* scored exactly).
    A move is taken if its exact dJ < 0 and (guarded) the row's tracked output-gain change stays >= 0.
    raw, dq, E, R, gch are updated in place. Returns (sub-block moves, d moves, d moves blocked by the gain floor,
    summed exact dJ of the accepted moves)."""
    rows, cols = dq.shape
    nb, L = cols // QK_K, _sub_len(f)
    acc_s = acc_d = blocked = 0
    dj_sum = 0.0
    for m in range(cols // L):
        blk, c = m * L // QK_K, slice(m * L, (m + 1) * L)
        cur = dq[:, c].astype(np.float64)
        best_dj, best_s, best_v, best_dn = np.zeros(rows), np.full(rows, -1), None, np.zeros(rows)
        for s in range(16):
            trial = raw[:, blk * f.bsize:(blk + 1) * f.bsize].copy()
            _set_scale(f, trial, np.arange(rows), m - blk * (QK_K // L), np.full(rows, s))
            v = decode(f, trial)[:, (m * L) % QK_K:(m * L) % QK_K + L]
            dd = v.astype(np.float64) - cur
            with np.errstate(all="ignore"):
                dj = 2 * np.sum(dd * R[:, c], axis=1) + np.einsum("ri,ri->r", dd @ g[c, c], dd)
            dn = np.einsum("ri,ri->r", dd, U[:, c])
            ok, _ = _accept(dj < best_dj, dj, dn, gch, gain_guard)
            if best_v is None:
                best_v = np.array(v)
            best_dj, best_s, best_dn = np.where(ok, dj, best_dj), np.where(ok, s, best_s), np.where(ok, dn, best_dn)
            best_v[ok] = v[ok]
        a = np.nonzero(best_s >= 0)[0]
        if len(a):
            dd = best_v[a].astype(np.float64) - cur[a]
            _set_scale(f, raw, a, m, best_s[a])
            dq[a, c] = best_v[a]
            E[a, c] = best_v[a].astype(np.float64) - w64[a, c]
            with np.errstate(all="ignore"):
                R[a] += dd @ g[c, :]
            gch[a] += best_dn[a]
            dj_sum += float(best_dj[a].sum())
            acc_s += len(a)
    for blk in range(nb):
        c = slice(blk * QK_K, (blk + 1) * QK_K)
        cur = dq[:, c].astype(np.float64)
        d0 = raw[:, blk * f.bsize:blk * f.bsize + 2].copy().view(np.float16).reshape(-1)
        d32 = d0.astype(np.float64)
        y = np.where(d32[:, None] != 0, cur / np.where(d32 == 0, 1, d32)[:, None], 0.0)  # dv/dd (values are linear in d)
        with np.errstate(all="ignore"):
            yg = y @ g[c, c]
            curv = np.einsum("ri,ri->r", yg, y)
            dstar = d32 - np.einsum("ri,ri->r", y, R[:, c]) / np.where(curv > 0, curv, np.inf)
        near = dstar.astype(np.float16)
        cands = [near, np.nextafter(near, np.float16(np.inf)), np.nextafter(near, np.float16(-np.inf))]
        best_dj, best_d, best_v, best_dn = np.zeros(len(d0)), d0.copy(), cur.astype(np.float32), np.zeros(len(d0))
        for dc in cands:
            valid = np.isfinite(dc) & (dc > 0) & (dc != d0) & (curv > 0)
            trial = raw[:, blk * f.bsize:(blk + 1) * f.bsize].copy()
            _set_d(f, trial, np.arange(rows), 0, np.where(valid, dc, d0))
            v = decode(f, trial)
            dd = v.astype(np.float64) - cur
            with np.errstate(all="ignore"):
                dj = 2 * np.sum(dd * R[:, c], axis=1) + np.einsum("ri,ri->r", dd @ g[c, c], dd)
            dn = np.einsum("ri,ri->r", dd, U[:, c])
            ok, b = _accept(valid & (dj < best_dj), dj, dn, gch, gain_guard)
            blocked += b
            best_dj, best_dn = np.where(ok, dj, best_dj), np.where(ok, dn, best_dn)
            best_d[ok], best_v[ok] = dc[ok], v[ok]
        a = np.nonzero(best_d != d0)[0]
        if len(a):
            dd = best_v[a].astype(np.float64) - cur[a]
            _set_d(f, raw, a, blk, best_d[a])
            dq[a, c] = best_v[a]
            E[a, c] = best_v[a].astype(np.float64) - w64[a, c]
            with np.errstate(all="ignore"):
                R[a] += dd @ g[c, :]
            gch[a] += best_dn[a]
            dj_sum += float(best_dj[a].sum())
            acc_d += len(a)
    return acc_s, acc_d, blocked, dj_sum


def refine(f: Fmt, raw: np.ndarray, w: np.ndarray, g: np.ndarray, max_sweeps: int = 4, tol: float = 1e-4,
           ridge_rel: float = 1e-6, g_report: np.ndarray | None = None, gain_guard: bool = True, scales: bool = False):
    """raw uint8 [rows, row_bytes] (not modified), w float32 [rows, cols] (the target), g float64 [cols, cols]
    symmetric, the matrix of the objective. With g_report, also logs J under that matrix (JG_before/after).
    gain_guard (amendment 9c): a move is accepted only if dJ < 0 and the row's output gain
    (q_r g w_r^T) / (w_r g w_r^T) stays >= its starting value; candidates breaking that are not ranked.
    Returns (new raw, new values float32, list of per-sweep dicts)."""
    raw = raw.copy()
    db, idx, neg = fields(f, raw)
    off = offsets(f, raw)  # IQ1_S delta, fixed
    dq = values(f, db, idx, neg, off)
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
                elif f.qtype in IQ2X:
                    ci, cn = _pick_iq2x(f, Gb, Rg, cur, db[:, gi], neg[:, gi], ridge, uw, thr)
                elif f.qtype in SMALL:
                    ci, cn = _pick_small(f, Gb, Rg, cur, db[:, gi], None if off is None else off[:, gi], uw, thr)
                else:
                    ci, cn = _pick_iq3xxs(f, Gb, Rg, cur, db[:, gi], neg[:, gi ^ 1], uw, thr)
                v = gvals(f, db[:, gi], ci, cn, None if off is None else off[:, gi])  # float32, as decode
                dd = v.astype(np.float64) - cur
                dj = 2 * np.sum(dd * Rg, axis=1) + np.einsum("ri,ri->r", dd @ Gb, dd)
                dnum = np.einsum("ri,ri->r", dd, uw)
            ok = dj < 0
            if gain_guard:  # slack 1e-12 of the two terms' size, for rounding at the floor (Sol 4 Dec point 5); a real
                keep = gch + dnum >= -1e-12 * (np.abs(gch) + np.abs(dnum))  # drop from a zero change still fails (Astra 3)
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
# from the groups already set. Group k takes the candidate nearest to the target t = w_k - f U_b^-1 under the metric
# U_b U_b^T; later groups then compensate in turn. The pickers rank by v^T Gb v + 2 v.(Rg - Gb cur), so Gb = U_b U_b^T
# and Rg = (cur - t) Gb = (cur - w_k) Gb + f U_b^T (computed this way, without solving against U_b) give that
# ranking. IQ3_XXS: exhaustive with the partner group's signs held (the pair keeps its parity class). IQ2_S: the
# pickers' heuristic search (three sign proposals, then single flips), not exhaustive. The driver then keeps, row by
# row, the feedback codes only where they lower the row's J under h and keep its output gain at least at the
# llama-quantize value (Sol review 2026-11-29 points 1 and 6); other rows keep --quant's codes.

def upper_factor(h: np.ndarray, ridge_rel: float = 1e-6) -> np.ndarray:
    """U upper triangular with h + ridge I = U U^T (ridge = ridge_rel * mean diag h, for zero input columns)."""
    n = h.shape[0]
    a = h + ridge_rel * float(np.mean(np.diag(h))) * np.eye(n)
    lo = np.linalg.cholesky(a[::-1, ::-1])  # a reversed = L L^T, so a = (P L P)(P L P)^T with P L P upper
    return np.ascontiguousarray(lo[::-1, ::-1])


def ldlq_start(f: Fmt, raw: np.ndarray, w: np.ndarray, h: np.ndarray, ridge_rel: float = 1e-6) -> np.ndarray:
    """raw uint8 [rows, row_bytes] (not modified), w float32 [rows, cols], h float64 [cols, cols] symmetric.
    Returns new raw: every group's code chosen in one error-feedback pass; d and scale bits unchanged."""
    raw = raw.copy()
    db, idx, neg = fields(f, raw)
    off = offsets(f, raw)
    dq = values(f, db, idx, neg, off)
    w64 = w.astype(np.float64)
    u = upper_factor(h, ridge_rel)
    k, ngroups = f.k, db.shape[1]
    S = np.zeros_like(w64)  # E_done @ U, over the groups already set
    ridge = ridge_rel * float(np.mean(np.diag(h)))
    with np.errstate(all="ignore"):
        for gi in range(ngroups):
            c = slice(gi * k, gi * k + k)
            ub = u[c, c]
            gb = ub @ ub.T
            cur = dq[:, c].astype(np.float64)
            rg = (cur - w64[:, c]) @ gb + S[:, c] @ ub.T  # = (cur - t) Gb
            if f.qtype == Q.IQ2_S:
                ci, cn = _pick_iq2s(f, gb, rg, cur, db[:, gi], neg[:, gi], ridge)
                cn = _polish_iq2s(f, gb, rg, cur, db[:, gi], ci, cn)
            elif f.qtype in IQ2X:
                ci, cn = _pick_iq2x(f, gb, rg, cur, db[:, gi], neg[:, gi], ridge)
            elif f.qtype in SMALL:
                ci, cn = _pick_small(f, gb, rg, cur, db[:, gi], None if off is None else off[:, gi])
            else:
                ci, cn = _pick_iq3xxs(f, gb, rg, cur, db[:, gi], neg[:, gi ^ 1])
            v = gvals(f, db[:, gi], ci, cn, None if off is None else off[:, gi])
            rows = np.arange(raw.shape[0])
            set_group(f, raw, rows, gi, ci, cn)
            idx[:, gi], neg[:, gi], dq[:, c] = ci, cn, v
            S += (v.astype(np.float64) - w64[:, c]) @ u[c, :]
    return raw


def ldlq_rows(f: Fmt, raw0: np.ndarray, w: np.ndarray, h: np.ndarray, ridge_rel: float = 1e-6, floor: bool = True):
    """The feedback start, kept per row only where it lowers the row's J under h (J is separable over rows) and, with
    floor (the gain guard), keeps the row's output gain numerator q_r h w_r^T at least at raw0's. Returns (raw, record); raw0 unchanged on a
    factorization failure."""
    try:
        r1 = ldlq_start(f, raw0, w, h, ridge_rel)
    except np.linalg.LinAlgError as x:
        return raw0.copy(), {"kept_rows": 0, "rows": int(raw0.shape[0]), "error": str(x)}
    w64 = w.astype(np.float64)
    q0, q1 = decode(f, raw0).astype(np.float64), decode(f, r1).astype(np.float64)
    with np.errstate(all="ignore"):
        e0, e1, uw = q0 - w64, q1 - w64, w64 @ h
        j0, j1 = np.einsum("ri,ri->r", e0 @ h, e0), np.einsum("ri,ri->r", e1 @ h, e1)
    keep = j1 < j0
    if floor:
        keep &= np.einsum("ri,ri->r", q1 - q0, uw) >= 0
    out = np.where(keep[:, None], r1, raw0)
    return out, {"kept_rows": int(keep.sum()), "rows": int(len(keep)), "J_quant": float(j0.sum()),
                 "J_ldlq_all": float(j1.sum()), "J_start": float(np.where(keep, j1, j0).sum())}


# ---- driver -------------------------------------------------------------------------------------------------------

_W: dict = {}


def _ratio(a, b):
    """a / b as a float, or None (JSON null) where b is not > 0 (Astra review point 2)."""
    return float(a) / float(b) if b > 0 else None


def _f5(x):
    return "n/a" if x is None else f"{x:.5f}"


def _msg(rec) -> str:
    sw = rec["sweeps"]
    if not sw:
        return rec.get("skipped", "")
    return (f"rel {_f5(sw[0]['rel_before'])} -> {_f5(sw[-1]['rel_after'])} (reg {_f5(sw[0]['relreg_before'])} -> "
            f"{_f5(sw[-1]['relreg_after'])}; output gain {_f5(sw[0]['ogain_before'])} -> {_f5(sw[-1]['ogain_after'])}) "
            f"in {len(sw)} sweeps")


class _GramSum:
    """Expert-indexed sum of several Gram memmaps, summed on access (a full sum would need 2.7 GB per layer)."""

    def __init__(self, ms):
        self.ms = ms

    def __getitem__(self, e):
        return sum(np.asarray(m[e], dtype=np.float64) for m in self.ms).astype(np.float32)


def load_gram(layer: int, kind: str):
    """Per-expert input Grams of blk.L.ffn_<kind>_exps (n from the file size) and token counts. ge.GRAMS may list
    several capture directories joined by ","; their Grams and counts are summed, which weights them by tokens
    (each Gram is a sum of x x^T over its tokens)."""
    us, cs = [], []
    for d in ge.GRAMS.split(","):
        base = f"{d}/blk.{layer}.ffn_{kind}_exps.weight.gram"
        n = int(round((os.path.getsize(base + ".f32") / 4 / ge.N_EXP) ** 0.5))
        if os.path.getsize(base + ".f32") != ge.N_EXP * n * n * 4:
            sys.exit(f"STOP: {base}.f32 has {os.path.getsize(base + '.f32')} bytes")
        us.append(np.memmap(base + ".f32", dtype=np.float32, mode="r", shape=(ge.N_EXP, n, n)))
        cs.append(np.fromfile(base + ".counts.i64", dtype=np.int64))
        if cs[-1].shape != (ge.N_EXP,):
            sys.exit(f"STOP: counts shape {cs[-1].shape}")
    if len({u.shape for u in us}) != 1:
        sys.exit(f"STOP: Gram shapes differ across {ge.GRAMS}")
    return (us[0] if len(us) == 1 else _GramSum(us)), sum(cs)


def deq_bf16(t, e: int) -> np.ndarray:
    """Target rows [rows, cols] of expert e: BF16 directly, any other type through gguf-py (Sol 4 Dec point 6)."""
    raw = np.asarray(t.data[e])
    if t.tensor_type == Q.BF16:
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    rows = int(t.shape[1])
    return dequantize(raw, t.tensor_type).astype(np.float32).reshape(rows, -1)


def _worker_init(quant, bf16, grams):
    ge.GRAMS = grams
    _W["q"] = {t.name: t for t in gguf.GGUFReader(quant).tensors}
    _W["b"] = {t.name: t for t in gguf.GGUFReader(bf16).tensors}


def _one(job):
    layer, e, sweeps, tol, ridge_rel, shrink, min_tokens, gain_guard, *rest = job
    scales = bool(rest and rest[0])  # amendment 20; 8-field jobs (older callers) run codes only
    init = rest[1] if len(rest) > 1 else "quant"  # amendment 27 note 3
    kind = rest[2] if len(rest) > 2 else "gate_up"  # amendment 33: down too
    n = f"blk.{layer}.ffn_{kind}_exps.weight"
    tq, tb = _W["q"][n], _W["b"][n]
    f = FMTS[tq.tensor_type]
    t0 = time.time()
    raw0 = np.array(tq.data[e], dtype=np.uint8)
    validate(f, raw0)  # decode == gguf-py on the original blocks
    u, counts = load_gram(layer, kind)
    with np.errstate(all="ignore"):
        g = ge.symmetrise(np.asarray(u[e], dtype=np.float32)).astype(np.float64)
    w = deq_bf16(tb, e)
    sn = f"blk.{layer}.ffn_{kind}_exps.scale"
    if sn in _W["q"]:  # amendment 35: per-expert output scale (Unsloth-style); ||(sQ - W)X|| = s ||(Q - W/s)X||
        sc = float(np.asarray(_W["q"][sn].data)[e])
        if not (np.isfinite(sc) and sc > 0):
            sys.exit(f"STOP: {sn}[{e}] = {sc}")
        w = w / sc
    if w.shape != (raw0.shape[0], g.shape[0]) or raw0.shape[1] != g.shape[0] // f.qk * f.bsize:
        sys.exit(f"STOP: {n} expert {e}: target {w.shape}, Gram {g.shape}, quant rows {raw0.shape} do not match")
    w64 = w.astype(np.float64)
    with np.errstate(all="ignore"):
        den = float(np.sum(w64 * (w64 @ g)))
    h = g + shrink * np.diag(np.diag(g))
    with np.errstate(all="ignore"):
        den_h = float(np.sum(w64 * (w64 @ h)))
    rec = {"expert": e, "count": int(counts[e]), "tr_WGWt": den, "tr_WHWt": den_h}
    if sn in _W["q"]:
        rec["scale"] = sc
    neg_d = 0 if f.qtype in SMALL else int(np.sum(fields(f, raw0)[0] < 0))  # IQ1_S has no sign rule (Sol 4 Dec point 6)
    if not np.trace(g) > 0 or counts[e] < min_tokens or neg_d:
        why = ("empty Gram" if not np.trace(g) > 0 else f"{int(counts[e])} tokens < {min_tokens}" if counts[e] < min_tokens
               else f"{neg_d} groups with negative d (sign rule assumes d > 0)")
        rec.update(skipped=why, sweeps=[], seconds=round(time.time() - t0, 2))
        return layer, e, raw0, rec
    start = raw0
    if init == "ldlq":
        start, rec["ldlq"] = ldlq_rows(f, raw0, w, h, ridge_rel, floor=gain_guard)
        validate(f, start)
    raw1, dq1, sw = refine(f, start, w, h, sweeps, tol, ridge_rel, g_report=g, gain_guard=gain_guard, scales=scales)
    if gain_guard and sw and sw[-1]["min_row_ogain_change"] < -1e-9:
        raise AssertionError(f"layer {layer} expert {e}: a row's output gain fell by {sw[-1]['min_row_ogain_change']:.3g}")
    validate(f, raw1, dq1)
    mask = fixed_bits_mask(f, raw0.shape[1])
    if not scales and not np.array_equal(raw0 & mask, raw1 & mask):
        raise AssertionError(f"layer {layer} expert {e}: d or scale bits changed")
    for x in sw:
        x["relreg_before"], x["relreg_after"] = _ratio(x["J_before"], den_h), _ratio(x["J_after"], den_h)
        x["rel_before"], x["rel_after"] = _ratio(x["JG_before"], den), _ratio(x["JG_after"], den)
    rec.update(sweeps=sw, blocks_changed=int(np.sum(np.any((raw0 != raw1).reshape(raw0.shape[0], -1, f.bsize), axis=2))),
               seconds=round(time.time() - t0, 2))
    return layer, e, raw1, rec


SHAPE = {"gate_up": [2304, 2304, 128], "down": [1152, 2304, 128]}  # GGUF order: cols, rows, experts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", default="models/v2a.gguf")
    ap.add_argument("--bf16", default="models/Inkling-2-Mini-BF16.gguf")
    ap.add_argument("--grams", default="models/grams/gu-6-20",
                    help="capture directory; several joined by \",\" are summed (token-weighted)")
    ap.add_argument("--layers", type=int, nargs="+", default=[6, 20])
    ap.add_argument("--kind", choices=("gate_up", "down"), default="gate_up", help="ffn_<kind>_exps (amendment 33)")
    ap.add_argument("--experts", default="0:128:1", help="start:stop:step; experts outside stay unchanged")
    ap.add_argument("--sweeps", type=int, default=4)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--ridge", type=float, default=1e-6, help="ridge for delta*, times mean(diag H)")
    ap.add_argument("--shrink", type=float, default=0.1, help="objective matrix H = G + shrink * Diag(G) (amendment 9b)")
    ap.add_argument("--min-tokens", type=int, default=2304, help="refine only experts with at least this many Gram tokens")
    ap.add_argument("--no-gain-guard", dest="gain_guard", action="store_false",
                    help="drop amendment 9c's per-row output-gain floor (offline record only)")
    ap.add_argument("--scales", action="store_true",
                    help="amendment 20: after each sweep's code moves, also move sub-block scales and fp16 d (scale_step)")
    ap.add_argument("--init", choices=("quant", "ldlq"), default="quant",
                    help="start from --quant's codes, or from one error-feedback pass over them, kept per row where it "
                         "lowers J and keeps the output-gain floor (amendment 27 note 3)")
    ap.add_argument("--workers", type=int, default=1, help="experts refined in parallel processes")
    ap.add_argument("--out", default="models/refined/gu-refined-6-20.gguf")
    ap.add_argument("--min-free", type=int, default=30)
    args = ap.parse_args()
    if args.kind != "gate_up" and args.out == ap.get_default("out"):
        sys.exit("STOP: --kind down needs an explicit --out (the default names a gate_up file)")
    for d in args.grams.split(","):
        if not os.path.exists(f"{d}/done"):
            sys.exit(f"STOP: {d}/done missing")
    fp = ge.free_pct()
    if fp < args.min_free:
        sys.exit(f"STOP: memory_pressure free {fp}% < {args.min_free}%")
    experts = list(range(*(int(x) for x in args.experts.split(":"))))
    qt = {t.name: t for t in gguf.GGUFReader(args.quant).tensors}
    for l in args.layers:
        n = f"blk.{l}.ffn_{args.kind}_exps.weight"
        t = qt[n]
        if t.tensor_type not in FMTS:
            sys.exit(f"STOP: {n} is {t.tensor_type.name}; supported: IQ2_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ1_S, Q2_0")
        if [int(x) for x in t.shape] != SHAPE[args.kind]:
            sys.exit(f"STOP: {n} shape {list(t.shape)}")
        if args.scales and (t.tensor_type in IQ2X or t.tensor_type in SMALL):
            sys.exit(f"STOP: --scales is not implemented for {t.tensor_type.name}")
    out = {l: np.array(qt[f"blk.{l}.ffn_{args.kind}_exps.weight"].data, dtype=np.uint8) for l in args.layers}
    run_id = f"{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}"
    st = os.stat(args.quant)
    log = {"script": "scripts/refine-codes.py", "run_id": run_id, "args": vars(args), "numpy": np.__version__,
           "source": {"path": args.quant, "bytes": st.st_size, "mtime": int(st.st_mtime)},
           "order": "experts ascending; groups by ascending input column; all rows in parallel",
           "layers": {str(l): {"type": qt[f"blk.{l}.ffn_{args.kind}_exps.weight"].tensor_type.name, "experts": []}
                      for l in args.layers}}
    del qt
    jobs = [(l, e, args.sweeps, args.tol, args.ridge, args.shrink, args.min_tokens, args.gain_guard, args.scales, args.init,
             args.kind) for l in args.layers for e in experts]
    t0 = time.time()

    def take(res):
        l, e, raw, rec = res
        out[l][e] = raw
        log["layers"][str(l)]["experts"].append(rec)
        print(f"[{time.time() - t0:7.0f} s] layer {l} expert {e}: {_msg(rec)} ({rec['seconds']} s)", flush=True)

    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(args.workers, initializer=_worker_init,
                                 initargs=(args.quant, args.bf16, args.grams)) as ex:
            for res in ex.map(_one, jobs):
                take(res)
    else:
        _worker_init(args.quant, args.bf16, args.grams)
        for j in jobs:
            take(_one(j))
    for l in args.layers:
        log["layers"][str(l)]["experts"].sort(key=lambda r: r["expert"])
        log["layers"][str(l)]["n_refined"] = sum(1 for r in log["layers"][str(l)]["experts"] if "skipped" not in r)
    log["seconds_total"] = round(time.time() - t0, 1)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    part = f"{args.out}.part{os.getpid()}"
    wr = gguf.GGUFWriter(part, arch="inkling2_loop")
    wr.add_string("refine.run_id", run_id)  # the log carries the same id; gram-error.py uses a log only on a match
    wr.add_string("refine.source", args.quant)
    wr.add_string("refine.grams", args.grams)
    for l in args.layers:
        n = f"blk.{l}.ffn_{args.kind}_exps.weight"
        wr.add_tensor(n, out[l], raw_dtype=Q[log["layers"][str(l)]["type"]])
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file()
    wr.close()
    chk = {t.name: t for t in gguf.GGUFReader(part).tensors}  # re-read: names, types, shapes, bytes
    for l in args.layers:
        n = f"blk.{l}.ffn_{args.kind}_exps.weight"
        t = chk[n]
        if (t.tensor_type.name != log["layers"][str(l)]["type"] or [int(x) for x in t.shape] != SHAPE[args.kind]
                or not np.array_equal(np.asarray(t.data), out[l])):
            sys.exit(f"STOP: re-read of {part} differs for {n}")
    del chk
    jpart = f"{args.out}.json.part{os.getpid()}"
    Path(jpart).write_text(json.dumps(log, indent=1) + "\n", encoding="utf-8")
    os.replace(part, args.out)
    os.replace(jpart, args.out + ".json")  # a crash between the two renames leaves mismatched run ids, never a silent pair
    print(f"wrote {args.out} and {args.out}.json in {log['seconds_total']} s")


if __name__ == "__main__":
    main()
