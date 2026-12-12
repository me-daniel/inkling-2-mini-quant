"""refine-codes.py: IQ2_S / IQ3_XXS decode and group encode against gguf-py, and the Gram-objective search."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import gguf
from gguf import GGMLQuantizationType as Q
from gguf.quants import dequantize

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("refine_codes", ROOT / "scripts" / "refine-codes.py")
rc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rc)

V2A = ROOT / "models" / "v2a.gguf"
REFINED = ROOT / "models" / "refined" / "gu-refined-6-20.gguf"  # its directory holds the other refined files
LAYERS = {6: Q.IQ2_S, 20: Q.IQ3_XXS}
TYPES = (Q.IQ2_S, Q.IQ3_XXS)
# Accelerate's BLAS raises spurious FP flags under numpy on macOS (results are checked for finiteness)
pytestmark = pytest.mark.filterwarnings("ignore:.*encountered in matmul:RuntimeWarning")


def real_tensor(path, layer):
    if not path.exists():
        pytest.skip(f"{path} missing")
    return {t.name: t for t in gguf.GGUFReader(path).tensors}[f"blk.{layer}.ffn_gate_up_exps.weight"]


def random_raw(f, rows, nb, rng):
    """Random valid blocks: random code bytes, d = a fixed small fp16 per block (no NaN/inf), random scales."""
    raw = rng.integers(0, 256, size=(rows, nb, f.bsize), dtype=np.uint8)
    d = (rng.uniform(0.5, 2.0, size=(rows, nb)) * 1e-3).astype(np.float16)
    raw[..., :2] = d.reshape(rows, nb, 1).view(np.uint8)
    return raw.reshape(rows, nb * f.bsize)


# (1) decode equals gguf-py's dequantize bit for bit on real v2a blocks
@pytest.mark.parametrize("layer", list(LAYERS))
def test_decode_matches_gguf_py_on_v2a(layer):
    t = real_tensor(V2A, layer)
    assert t.tensor_type == LAYERS[layer]
    f = rc.FMTS[t.tensor_type]
    for e in (0, 41, 127):
        raw = np.asarray(t.data[e])
        mine = rc.decode(f, raw)
        theirs = dequantize(raw, t.tensor_type).astype(np.float32).reshape(mine.shape)
        assert mine.shape == (2304, 2304)
        np.testing.assert_array_equal(mine.view(np.uint32), theirs.view(np.uint32))


@pytest.mark.parametrize("qt", TYPES)
def test_decode_matches_gguf_py_on_random_blocks(qt):
    f = rc.FMTS[qt]
    raw = random_raw(f, 16, 3, np.random.default_rng(0))
    mine = rc.decode(f, raw)
    np.testing.assert_array_equal(mine.view(np.uint32), dequantize(raw, qt).reshape(mine.shape).view(np.uint32))


# (2) re-encoding the unchanged codes reproduces the original bytes exactly
@pytest.mark.parametrize("layer", list(LAYERS))
def test_reencode_unchanged_is_identity_on_v2a(layer):
    t = real_tensor(V2A, layer)
    f = rc.FMTS[t.tensor_type]
    raw = np.array(t.data[5])
    _, idx, neg = rc.fields(f, raw)
    # scramble every code bit first, so the test cannot pass by leaving bytes alone
    scrambled = raw & rc.fixed_bits_mask(f, raw.shape[1])
    if f.qtype == Q.IQ3_XXS:
        # IQ3_XXS: set_group keeps the partner half of a sign word, so the partner must keep its parity: complement
        # all 8 sign bits of every word (each 4-bit half keeps its parity, every bit changes)
        b = raw.reshape(raw.shape[0], -1, f.bsize)
        aux = rc._aux(b)
        new = aux & np.uint32(0xF0000000)
        for l in range(4):
            byte = ~rc.KSIGNS[(aux >> np.uint32(7 * l)) & 127]
            new |= (byte.astype(np.uint32) & 127) << np.uint32(7 * l)
        s = scrambled.reshape(b.shape)
        for i in range(4):
            s[..., 66 + i:98:4] = ((new >> np.uint32(8 * i)) & 0xFF).astype(np.uint8)
        assert not np.array_equal(scrambled, raw)
    rows = np.arange(raw.shape[0])
    for gi in range(idx.shape[1]):
        rc.set_group(f, scrambled, rows, gi, idx[:, gi], neg[:, gi])
    np.testing.assert_array_equal(scrambled, raw)


@pytest.mark.parametrize("qt", TYPES)
def test_set_group_writes_only_its_group(qt):
    f = rc.FMTS[qt]
    rng = np.random.default_rng(1)
    raw = random_raw(f, 8, 2, rng)
    db0, idx0, neg0 = rc.fields(f, raw)
    rows = np.array([1, 4, 6])
    gi = 37
    new_idx = rng.integers(0, f.grid.shape[0], size=len(rows))
    new_neg = rng.integers(0, 2, size=(len(rows), f.k)).astype(bool)
    if qt == Q.IQ3_XXS:  # keep the sign word even: match the partner group's parity
        par = neg0[rows, gi ^ 1].sum(axis=1) % 2
        bad = new_neg.sum(axis=1) % 2 != par
        new_neg[bad, 0] = ~new_neg[bad, 0]
    out = raw.copy()
    rc.set_group(f, out, rows, gi, new_idx, new_neg)
    db1, idx1, neg1 = rc.fields(f, out)
    np.testing.assert_array_equal(db1, db0)
    np.testing.assert_array_equal(idx1[rows, gi], new_idx)
    np.testing.assert_array_equal(neg1[rows, gi], new_neg)
    keep = np.ones(idx0.shape, dtype=bool)
    keep[rows, gi] = False
    np.testing.assert_array_equal(idx1[keep], idx0[keep])
    np.testing.assert_array_equal(neg1[keep], neg0[keep])
    if qt == Q.IQ3_XXS:
        with pytest.raises(ValueError):
            odd = neg0[rows[:1], gi].copy()
            odd[0, 0] = ~odd[0, 0]
            rc.set_group(f, out.copy(), rows[:1], gi, idx0[rows[:1], gi], odd)


# (3) synthetic Gram with strongly correlated inputs: the objective decreases monotonically, output is valid
def correlated_gram(cols, n, rng, rho=0.97):
    z = rng.standard_normal((n, 4))
    x = np.sqrt(rho) * z[:, rng.integers(0, 4, size=cols)] + np.sqrt(1 - rho) * rng.standard_normal((n, cols))
    x += 0.5  # a mean, as in the captured Grams
    return x.T @ x


@pytest.mark.parametrize("guard", [False, True])
@pytest.mark.parametrize("shrink", [0.0, 0.1])
@pytest.mark.parametrize("qt", TYPES)
def test_refine_decreases_objective_and_stays_valid(qt, shrink, guard):
    f = rc.FMTS[qt]
    rng = np.random.default_rng(2)
    rows, nb = 12, 2
    raw = random_raw(f, rows, nb, rng)
    dq = rc.decode(f, raw)
    w = (dq + 0.004 * rng.standard_normal(dq.shape)).astype(np.float32)
    g = correlated_gram(dq.shape[1], 2000, rng)
    e0 = dq.astype(np.float64) - w
    j_start = float(np.sum(e0 * (e0 @ g)))
    h = g + shrink * np.diag(np.diag(g))  # amendment 9b's objective matrix (shrink 0: amendment 9)
    out, dq1, sw = rc.refine(f, raw, w, h, max_sweeps=4, tol=0.0, g_report=g, gain_guard=guard)
    u = w.astype(np.float64) @ h  # amendment 9c: no row's output gain under h falls below its start
    gain0 = np.einsum("ri,ri->r", dq.astype(np.float64), u) / np.einsum("ri,ri->r", w.astype(np.float64), u)
    gain1 = np.einsum("ri,ri->r", dq1.astype(np.float64), u) / np.einsum("ri,ri->r", w.astype(np.float64), u)
    if guard:
        assert np.all(gain1 >= gain0 - 1e-12)
        assert sw[-1]["min_row_ogain_change"] >= -1e-12
    js = [sw[0]["J_before"]] + [s["J_after"] for s in sw]
    assert sw[0]["JG_before"] == pytest.approx(j_start, rel=1e-9)
    assert js[0] == pytest.approx(float(np.sum(e0 * (e0 @ h))), rel=1e-9)
    assert all(b <= a for a, b in zip(js, js[1:]))
    assert js[-1] < 0.9 * js[0]
    for s in sw:  # the summed exact dJ of accepted moves equals the recomputed objective
        assert s["J_tracked"] == pytest.approx(s["J_after"], rel=1e-8)
    rc.validate(f, out, dq1)
    m = rc.fixed_bits_mask(f, raw.shape[1])
    np.testing.assert_array_equal(out & m, raw & m)


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("qt", TYPES)
def test_ranked_winner_is_the_exact_best_candidate(qt, guarded):
    """The BLAS ranking picks the candidate with the smallest exact dJ among the documented candidate set, and with
    the output-gain guard among the candidates whose numerator change d . uw stays >= -slack."""
    f = rc.FMTS[qt]
    rng = np.random.default_rng(3)
    raw = random_raw(f, 40, 1, rng)
    db, idx, neg = rc.fields(f, raw)
    dq = rc.values(f, db, idx, neg).astype(np.float64)
    w = dq + 0.004 * rng.standard_normal(dq.shape)
    g = correlated_gram(dq.shape[1], 500, rng)
    E = dq - w
    R = E @ g
    gi = 3
    c = slice(gi * f.k, gi * f.k + f.k)
    Gb, Rg, cur = g[c, c], R[:, c], dq[:, c]
    uw = (w @ g)[:, c]
    slack = np.zeros(len(cur))
    thr = np.einsum("ri,ri->r", cur, uw) - slack if guarded else None
    if qt == Q.IQ2_S:
        ci, cn = rc._pick_iq2s(f, Gb, Rg, cur, db[:, gi], neg[:, gi], 1e-6 * np.mean(np.diag(g)), uw, thr)
    else:
        ci, cn = rc._pick_iq3xxs(f, Gb, Rg, cur, db[:, gi], neg[:, gi ^ 1], uw, thr)
    checked = 0
    for r in range(dq.shape[0]):
        if qt == Q.IQ2_S:
            pats = cn[r][None]
        else:
            par = neg[r, gi ^ 1].sum() % 2
            pats = rc._PATS_BY_PAR[par]
        best = np.inf
        for p in pats:
            v = (db[r, gi] * f.grid * np.where(p, np.float32(-1), np.float32(1))).astype(np.float64)
            d = v - cur[r]
            dj = 2 * d @ Rg[r] + np.einsum("ci,ij,cj->c", d, Gb, d)
            if guarded:
                dj = np.where(d @ uw[r] >= -slack[r] - 1e-15, dj, np.inf)
            best = min(best, dj.min())
        if not best < 0:
            continue  # no feasible improving candidate (the unchanged code, dJ = 0, wins): the exact check rejects
        v = (db[r, gi] * f.grid[ci[r]] * np.where(cn[r], np.float32(-1), np.float32(1))).astype(np.float64)
        d = v - cur[r]
        assert 2 * d @ Rg[r] + d @ Gb @ d == pytest.approx(best, rel=1e-6, abs=1e-12 * abs(best) + 1e-18)
        checked += 1
    assert checked >= 3


# (4) every output block decodes to values in the representable set
@pytest.mark.parametrize("name,layers,grams", [
    ("gu-refined-6-20.gguf", {6: Q.IQ2_S, 20: Q.IQ3_XXS}, "gu-6-20"),
    ("gu-refined-6-20-9b.gguf", {6: Q.IQ2_S, 20: Q.IQ3_XXS}, "gu-6-20"),
    ("gu-refined-9-10-11.gguf", {9: Q.IQ3_XXS, 10: Q.IQ3_XXS, 11: Q.IQ3_XXS}, "gu-9-10-11"),
])
def test_refined_output_is_representable(name, layers, grams):
    """Every expert of a refined file decodes (gguf-py == ours) to representable codes; d and scale bits equal v2a's;
    the file holds exactly the refined gate_up tensors; experts under amendment 9b's 2304-token floor keep v2a's
    bytes exactly."""
    path = REFINED.parent / name
    if not path.exists():
        pytest.skip(f"{path} missing")
    assert sorted(t.name for t in gguf.GGUFReader(path).tensors) == sorted(
        f"blk.{l}.ffn_gate_up_exps.weight" for l in layers)
    for layer, qt in layers.items():
        t = real_tensor(path, layer)
        assert t.tensor_type == qt and [int(x) for x in t.shape] == [2304, 2304, 128]
        f = rc.FMTS[qt]
        o = real_tensor(V2A, layer)
        m = rc.fixed_bits_mask(f, t.data.shape[2])
        counts = np.fromfile(ROOT / "models" / "grams" / grams / f"blk.{layer}.ffn_gate_up_exps.weight.gram.counts.i64",
                             dtype=np.int64)
        for e in range(128):
            raw = np.asarray(t.data[e])
            rc.validate(f, raw)
            np.testing.assert_array_equal(raw & m, np.asarray(o.data[e]) & m)
            if counts[e] < 2304:
                np.testing.assert_array_equal(raw, np.asarray(o.data[e]))


def test_validate_rejects_bad_values():
    f = rc.FMTS[Q.IQ2_S]
    raw = random_raw(f, 2, 1, np.random.default_rng(4))
    rc.validate(f, raw)
    with pytest.raises(AssertionError):
        rc.validate(f, raw, rc.decode(f, raw) * np.float32(1.5))


# (5) Astra review fixes (reviews/2026-11-22-refiner-astra.md), each test written to fail before its fix
def iq2s_row(db_d, idx, neg):
    """One IQ2_S row of len(idx) // 32 blocks: fp16 d = db_d (so db = d / 8 with all sub-block scales 0), group gi
    gets grid index idx[gi] and signs neg[gi] (8 bools)."""
    f = rc.FMTS[Q.IQ2_S]
    nb = len(idx) // f.gpb
    raw = np.zeros((1, nb, f.bsize), dtype=np.uint8)
    raw[..., :2] = np.array([db_d], dtype=np.float16).view(np.uint8)
    raw = raw.reshape(1, -1)
    for gi in range(len(idx)):
        rc.set_group(f, raw, np.array([0]), gi, np.array([idx[gi]]), np.asarray(neg[gi], dtype=bool)[None])
    return raw


def test_iq2s_searches_signs_astra_point1():
    """Astra point 1: db = 1, grid 0 (all 8s), q[0:2] = (8, 8), w[0:2] = (1, 1), q[8] = w[8] = -8, rest exact; G =
    identity with the {0, 1, 8} block all ones. Flipping only q[0]'s sign lowers the regularised objective from
    205.8 to 17 and raises the gain numerator by 94.4; signs fixed from the continuous target cannot find it."""
    f = rc.FMTS[Q.IQ2_S]
    neg = np.zeros((32, 8), dtype=bool)
    neg[1, 0] = True  # q[8] = -8
    raw = iq2s_row(8.0, np.zeros(32, dtype=np.int64), neg)
    q = rc.decode(f, raw)
    assert q[0, 0] == 8 and q[0, 1] == 8 and q[0, 8] == -8 and np.all(np.abs(q) == 8)
    w = q.copy()
    w[0, :2] = 1
    g = np.eye(256)
    g[np.ix_([0, 1, 8], [0, 1, 8])] = 1.0
    h = g + 0.1 * np.diag(np.diag(g))
    e = q.astype(np.float64) - w
    assert float(np.sum(e * (e @ h))) == pytest.approx(205.8)
    out, dq1, sw = rc.refine(f, raw, w, h, max_sweeps=4, tol=0.0, g_report=g, gain_guard=True)
    assert sw[-1]["J_after"] <= 17 + 1e-9
    assert sw[-1]["min_row_ogain_change"] >= 0
    rc.validate(f, out, dq1)


def test_zero_unregularised_denominator_is_null_astra_point2(monkeypatch):
    """Astra point 2: 2304 identical tokens (1, 1, 0, ...) and BF16 rows (1, -1, 0, ...): the count passes, tr(G) > 0,
    tr(W H W^T) > 0, but tr(W G W^T) = 0. The undefined ratios are reported as null instead of raising."""
    f = rc.FMTS[Q.IQ2_S]
    raw = random_raw(f, 2, 1, np.random.default_rng(5))
    w = np.zeros((2, 256), dtype=np.float32)
    w[:, 0], w[:, 1] = 1, -1
    x = np.zeros(256)
    x[:2] = 1
    u = np.triu(2304 * np.outer(x, x)).astype(np.float32)[None]
    n = "blk.7.ffn_gate_up_exps.weight"

    class T:
        tensor_type = Q.IQ2_S
        data = raw[None]

    monkeypatch.setattr(rc, "_W", {"q": {n: T}, "b": {n: T}})
    monkeypatch.setattr(rc, "load_gram", lambda l, kind: (u, np.array([2304])))
    monkeypatch.setattr(rc, "deq_bf16", lambda t, e: w)
    layer, e, raw1, rec = rc._one((7, 0, 2, 1e-4, 1e-6, 0.1, 2304, True))
    assert rec["tr_WGWt"] == 0 and rec["tr_WHWt"] > 0
    assert rec["sweeps"] and all(s["rel_before"] is None and s["rel_after"] is None for s in rec["sweeps"])
    assert all(np.isfinite(s["relreg_before"]) for s in rec["sweeps"])
    assert "rel n/a" in rc._msg(rec)
    rc.validate(f, raw1)


def test_gain_floor_is_a_change_from_baseline_astra_point3():
    """Astra point 3: w all 8s, q equal except q[0] = 43, diagonal G with G[0,0] = 2^-64 and 10 elsewhere. Moving 43
    to 8 removes the error but lowers the gain numerator by 308 * 2^-64 (times 1.1 under H), which vanishes when added
    to the full numerator. Tracked as a change from 0, the move is rejected."""
    f = rc.FMTS[Q.IQ2_S]
    idx = np.zeros(32, dtype=np.int64)
    idx[0] = 1  # grid 1 = (43, 8, 8, 8, 8, 8, 8, 8)
    raw = iq2s_row(8.0, idx, np.zeros((32, 8), dtype=bool))
    q = rc.decode(f, raw)
    assert q[0, 0] == 43 and np.all(q[0, 1:] == 8)
    w = np.full_like(q, 8)
    g = np.diag(np.r_[2.0 ** -64, np.full(255, 10.0)])
    h = g + 0.1 * np.diag(np.diag(g))
    out, dq1, sw = rc.refine(f, raw, w, h, max_sweeps=4, tol=0.0, g_report=g, gain_guard=True)
    np.testing.assert_array_equal(out, raw)
    out2, _, _ = rc.refine(f, raw, w, h, max_sweeps=4, tol=0.0, g_report=g, gain_guard=False)
    assert not np.array_equal(out2, raw)  # without the floor the move is taken (the test exercises the floor)


@pytest.mark.parametrize("guarded", [False, True])
def test_iq2s_ranked_winner_over_all_documented_sign_patterns(guarded):
    """The IQ2_S ranking returns the exact best over every documented sign pattern x all 1024 magnitudes, and the sign
    polish ends in a point no single feasible sign flip improves, never worse than the ranked winner."""
    f = rc.FMTS[Q.IQ2_S]
    rng = np.random.default_rng(6)
    raw = random_raw(f, 40, 1, rng)
    db, idx, neg = rc.fields(f, raw)
    dq = rc.values(f, db, idx, neg).astype(np.float64)
    w = dq + 0.004 * rng.standard_normal(dq.shape)
    g = correlated_gram(dq.shape[1], 500, rng)
    R = (dq - w) @ g
    gi = 5
    c = slice(gi * f.k, gi * f.k + f.k)
    Gb, Rg, cur = g[c, c], R[:, c], dq[:, c]
    uw = (w @ g)[:, c]
    thr = np.einsum("ri,ri->r", cur, uw) if guarded else None
    ridge = 1e-6 * np.mean(np.diag(g))
    pats = rc._iq2s_sign_patterns(Gb, Rg, cur, db[:, gi], neg[:, gi], ridge)
    assert len(pats) == 3
    ci, cn = rc._pick_iq2s(f, Gb, Rg, cur, db[:, gi], neg[:, gi], ridge, uw, thr)

    def dj(r, gidx, ng):
        v = (db[r, gi] * f.grid[gidx] * np.where(ng, np.float32(-1), np.float32(1))).astype(np.float64)
        d = v - cur[r]
        return 2 * d @ Rg[r] + d @ Gb @ d, d @ uw[r]

    checked = 0
    for r in range(dq.shape[0]):
        best = np.inf
        for p in pats:
            v = (db[r, gi] * f.grid * np.where(p[r], np.float32(-1), np.float32(1))).astype(np.float64)
            d = v - cur[r]
            s = 2 * d @ Rg[r] + np.einsum("ci,ij,cj->c", d, Gb, d)
            if guarded:
                s = np.where(d @ uw[r] >= -1e-15 * abs(thr[r]) - 1e-18, s, np.inf)
            best = min(best, s.min())
        if best < 0:
            assert dj(r, ci[r], cn[r])[0] == pytest.approx(best, rel=1e-6, abs=1e-12 * abs(best) + 1e-18)
            checked += 1
    assert checked >= 3
    pn = rc._polish_iq2s(f, Gb, Rg, cur, db[:, gi], ci, cn, uw, thr)
    improved = 0
    for r in range(dq.shape[0]):
        d0, d1 = dj(r, ci[r], cn[r])[0], dj(r, ci[r], pn[r])
        assert d1[0] <= d0 + 1e-12 * abs(d0) + 1e-18
        improved += d1[0] < d0 - 1e-9 * abs(d0)
        for i in range(f.k):
            fl = pn[r].copy()
            fl[i] = ~fl[i]
            df = dj(r, ci[r], fl)
            if not guarded or df[1] >= 0:
                assert df[0] >= d1[0] - 1e-9 * abs(d1[0]) - 1e-18
    assert improved >= 1


@pytest.mark.parametrize("qt", TYPES)
def test_validate_accepts_negative_d_astra_point20(qt):
    f = rc.FMTS[qt]
    raw = random_raw(f, 4, 2, np.random.default_rng(3)).reshape(4, 2, f.bsize)
    d = raw[..., :2].copy().view(np.float16)
    raw[..., :2] = (-d).view(np.uint8)
    raw = raw.reshape(4, -1)
    rc.validate(f, raw)  # decode equals gguf-py and every value is |d| * level * (+-1)
    assert np.all(rc.fields(f, raw)[0] < 0)


def test_singular_group_with_zero_ridge_astra_point32():
    k = rc.FMTS[Q.IQ2_S].k
    Gb = np.ones((k, k))  # rank 1
    rng = np.random.default_rng(4)
    Rg, cur = rng.standard_normal((3, k)), rng.standard_normal((3, k))
    pats = rc._iq2s_sign_patterns(Gb, Rg, cur, np.full(3, 1e-3), np.zeros((3, k), dtype=bool), 0.0)
    assert len(pats) == 3 and all(p.shape == (3, k) for p in pats)


# (amendment 20) the scale step: nibble and fp16 d writes decode as documented; the objective falls; codes stay
@pytest.mark.parametrize("qt", TYPES)
def test_set_scale_changes_only_its_sub_block(qt):
    f = rc.FMTS[qt]
    rng = np.random.default_rng(5)
    raw = random_raw(f, 3, 2, rng)
    L = rc._sub_len(f)
    for m in (0, 3, 256 // L + 1):
        out = raw.copy()
        rc._set_scale(f, out, np.arange(3), m, np.full(3, 11))
        db0, idx0, neg0 = rc.fields(f, raw)
        db1, idx1, neg1 = rc.fields(f, out)
        gs = np.arange(m * L // f.k, (m + 1) * L // f.k)
        d = raw.reshape(3, 2, f.bsize)[:, m * L // 256, :2].copy().view(np.float16).reshape(3).astype(np.float32)
        c = np.float32(0.25 if qt == Q.IQ2_S else 0.5)
        np.testing.assert_array_equal(db1[:, gs], np.repeat((d * (np.float32(0.5) + np.float32(11)) * c)[:, None], len(gs), 1))
        other = np.setdiff1d(np.arange(db0.shape[1]), gs)
        np.testing.assert_array_equal(db1[:, other], db0[:, other])
        np.testing.assert_array_equal(idx1, idx0)
        np.testing.assert_array_equal(neg1, neg0)
        rc.validate(f, out)


@pytest.mark.parametrize("guard", [False, True])
@pytest.mark.parametrize("qt", TYPES)
def test_refine_with_scales_moves_scales_and_tracks_the_objective(qt, guard):
    f = rc.FMTS[qt]
    rng = np.random.default_rng(3)
    rows, nb = 12, 2
    raw = random_raw(f, rows, nb, rng)
    dq = rc.decode(f, raw)
    w = (1.15 * dq + 0.004 * rng.standard_normal(dq.shape)).astype(np.float32)  # scales are off by 15%
    g = correlated_gram(dq.shape[1], 2000, rng)
    out0, dq0, sw0 = rc.refine(f, raw, w, g, max_sweeps=3, tol=0.0, gain_guard=guard)
    out1, dq1, sw1 = rc.refine(f, raw, w, g, max_sweeps=3, tol=0.0, gain_guard=guard, scales=True)
    assert sum(s["scale_moves"] + s["d_moves"] for s in sw1) > 0
    js = [sw1[0]["J_before"]] + [s["J_after"] for s in sw1]
    assert all(b <= a for a, b in zip(js, js[1:]))
    for s in sw1:
        assert s["J_tracked"] == pytest.approx(s["J_after"], rel=1e-8)
    assert sw1[-1]["J_after"] < sw0[-1]["J_after"]  # a 15% scale error is what codes alone cannot fix
    if guard:
        u = w.astype(np.float64) @ g
        gain = lambda q: np.einsum("ri,ri->r", q.astype(np.float64), u) / np.einsum("ri,ri->r", w.astype(np.float64), u)
        assert np.all(gain(dq1) >= gain(dq) - 1e-12)
    rc.validate(f, out1, dq1)


# (6) amendment 27 note 3: the error-feedback start
def test_upper_factor():
    rng = np.random.default_rng(7)
    h = correlated_gram(24, 500, rng)
    u = rc.upper_factor(h, 0.0)
    assert np.allclose(np.tril(u, -1), 0)
    np.testing.assert_allclose(u @ u.T, h, rtol=1e-10, atol=1e-8 * np.abs(h).max())


def _j(f, raw, w, h):
    e = rc.decode(f, raw).astype(np.float64) - w.astype(np.float64)
    return float(np.sum(e * (e @ h)))


@pytest.mark.parametrize("qt", TYPES)
def test_ldlq_diagonal_equals_one_sweep(qt):
    """With a diagonal objective the groups decouple, so the pass equals one unguarded coordinate sweep."""
    f = rc.FMTS[qt]
    rng = np.random.default_rng(8)
    raw = random_raw(f, 10, 2, rng)
    w = (rc.decode(f, raw) + 0.004 * rng.standard_normal((10, 512))).astype(np.float32)
    h = np.diag(rng.uniform(0.5, 2.0, 512))
    a = rc.ldlq_start(f, raw, w, h, 0.0)
    b, _, _ = rc.refine(f, raw, w, h, max_sweeps=1, tol=0.0, gain_guard=False)
    assert _j(f, a, w, h) == pytest.approx(_j(f, b, w, h), rel=1e-9)


@pytest.mark.parametrize("qt", TYPES)
def test_ldlq_feedback_beats_rounding_blind_to_correlation(qt):
    """On strongly correlated inputs the pass beats the same pass under diag(h) (no feedback), scored under h,
    beats a random start, keeps d and scale bits, and stays representable."""
    f = rc.FMTS[qt]
    rng = np.random.default_rng(9)
    raw = random_raw(f, 12, 2, rng)
    w = (rc.decode(f, raw) + 0.004 * rng.standard_normal((12, 512))).astype(np.float32)
    h = correlated_gram(512, 2000, rng)
    a = rc.ldlq_start(f, raw, w, h)
    d = rc.ldlq_start(f, raw, w, np.diag(np.diag(h)))
    assert _j(f, a, w, h) < 0.9 * _j(f, d, w, h)
    assert _j(f, a, w, h) < _j(f, raw, w, h)
    rc.validate(f, a)
    m = rc.fixed_bits_mask(f, raw.shape[1])
    np.testing.assert_array_equal(a & m, raw & m)


def test_ldlq_iq3xxs_matches_brute_force_oracle():
    """Each group's IQ3_XXS choice is the exhaustive minimiser of ||(v - w_k) U_b + f||^2 over the grid and the sign
    patterns that keep the partner's parity, with f from the groups already set (non-diagonal h, both parities)."""
    f = rc.FMTS[Q.IQ3_XXS]
    rng = np.random.default_rng(10)
    raw = random_raw(f, 3, 1, rng)
    w = (rc.decode(f, raw) + 0.004 * rng.standard_normal((3, 256))).astype(np.float32)
    h = correlated_gram(256, 1500, rng)
    got = rc.ldlq_start(f, raw, w, h)
    u = rc.upper_factor(h)
    db, idx, neg = rc.fields(f, raw)
    gidx, gneg = rc.fields(f, got)[1:]
    pats = np.array([[(p >> i) & 1 for i in range(4)] for p in range(16)], dtype=bool)
    w64 = w.astype(np.float64)
    pars = set()
    for r in range(3):
        e = np.zeros(256)
        cur_neg = neg[r].copy()
        for gi in range(64):
            c = slice(4 * gi, 4 * gi + 4)
            fk = e[:4 * gi] @ u[:4 * gi, c]
            par = cur_neg[gi ^ 1].sum() % 2
            pars.add(int(par))
            best, arg = np.inf, None
            for p in pats[pats.sum(1) % 2 == par]:
                v = db[r, gi] * f.grid.astype(np.float64) * np.where(p, -1.0, 1.0)  # [256, 4]
                sc = np.sum(((v - w64[r, c]) @ u[c, c] + fk) ** 2, axis=1)
                i = int(np.argmin(sc))
                if sc[i] < best:
                    best, arg = sc[i], (i, p)
            assert gidx[r, gi] == arg[0] and np.array_equal(gneg[r, gi], arg[1])
            cur_neg[gi] = arg[1]
            vv = (db[r, gi] * f.grid[arg[0]] * np.where(arg[1], np.float32(-1), np.float32(1))).astype(np.float64)
            e[c] = vv - w64[r, c]
    assert pars == {0, 1}


@pytest.mark.parametrize("qt", TYPES)
def test_ldlq_rows_never_worse_than_quant_per_row(qt):
    """Per row: J under h not above --quant's, output-gain numerator not below it; a failed factorization keeps raw0."""
    f = rc.FMTS[qt]
    rng = np.random.default_rng(11)
    raw = random_raw(f, 16, 2, rng)
    w = (rc.decode(f, raw) + 0.004 * rng.standard_normal((16, 512))).astype(np.float32)
    h = correlated_gram(512, 2000, rng)
    out, rec = rc.ldlq_rows(f, raw, w, h)
    w64 = w.astype(np.float64)
    q0, q1 = rc.decode(f, raw).astype(np.float64), rc.decode(f, out).astype(np.float64)
    j = lambda q: np.einsum("ri,ri->r", (q - w64) @ h, q - w64)  # noqa: E731
    assert np.all(j(q1) <= j(q0)) and rec["kept_rows"] > 0
    assert np.all(np.einsum("ri,ri->r", q1 - q0, w64 @ h) >= 0)
    assert rec["J_start"] == pytest.approx(float(j(q1).sum()), rel=1e-9)
    bad, rec2 = rc.ldlq_rows(f, raw, w, np.zeros((512, 512)), 0.0)
    np.testing.assert_array_equal(bad, raw)
    assert rec2["kept_rows"] == 0 and "error" in rec2


def test_ldlq_rows_without_floor_keeps_every_row_that_lowers_j():
    f = rc.FMTS[Q.IQ2_S]
    rng = np.random.default_rng(12)
    raw = random_raw(f, 16, 2, rng)
    w = (rc.decode(f, raw) + 0.004 * rng.standard_normal((16, 512))).astype(np.float32)
    h = correlated_gram(512, 2000, rng)
    a, ra = rc.ldlq_rows(f, raw, w, h)
    b, rb = rc.ldlq_rows(f, raw, w, h, floor=False)
    full = rc.ldlq_start(f, raw, w, h)
    w64 = w.astype(np.float64)
    j = lambda r: np.einsum("ri,ri->r", (rc.decode(f, r) - w64) @ h, rc.decode(f, r) - w64)  # noqa: E731
    assert rb["kept_rows"] == int(np.sum(j(full) < j(raw))) >= ra["kept_rows"]
    assert rb["J_start"] <= ra["J_start"]


# ---- amendment 33: IQ2_XXS and IQ2_XS ----------------------------------------------------------------------------
TYPES2X = (Q.IQ2_XXS, Q.IQ2_XS)
C1 = ROOT / "models" / "c1.gguf"
C1_LAYERS = {7: Q.IQ2_XXS, 10: Q.IQ2_XS}


def even_random_raw(f, rows, nb, rng):
    """random_raw: every byte pattern is a legal IQ2_XXS / IQ2_XS code (7 stored sign bits, parity implied)."""
    return random_raw(f, rows, nb, rng)


@pytest.mark.parametrize("layer", list(C1_LAYERS))
def test_iq2x_decode_and_identity_on_c1(layer):
    t = real_tensor(C1, layer)
    assert t.tensor_type == C1_LAYERS[layer]
    f = rc.FMTS[t.tensor_type]
    for e in (0, 63, 127):
        raw = np.array(t.data[e])
        db, idx, neg = rc.fields(f, raw)
        mine = rc.values(f, db, idx, neg)
        theirs = dequantize(raw, t.tensor_type).astype(np.float32).reshape(mine.shape)
        np.testing.assert_array_equal(mine.view(np.uint32), theirs.view(np.uint32))
        rc.validate(f, raw)
        scrambled = raw & rc.fixed_bits_mask(f, raw.shape[1])  # every code bit cleared first
        assert not np.array_equal(scrambled, raw)
        rows = np.arange(raw.shape[0])
        for gi in range(idx.shape[1]):
            rc.set_group(f, scrambled, rows, gi, idx[:, gi], neg[:, gi])
        np.testing.assert_array_equal(scrambled, raw)


@pytest.mark.parametrize("qt", TYPES2X)
def test_iq2x_decode_random_and_set_group(qt):
    f = rc.FMTS[qt]
    rng = np.random.default_rng(21)
    raw = even_random_raw(f, 8, 2, rng)
    mine = rc.decode(f, raw)
    np.testing.assert_array_equal(mine.view(np.uint32), dequantize(raw, qt).reshape(mine.shape).view(np.uint32))
    db0, idx0, neg0 = rc.fields(f, raw)
    rows, gi = np.array([0, 3, 7]), 45
    new_idx = rng.integers(0, f.grid.shape[0], size=3)
    new_neg = rc.EVEN8[rng.integers(0, 128, size=3)]
    out = raw.copy()
    rc.set_group(f, out, rows, gi, new_idx, new_neg)
    db1, idx1, neg1 = rc.fields(f, out)
    np.testing.assert_array_equal(db1, db0)
    np.testing.assert_array_equal(idx1[rows, gi], new_idx)
    np.testing.assert_array_equal(neg1[rows, gi], new_neg)
    keep = np.ones(idx0.shape, dtype=bool)
    keep[rows, gi] = False
    np.testing.assert_array_equal(idx1[keep], idx0[keep])
    np.testing.assert_array_equal(neg1[keep], neg0[keep])
    m = rc.fixed_bits_mask(f, raw.shape[1])
    np.testing.assert_array_equal(out & m, raw & m)
    odd = new_neg[:1].copy()
    odd[0, 0] = ~odd[0, 0]
    with pytest.raises(ValueError):
        rc.set_group(f, out.copy(), rows[:1], gi, new_idx[:1], odd)


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("qt", TYPES2X)
def test_iq2x_picker_near_brute_force(qt, guarded):
    """Amendment 33: over 60 rows of one group, the picker's choice equals the exhaustive minimum over all grids x 128
    even sign patterns (among guard-feasible candidates when guarded) in at least 90% of the rows that have an
    improving feasible code, and its mean excess there is below 2% of the mean |minimum|. Rows without one are
    skipped, as in test_ranked_winner_is_the_exact_best_candidate: refine's exact check keeps their current code.
    History: shortlist 16 failed guarded (44 of 60, those rows counted as misses); 32 passed; 12 failed; 16 with
    float32 ranking and a guarded shortlist passed and is the default (amendment 33). Guarded, the returned code
    must itself be feasible (Sol 2026-12-03 point 7)."""
    f = rc.FMTS[qt]
    rng = np.random.default_rng(22)
    raw = even_random_raw(f, 60, 1, rng)
    db, idx, neg = rc.fields(f, raw)
    dq = rc.values(f, db, idx, neg).astype(np.float64)
    w = dq + 0.004 * rng.standard_normal(dq.shape)
    g = correlated_gram(dq.shape[1], 500, rng)
    R = (dq - w) @ g
    gi = 5
    c = slice(gi * 8, gi * 8 + 8)
    Gb, Rg, cur = g[c, c], R[:, c], dq[:, c]
    uw = (w @ g)[:, c]
    thr = np.einsum("ri,ri->r", cur, uw) if guarded else None
    ci, cn = rc._pick_iq2x(f, Gb, Rg, cur, db[:, gi], neg[:, gi], 1e-6 * np.mean(np.diag(g)), uw, thr)
    assert not np.any(cn.sum(axis=1) % 2)
    hit, n_imp, excess, mags = 0, 0, [], []
    for r in range(60):
        v = (db[r, gi] * f.grid[:, None, :] * np.where(rc.EVEN8, np.float32(-1), np.float32(1))[None]).astype(np.float64)
        d = (v - cur[r]).reshape(-1, 8)
        dj = 2 * d @ Rg[r] + np.einsum("ci,ij,cj->c", d, Gb, d)
        if guarded:
            dj = np.where(v.reshape(-1, 8) @ uw[r] >= thr[r] - 1e-12 * abs(thr[r]), dj, np.inf)
        best = dj.min()
        vv = (db[r, gi] * f.grid[ci[r]] * np.where(cn[r], np.float32(-1), np.float32(1))).astype(np.float64)
        dd = vv - cur[r]
        got = 2 * dd @ Rg[r] + dd @ Gb @ dd
        if guarded and best < 0:
            assert vv @ uw[r] >= thr[r] - 1e-12 * abs(thr[r])
        if not best < 0:
            continue
        n_imp += 1
        hit += got <= best + 1e-9 * abs(best) + 1e-18
        excess.append(got - best)
        mags.append(abs(best))
    assert n_imp >= 30
    assert hit >= 0.9 * n_imp, (hit, n_imp)
    assert np.mean(excess) < 0.02 * np.mean(mags)


@pytest.mark.parametrize("guard", [False, True])
@pytest.mark.parametrize("qt", TYPES2X)
def test_iq2x_refine_decreases_objective_and_stays_valid(qt, guard):
    f = rc.FMTS[qt]
    rng = np.random.default_rng(23)
    raw = even_random_raw(f, 12, 2, rng)
    dq = rc.decode(f, raw)
    w = (dq + 0.004 * rng.standard_normal(dq.shape)).astype(np.float32)
    h = correlated_gram(dq.shape[1], 2000, rng)
    out, dq1, sw = rc.refine(f, raw, w, h, max_sweeps=4, tol=0.0, g_report=h, gain_guard=guard)
    js = [sw[0]["J_before"]] + [s["J_after"] for s in sw]
    assert all(b <= a for a, b in zip(js, js[1:]))
    assert js[-1] < 0.9 * js[0]
    for s in sw:
        assert s["J_tracked"] == pytest.approx(s["J_after"], rel=1e-8)
    if guard:
        assert sw[-1]["min_row_ogain_change"] >= -1e-12
    rc.validate(f, out, dq1)
    m = rc.fixed_bits_mask(f, raw.shape[1])
    np.testing.assert_array_equal(out & m, raw & m)


@pytest.mark.parametrize("qt", TYPES2X)
def test_iq2x_ldlq_feedback_beats_rounding_blind_to_correlation(qt):
    f = rc.FMTS[qt]
    rng = np.random.default_rng(24)
    raw = even_random_raw(f, 12, 2, rng)
    w = (rc.decode(f, raw) + 0.004 * rng.standard_normal((12, 512))).astype(np.float32)
    h = correlated_gram(512, 2000, rng)
    a = rc.ldlq_start(f, raw, w, h)
    d = rc.ldlq_start(f, raw, w, np.diag(np.diag(h)))
    assert _j(f, a, w, h) < 0.9 * _j(f, d, w, h)
    assert _j(f, a, w, h) < _j(f, raw, w, h)
    rc.validate(f, a)
    m = rc.fixed_bits_mask(f, raw.shape[1])
    np.testing.assert_array_equal(a & m, raw & m)
    r, rec = rc.ldlq_rows(f, raw, w, h, floor=False)
    rc.validate(f, r)
    assert rec["kept_rows"] > 0 and rec["J_start"] < rec["J_quant"]  # Sol point 7: not a silent no-op


@pytest.mark.parametrize("qt", TYPES2X)
def test_iq2x_float32_tie_is_resolved_exactly(qt):
    """Sol 2026-12-03 point 3: with an ill-conditioned group (diag 1, 1e8, ...), float32 ranking alone ties grid 0
    and grid 1; the exact rescoring must still move the row from grid 1 (dJ 0) to the target grid 0 (dJ < 0)."""
    f = rc.FMTS[qt]
    raw = np.zeros((1, f.bsize), dtype=np.uint8)
    raw[0, :2] = np.array([8.0], dtype=np.float16).view(np.uint8)  # d = 8, scale nibbles 0: db = 1
    tgt = rc.decode(f, raw).astype(np.float32)  # every group at grid 0, all signs plus
    i1 = 1 if np.any(f.grid[1] != f.grid[0]) else 2
    rc.set_group(f, raw, np.array([0]), 0, np.array([i1]), np.zeros((1, 8), dtype=bool))
    h = np.diag(np.tile([1.0] + [1e8] * 7, 32))
    out, dq1, sw = rc.refine(f, raw, tgt, h, max_sweeps=2, tol=0.0, gain_guard=False)
    np.testing.assert_array_equal(dq1, tgt)


def test_iq2x_scales_not_supported():
    with pytest.raises(NotImplementedError):
        rc._sub_len(rc.FMTS[Q.IQ2_XS])


# ---- amendment 33 path check, item 5: IQ1_S ----------------------------------------------------------------------
M0RKA = ROOT / "models" / "m0rk-A.gguf"


def test_iq1s_decode_and_identity_on_m0rk_a():
    t = real_tensor(M0RKA, 0)
    assert t.tensor_type == Q.IQ1_S
    f = rc.FMTS[Q.IQ1_S]
    for e in (0, 63, 127):
        raw = np.array(t.data[e])
        mine = rc.decode(f, raw)
        theirs = dequantize(raw, Q.IQ1_S).astype(np.float32).reshape(mine.shape)
        np.testing.assert_array_equal(mine.view(np.uint32), theirs.view(np.uint32))
        rc.validate(f, raw)
        db, idx, neg = rc.fields(f, raw)
        assert not neg.any()
        off = rc.offsets(f, raw)
        assert set(np.unique(off)) <= {np.float32(0.125), np.float32(-0.125)} and len(np.unique(off)) == 2
        scrambled = raw & rc.fixed_bits_mask(f, raw.shape[1])  # every code bit cleared, scale and delta kept
        assert not np.array_equal(scrambled, raw)
        rows = np.arange(raw.shape[0])
        for gi in range(idx.shape[1]):
            rc.set_group(f, scrambled, rows, gi, idx[:, gi], neg[:, gi])
        np.testing.assert_array_equal(scrambled, raw)


def test_iq1s_decode_random_and_set_group():
    f = rc.FMTS[Q.IQ1_S]
    rng = np.random.default_rng(31)
    raw = random_raw(f, 8, 2, rng)
    mine = rc.decode(f, raw)
    np.testing.assert_array_equal(mine.view(np.uint32), dequantize(raw, Q.IQ1_S).reshape(mine.shape).view(np.uint32))
    db0, idx0, neg0 = rc.fields(f, raw)
    rows, gi = np.array([1, 4, 6]), 37
    new_idx = rng.integers(0, 2048, size=3)
    out = raw.copy()
    rc.set_group(f, out, rows, gi, new_idx, np.zeros((3, 8), dtype=bool))
    db1, idx1, _ = rc.fields(f, out)
    np.testing.assert_array_equal(db1, db0)
    np.testing.assert_array_equal(idx1[rows, gi], new_idx)
    keep = np.ones(idx0.shape, dtype=bool)
    keep[rows, gi] = False
    np.testing.assert_array_equal(idx1[keep], idx0[keep])
    np.testing.assert_array_equal(rc.offsets(f, out), rc.offsets(f, raw))
    m = rc.fixed_bits_mask(f, raw.shape[1])
    np.testing.assert_array_equal(out & m, raw & m)
    rc.validate(f, out)
    with pytest.raises(ValueError):
        rc.set_group(f, out.copy(), rows[:1], gi, new_idx[:1], np.ones((1, 8), dtype=bool))


@pytest.mark.parametrize("guarded", [False, True])
def test_iq1s_picker_is_the_exhaustive_minimum(guarded):
    """The picker scores all 2048 grids, so its choice must equal the brute-force minimum of the exact dJ of the
    float32 values (feasible ones when guarded) in every row, up to float rounding of near-ties."""
    f = rc.FMTS[Q.IQ1_S]
    rng = np.random.default_rng(32)
    raw = random_raw(f, 60, 1, rng)
    db, idx, neg = rc.fields(f, raw)
    off = rc.offsets(f, raw)
    dq = rc.decode(f, raw).astype(np.float64)
    w = dq + 0.004 * rng.standard_normal(dq.shape)
    g = correlated_gram(dq.shape[1], 500, rng)
    R = (dq - w) @ g
    gi = 9
    c = slice(gi * 8, gi * 8 + 8)
    Gb, Rg, cur = g[c, c], R[:, c], dq[:, c]
    uw = (w @ g)[:, c]
    thr = np.einsum("ri,ri->r", cur, uw) if guarded else None
    ci, cn = rc._pick_small(f, Gb, Rg, cur, db[:, gi], off[:, gi], uw, thr)
    assert not cn.any()
    n_imp = 0
    for r in range(60):
        v = rc.gvals(f, np.full(2048, db[r, gi]), np.arange(2048), np.zeros((2048, 8), bool),
                     np.full(2048, off[r, gi])).astype(np.float64)
        d = v - cur[r]
        dj = 2 * d @ Rg[r] + np.einsum("ci,ij,cj->c", d, Gb, d)
        if guarded:
            dj = np.where(v @ uw[r] >= thr[r], dj, np.inf)
        best = dj.min()
        got = dj[ci[r]]
        n_imp += best < 0
        assert got <= best + 1e-9 * abs(best) + 1e-18, (r, got, best)
    assert n_imp >= 30


@pytest.mark.parametrize("guard", [False, True])
def test_iq1s_refine_decreases_objective_and_stays_valid(guard):
    f = rc.FMTS[Q.IQ1_S]
    rng = np.random.default_rng(33)
    raw = random_raw(f, 12, 2, rng)
    dq = rc.decode(f, raw)
    w = (dq + 0.004 * rng.standard_normal(dq.shape)).astype(np.float32)
    h = correlated_gram(dq.shape[1], 2000, rng)
    out, dq1, sw = rc.refine(f, raw, w, h, max_sweeps=4, tol=0.0, g_report=h, gain_guard=guard)
    js = [sw[0]["J_before"]] + [s["J_after"] for s in sw]
    assert all(b <= a for a, b in zip(js, js[1:]))
    assert js[-1] < 0.9 * js[0]
    for s in sw:
        assert s["J_tracked"] == pytest.approx(s["J_after"], rel=1e-8)
    if guard:
        assert sw[-1]["min_row_ogain_change"] >= -1e-12
    rc.validate(f, out, dq1)
    m = rc.fixed_bits_mask(f, raw.shape[1])
    np.testing.assert_array_equal(out & m, raw & m)


def test_iq1s_ldlq_feedback_and_rows():
    f = rc.FMTS[Q.IQ1_S]
    rng = np.random.default_rng(34)
    raw = random_raw(f, 12, 2, rng)
    w = (rc.decode(f, raw) + 0.004 * rng.standard_normal((12, 512))).astype(np.float32)
    h = correlated_gram(512, 2000, rng)
    a = rc.ldlq_start(f, raw, w, h)
    d = rc.ldlq_start(f, raw, w, np.diag(np.diag(h)))
    assert _j(f, a, w, h) < 0.9 * _j(f, d, w, h)
    assert _j(f, a, w, h) < _j(f, raw, w, h)
    rc.validate(f, a)
    m = rc.fixed_bits_mask(f, raw.shape[1])
    np.testing.assert_array_equal(a & m, raw & m)
    r, rec = rc.ldlq_rows(f, raw, w, h, floor=False)
    rc.validate(f, r)
    assert rec["kept_rows"] > 0 and rec["J_start"] < rec["J_quant"]


def test_iq1s_scales_not_supported():
    with pytest.raises(NotImplementedError):
        rc._sub_len(rc.FMTS[Q.IQ1_S])


def _iq1s_block(d_bytes):
    f = rc.FMTS[Q.IQ1_S]
    raw = np.zeros((1, f.bsize), dtype=np.uint8)
    raw[0, :2] = d_bytes
    return f, raw


def test_iq1s_float64_tie_resolved_exactly_sol_point2():
    """Sol 2026-12-04 point 2: d = 1, H = 1.1 diag(2^-60, 1, ...), target (1.125, -0.875, ...): the expanded scores
    tie, and the exact rescoring must still reach J = 0 (grid 1)."""
    f, raw = _iq1s_block([0x00, 0x3C])
    tgt = rc.decode(f, raw).astype(np.float32).copy()
    g1 = rc.gvals(f, np.array([np.float32(1)]), np.array([1]), np.zeros((1, 8), bool), np.array([np.float32(0.125)]))[0]
    tgt[0, :8] = g1
    h = 1.1 * np.diag(np.r_[2.0 ** -60, np.ones(255)])
    out, dq1, sw = rc.refine(f, raw, tgt, h, max_sweeps=2, tol=0.0, gain_guard=False)
    np.testing.assert_array_equal(dq1, tgt)


def test_iq1s_guard_boundary_keeps_feasible_improvement_sol_point3():
    """Sol 2026-12-04 point 3: d bytes 01 3C, H = 3.3 I, target zero except w[7] = -1: a gain-neutral grid with
    dJ < 0 must not be lost to the rounding of a split dot product."""
    f, raw = _iq1s_block([0x01, 0x3C])
    tgt = np.zeros((1, 256), dtype=np.float32)
    tgt[0, 7] = -1
    h = 3.3 * np.eye(256)
    out, dq1, sw = rc.refine(f, raw, tgt, h, max_sweeps=1, tol=0.0, gain_guard=True)
    e0 = (rc.decode(f, raw)[0, :8] - tgt[0, :8]).astype(np.float64)
    e1 = (dq1[0, :8] - tgt[0, :8]).astype(np.float64)
    assert 3.3 * (e1 @ e1) < 3.3 * (e0 @ e0) - 4.0  # group 0 itself moved


# ---- amendment 33: Q2_0 (down projections) --------------------------------------------------------------------------
def test_q20_decode_and_identity_on_m0rk_a():
    t = {x.name: x for x in gguf.GGUFReader(M0RKA).tensors}["blk.7.ffn_down_exps.weight"] if M0RKA.exists() else None
    if t is None:
        pytest.skip("m0rk-A missing")
    assert t.tensor_type == Q.Q2_0
    f = rc.FMTS[Q.Q2_0]
    for e in (0, 127):
        raw = np.array(t.data[e])
        mine = rc.decode(f, raw)
        assert mine.shape == (2304, 1152)
        np.testing.assert_array_equal(mine.view(np.uint32),
                                      dequantize(raw, Q.Q2_0).astype(np.float32).reshape(mine.shape).view(np.uint32))
        rc.validate(f, raw)
        db, idx, neg = rc.fields(f, raw)
        scrambled = raw & rc.fixed_bits_mask(f, raw.shape[1])
        rows = np.arange(raw.shape[0])
        for gi in range(0, idx.shape[1]):
            rc.set_group(f, scrambled, rows, gi, idx[:, gi], neg[:, gi])
        np.testing.assert_array_equal(scrambled, raw)


def test_q20_picker_exhaustive_and_refine():
    f = rc.FMTS[Q.Q2_0]
    rng = np.random.default_rng(41)
    raw = random_raw(f, 40, 8, rng)
    mine = rc.decode(f, raw)
    np.testing.assert_array_equal(mine.view(np.uint32), dequantize(raw, Q.Q2_0).reshape(mine.shape).view(np.uint32))
    dq = mine.astype(np.float64)
    w = dq + 0.002 * rng.standard_normal(dq.shape)
    g = correlated_gram(512, 2000, rng)
    R = (dq - w) @ g
    for guarded in (False, True):
        gi = 77
        Gb, Rg, cur = g[gi:gi + 1, gi:gi + 1], R[:, gi:gi + 1], dq[:, gi:gi + 1]
        uw = (w @ g)[:, gi:gi + 1]
        thr = (cur * uw)[:, 0] if guarded else None
        db = rc.fields(f, raw)[0]
        ci, cn = rc._pick_small(f, Gb, Rg, cur, db[:, gi], None, uw, thr)
        for r in range(40):
            v = (db[r, gi] * f.grid[:, 0]).astype(np.float64)
            dd = v - cur[r, 0]
            dj = 2 * dd * Rg[r, 0] + dd * dd * Gb[0, 0]
            if guarded:
                dj = np.where(v * uw[r, 0] >= thr[r], dj, np.inf)
            assert dj[ci[r]] <= dj.min() + 1e-12 * abs(dj.min()) + 1e-18
    out, dq1, sw = rc.refine(f, raw, w.astype(np.float32), g, max_sweeps=3, tol=0.0, g_report=g, gain_guard=True)
    js = [sw[0]["J_before"]] + [s["J_after"] for s in sw]
    assert all(b <= a for a, b in zip(js, js[1:])) and js[-1] < js[0]
    assert sw[-1]["min_row_ogain_change"] >= -1e-12
    rc.validate(f, out, dq1)
    m = rc.fixed_bits_mask(f, raw.shape[1])
    np.testing.assert_array_equal(out & m, raw & m)
    a = rc.ldlq_start(f, raw, w.astype(np.float32), g)
    d = rc.ldlq_start(f, raw, w.astype(np.float32), np.diag(np.diag(g)))
    assert _j(f, a, w, g) < 0.9 * _j(f, d, w, g)
    with pytest.raises(NotImplementedError):
        rc._sub_len(f)
    with pytest.raises(ValueError):
        rc.set_group(f, raw.copy(), np.array([0]), 3, np.array([4]), np.zeros((1, 1), bool))


def test_q20_guard_floor_rounding_sol_point5():
    """Sol 2026-12-04 point 5: d = 1, levels (-1, 2, 2, 0, ...), target (2, 1, 0, ...), H = I except H00 = .15,
    H11 = .3, H12 = H21 = .25. After weight 0 moves to 2, weight 1 at -1 spends exactly the gained numerator and is
    the best move (dJ -2.1); the floor's rounding must not reject it."""
    f = rc.FMTS[Q.Q2_0]
    raw = np.zeros((1, f.bsize), dtype=np.uint8)
    raw[0, :2] = np.array([1.0], dtype=np.float16).view(np.uint8)
    lv = np.zeros(64, dtype=np.int64)
    lv[:4] = [-1, 2, 2, 0]
    for gi in range(64):
        rc.set_group(f, raw, np.array([0]), gi, np.array([lv[gi] + 1]), np.zeros((1, 1), bool))
    w = np.zeros((1, 64), dtype=np.float32)
    w[0, :2] = [2, 1]
    h = np.eye(64)
    h[0, 0], h[1, 1], h[1, 2], h[2, 1] = 0.15, 0.3, 0.25, 0.25
    out, dq1, sw = rc.refine(f, raw, w, h, max_sweeps=1, tol=0.0, gain_guard=True, ridge_rel=0.0)
    assert dq1[0, 0] == 2 and dq1[0, 1] == -1


def test_load_gram_sums_directories(tmp_path, monkeypatch):
    """Several capture directories joined by "," load as their token-weighted sum (p-mix, plan v3 G3)."""
    rng = np.random.default_rng(3)
    monkeypatch.setattr(rc.ge, "N_EXP", 2)
    gs, cs = [], []
    for k in range(2):
        d = tmp_path / f"g{k}"
        d.mkdir()
        g = rng.standard_normal((2, 3, 3)).astype(np.float32)
        c = np.array([5 + k, 7 * k], dtype=np.int64)
        g.tofile(d / "blk.7.ffn_gate_up_exps.weight.gram.f32")
        c.tofile(d / "blk.7.ffn_gate_up_exps.weight.gram.counts.i64")
        gs.append(g)
        cs.append(c)
    monkeypatch.setattr(rc.ge, "GRAMS", f"{tmp_path / 'g0'},{tmp_path / 'g1'}")
    u, counts = rc.load_gram(7, "gate_up")
    for e in range(2):
        np.testing.assert_allclose(np.asarray(u[e]), gs[0][e] + gs[1][e], rtol=1e-6)
    np.testing.assert_array_equal(counts, cs[0] + cs[1])
    monkeypatch.setattr(rc.ge, "GRAMS", str(tmp_path / "g0"))
    u1, c1 = rc.load_gram(7, "gate_up")
    np.testing.assert_array_equal(np.asarray(u1[1]), gs[0][1])
    np.testing.assert_array_equal(c1, cs[0])


# (amendment 35) Unsloth-style per-expert .scale: the refiner's target is W / scale[e], so scale * decode(codes)
# must approximate W itself. Checks the fold's direction on UD-IQ2_XXS's real tensors and that _one applies it.
def test_scale_fold_matches_bf16_target():
    ud, bf = ROOT / "models/UD-IQ2_XXS.gguf", ROOT / "models/Inkling-2-Mini-BF16.gguf"
    if not (ud.exists() and bf.exists()):
        pytest.skip("UD-IQ2_XXS or BF16 missing")
    q = {t.name: t for t in gguf.GGUFReader(ud).tensors}
    b = {t.name: t for t in gguf.GGUFReader(bf).tensors}
    n = "blk.7.ffn_gate_up_exps.weight"
    s = float(np.asarray(q["blk.7.ffn_gate_up_exps.scale"].data)[3])
    dq = dequantize(np.asarray(q[n].data[3]), q[n].tensor_type).astype(np.float64).reshape(2304, -1)
    w = rc.deq_bf16(b[n], 3).astype(np.float64)
    rel = lambda a: np.linalg.norm(a - w) / np.linalg.norm(w)
    assert rel(s * dq) < 0.6          # IQ2_XXS at ~2 bits: far from exact, but the right magnitude
    assert rel(dq) > 100              # without the scale the codes sit about 1/s too large
    assert rel(s * dq) < rel(dq / s)  # and the fold is multiply, not divide
