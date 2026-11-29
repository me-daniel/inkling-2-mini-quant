"""a27_combine: the visit-weighted Gram against explicit outer products, the single-visit limit, the factor 2 on the
cross terms, and the file round trip in the refiner's format (strict lower triangle zero)."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("a27_combine", ROOT / "analysis" / "a27_combine.py")
ac = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ac)

E, D, T, K = 4, 5, 60, 2  # experts, width, tokens, routed slots per token


def capture(rng, only_visit1=False):
    """Random routing and inputs; returns per-expert z[e][t][p] (None if unrouted) and the stored files' arrays."""
    z = [[[None] * 3 for _ in range(T)] for _ in range(E)]
    for t in range(T):
        base = rng.standard_normal(D)
        for p in range(3):
            if only_visit1 and p > 0:
                continue
            for e in rng.choice(E, K, replace=False):
                z[e][t][p] = base + 0.5 * rng.standard_normal(D)
    G = np.zeros((3, E, D, D)); C = {pq: np.zeros((E, D, D)) for pq in ac.PAIRS}; ng = np.zeros((3, E), np.int64)
    nc = {pq: np.zeros(E, np.int64) for pq in ac.PAIRS}
    for e in range(E):
        for t in range(T):
            for p in range(3):
                if z[e][t][p] is not None:
                    G[p, e] += np.outer(z[e][t][p], z[e][t][p]); ng[p, e] += 1
            for p, q in ac.PAIRS:
                x, y = z[e][t][p], z[e][t][q]
                if x is not None and y is not None:
                    C[(p, q)][e] += 0.5 * (np.outer(x, y) + np.outer(y, x)); nc[(p, q)][e] += 1
    return z, np.triu(G), C, ng, nc


def explicit(z, e, a):
    M = np.zeros((D, D))
    for t in range(T):
        s = sum(a[p] * z[e][t][p] for p in range(3) if z[e][t][p] is not None) if any(v is not None for v in z[e][t]) else None
        if s is not None:
            M += np.outer(s, s)
    return M


def test_matches_explicit_outer_products_for_any_weights():
    z, G, C, _, _ = capture(np.random.default_rng(0))
    for a in [(1.0, 1.0, 1.0), (0.7, -1.3, 2.0)]:
        for e in range(E):
            M = ac.combine_expert([G[p, e] for p in range(3)], {pq: C[pq][e] for pq in ac.PAIRS}, a)
            assert np.allclose(M, explicit(z, e, a), rtol=1e-10, atol=1e-10)
            assert np.linalg.eigvalsh(M)[0] > -1e-9


def test_single_visit_limit_and_no_cross_is_pooled():
    z, G, C, _, _ = capture(np.random.default_rng(1))
    for e in range(E):
        Gs, Cs = [G[p, e] for p in range(3)], {pq: C[pq][e] for pq in ac.PAIRS}
        assert np.allclose(ac.combine_expert(Gs, Cs, (1.0, 0.0, 0.0)), ac.full(G[0, e]))
        assert np.allclose(ac.combine_expert(Gs, Cs, cross=False), sum(ac.full(G[p, e]) for p in range(3)))


def test_factor_two_on_cross_terms_matters():
    z, G, C, _, _ = capture(np.random.default_rng(2))
    e = 0
    half = sum(ac.full(G[p, e]) for p in range(3)) + sum(C[pq][e] for pq in ac.PAIRS)  # the dropped-factor bug
    assert not np.allclose(half, explicit(z, e, (1, 1, 1)))


def test_cli_round_trip(tmp_path):
    z, G, C, ng, nc = capture(np.random.default_rng(3))
    w = "blk.6.ffn_gate_up_exps.weight"
    vis = tmp_path / "vis"; vis.mkdir()
    for p in range(3):
        G[p].astype(np.float32).tofile(vis / f"{w}.vgram.p{p + 1}.f32"); ng[p].tofile(vis / f"{w}.vgram.p{p + 1}.counts.i64")
    for p, q in ac.PAIRS:
        C[(p, q)].astype(np.float32).tofile(vis / f"{w}.vgram.x{p + 1}{q + 1}.f32")
        nc[(p, q)].tofile(vis / f"{w}.vgram.x{p + 1}{q + 1}.counts.i64")
    oc, oa = tmp_path / "C", tmp_path / "A"
    subprocess.run([sys.executable, "-I", str(ROOT / "analysis" / "a27_combine.py"), str(vis), "6", str(oc), str(oa), f"{E},{D}"],
                   check=True, capture_output=True)
    assert (oc / "blk.6.done").exists()
    for o, a, cross in ((oc, (1, 1, 1), True), (oa, (1, 1, 1), False)):
        M = np.fromfile(o / f"{w}.gram.f32", dtype=np.float32).reshape(E, D, D)
        assert np.array_equal(np.fromfile(o / f"{w}.gram.counts.i64", dtype=np.int64), ng.sum(0))
        for e in range(E):
            assert np.all(np.tril(M[e], -1) == 0)
            ref = explicit(z, e, a) if cross else sum(ac.full(G[p, e]) for p in range(3))
            assert np.allclose(ac.full(M[e]), ref, rtol=1e-5, atol=1e-4)
    diag = json.loads((oc / "blk.6.diag.json").read_text())
    trG = sum(np.trace(G[p, e]) for p in range(3) for e in range(E))
    trC = sum(np.trace(C[pq][e]) for pq in ac.PAIRS for e in range(E))
    assert abs(diag["trace_ratio"] - (1 + 2 * trC / trG)) < 1e-6


def write_capture(vis, G, C, ng, nc, w="blk.6.ffn_gate_up_exps.weight"):
    vis.mkdir()
    for p in range(3):
        G[p].astype(np.float32).tofile(vis / f"{w}.vgram.p{p + 1}.f32"); ng[p].tofile(vis / f"{w}.vgram.p{p + 1}.counts.i64")
    for p, q in ac.PAIRS:
        C[(p, q)].astype(np.float32).tofile(vis / f"{w}.vgram.x{p + 1}{q + 1}.f32")
        nc[(p, q)].tofile(vis / f"{w}.vgram.x{p + 1}{q + 1}.counts.i64")


def run(vis, tmp_path):
    return subprocess.run([sys.executable, "-I", str(ROOT / "analysis" / "a27_combine.py"), str(vis), "6", str(tmp_path / "C"),
                           str(tmp_path / "A"), f"{E},{D}"], capture_output=True, text=True)


def test_truncated_counts_stop_before_writing(tmp_path):
    z, G, C, ng, nc = capture(np.random.default_rng(4))
    vis = tmp_path / "vis"
    write_capture(vis, G, C, ng, nc)
    (vis / "blk.6.ffn_gate_up_exps.weight.vgram.p2.counts.i64").write_bytes(ng[1][:1].tobytes())
    r = run(vis, tmp_path)
    assert r.returncode != 0 and "STOP" in r.stderr and not (tmp_path / "C" / "blk.6.done").exists()


def test_negative_definite_and_rows_without_gram_stop(tmp_path):
    z, G, C, ng, nc = capture(np.random.default_rng(5))
    G1 = G.copy(); G1[:, 0] = -np.abs(G1[:, 0]) * 0 - np.eye(D)  # expert 0: every visit Gram -I, cross terms zeroed
    C1 = {pq: c.copy() for pq, c in C.items()}
    for c in C1.values():
        c[0] = 0
    write_capture(tmp_path / "vis", G1, C1, ng, nc)
    r = run(tmp_path / "vis", tmp_path)
    assert r.returncode != 0 and "largest eigenvalue" in r.stderr
    G2 = G.copy(); G2[:, 1] = 0
    C2 = {pq: c.copy() for pq, c in C.items()}
    for c in C2.values():
        c[1] = 0
    (tmp_path / "v2").mkdir(); (tmp_path / "o2").mkdir()
    write_capture(tmp_path / "v2" / "vis", G2, C2, ng, nc)
    r = run(tmp_path / "v2" / "vis", tmp_path / "o2")
    assert r.returncode != 0 and "largest eigenvalue" in r.stderr  # rows but an all-zero Gram


def test_w_arm_matches_weighted_outer_products(tmp_path):
    z, G, C, ng, nc = capture(np.random.default_rng(6))
    write_capture(tmp_path / "vis", G, C, ng, nc)
    w = "blk.6.ffn_gate_up_exps.weight"
    subprocess.run([sys.executable, "-I", str(ROOT / "analysis" / "a27_combine.py"), str(tmp_path / "vis"), "6", str(tmp_path / "C"),
                    str(tmp_path / "A"), f"{E},{D}", "--w", str(tmp_path / "W")], check=True, capture_output=True)
    M = np.fromfile(tmp_path / "W" / f"{w}.gram.f32", dtype=np.float32).reshape(E, D, D)
    assert np.array_equal(np.fromfile(tmp_path / "W" / f"{w}.gram.counts.i64", dtype=np.int64), ng.sum(0))
    for e in range(E):
        assert np.allclose(ac.full(M[e]), explicit(z, e, ac.A_W), rtol=1e-5, atol=1e-4)
        assert not np.allclose(ac.full(M[e]), explicit(z, e, (1, 1, 1)), rtol=1e-3)
