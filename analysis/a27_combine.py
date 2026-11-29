"""Amendment 27 (note 1): the visit-weighted Gram per expert from a per-visit capture, in the pooled-Gram format that
scripts/refine-codes.py reads (upper triangle valid, strict lower triangle zero, float32; counts int64).

For expert e with visit inputs z_tp (zero when token t is not routed to e on visit p) and weights a_p,

    M = sum_t s_t s_t^T,  s_t = sum_p a_p z_tp  =  sum_p a_p^2 G_p + 2 sum_{p<q} a_p a_q C_pq

where G_p is stored as its upper triangle and C_pq is the stored symmetrised cross Gram (x_p x_q^T + x_q x_p^T) / 2,
so the full cross sum over p != q is 2 C_pq. Arms (CHANGELOG amendment 27 note 1): C uses a = (1, 1, 1) with cross
terms; the control A' is the same weights without them (the pooled Gram). Accumulates in float64.

    python -I analysis/a27_combine.py VISITS_DIR LAYER OUT_C OUT_A [EXPERTS,WIDTH]   (default 128,2304)

writes OUT_C/blk.L.ffn_gate_up_exps.weight.gram.{f32,counts.i64} and the same in OUT_A, plus OUT_C/blk.L.diag.json
(trace ratio 1 + 2 sum tr C / sum tr G, the descriptive prediction for isotropic noise at equal weights, and the
smallest eigenvalue of M relative to the largest per expert), then OUT_C/blk.L.done. Stops on a missing or wrongly
sized input, a non-finite Gram, an expert with rows but no positive eigenvalue, an eigenvalue below -1e-6 of the
largest (M is PSD in exact arithmetic), or an expert without rows but a nonzero Gram.
"""

import json
import sys
from pathlib import Path

import numpy as np

P = 3
PAIRS = ((0, 1), (0, 2), (1, 2))


def full(upper: np.ndarray) -> np.ndarray:
    """A symmetric matrix from its valid upper triangle (the lower one is ignored)."""
    u = np.triu(upper)
    return u + np.triu(u, 1).T


def combine_expert(G: list[np.ndarray], C: dict[tuple[int, int], np.ndarray], a=(1.0, 1.0, 1.0), cross: bool = True) -> np.ndarray:
    """M for one expert, full symmetric float64. G: P upper-triangle visit Grams; C: symmetric cross Grams by pair."""
    M = sum(a[p] ** 2 * full(np.asarray(G[p], dtype=np.float64)) for p in range(P))
    if cross:
        for (p, q) in PAIRS:
            M = M + 2.0 * a[p] * a[q] * np.asarray(C[(p, q)], dtype=np.float64)
    return M


def main() -> None:
    vis, layer, out_c, out_a = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    E, d = (int(v) for v in (sys.argv[5] if len(sys.argv) > 5 else "128,2304").split(","))
    w = f"blk.{layer}.ffn_gate_up_exps.weight"
    names = [f"{w}.vgram.p{p + 1}" for p in range(P)] + [f"{w}.vgram.x{p + 1}{q + 1}" for p, q in PAIRS]
    for n in names:  # exact sizes before anything is read or written
        for ext, size in ((".f32", E * d * d * 4), (".counts.i64", E * 8)):
            f = vis / (n + ext)
            if not f.exists() or f.stat().st_size != size:
                sys.exit(f"STOP: {f} missing or not {size} bytes")
    ng = [np.fromfile(vis / f"{w}.vgram.p{p + 1}.counts.i64", dtype=np.int64) for p in range(P)]
    npair = {pq: np.fromfile(vis / f"{w}.vgram.x{pq[0] + 1}{pq[1] + 1}.counts.i64", dtype=np.int64) for pq in PAIRS}
    mm = lambda p: np.memmap(p, dtype=np.float32, mode="r", shape=(E, d, d))  # noqa: E731
    G = [mm(vis / f"{w}.vgram.p{p + 1}.f32") for p in range(P)]
    C = {pq: mm(vis / f"{w}.vgram.x{pq[0] + 1}{pq[1] + 1}.f32") for pq in PAIRS}
    # both arms keep the pooled counts, so the refiner's --min-tokens gate refines the same experts in C and A' (and as
    # in v2c); M_C has rank at most the distinct tokens, bounded below by inclusion-exclusion, reported in the diag
    counts = sum(ng)
    distinct_lo = counts - sum(npair.values())
    out_c.mkdir(parents=True, exist_ok=True)
    out_a.mkdir(parents=True, exist_ok=True)
    oc = np.memmap(out_c / f"{w}.gram.f32.part", dtype=np.float32, mode="w+", shape=(E, d, d))
    oa = np.memmap(out_a / f"{w}.gram.f32.part", dtype=np.float32, mode="w+", shape=(E, d, d))
    trG = trC = 0.0
    eig = []
    for e in range(E):
        Ge = [np.asarray(g[e]) for g in G]
        Ce = {pq: np.asarray(c[e]) for pq, c in C.items()}
        Mc = combine_expert(Ge, Ce)
        Ma = combine_expert(Ge, Ce, cross=False)
        if not (np.isfinite(Mc).all() and np.isfinite(Ma).all()):
            sys.exit(f"STOP: layer {layer} expert {e}: non-finite Gram")
        oc[e] = np.triu(Mc).astype(np.float32)
        oa[e] = np.triu(Ma).astype(np.float32)
        trG += float(np.trace(Ma))
        trC += sum(float(np.trace(np.asarray(c, dtype=np.float64))) for c in Ce.values())
        if counts[e] > 0:
            ev = np.linalg.eigvalsh(Mc)
            if not ev[-1] > 0:
                sys.exit(f"STOP: layer {layer} expert {e}: {int(counts[e])} rows but largest eigenvalue {ev[-1]:.4g}")
            if ev[0] < -1e-6 * ev[-1]:
                sys.exit(f"STOP: layer {layer} expert {e}: M has eigenvalue {ev[0]:.4g} against largest {ev[-1]:.4g}")
            eig.append(float(ev[0] / ev[-1]))
        elif np.any(Mc) or np.any(Ma):
            sys.exit(f"STOP: layer {layer} expert {e}: no rows but a nonzero Gram")
    oc.flush(); oa.flush()
    del oc, oa
    diag = {"layer": layer, "experts": E, "width": d, "rows": int(counts.sum()),
            "pair_rows": {f"{p + 1}{q + 1}": int(npair[(p, q)].sum()) for p, q in PAIRS},
            "experts_gated_in": int(np.sum(counts >= d)),
            "experts_gated_in_with_distinct_lower_bound_below_width": int(np.sum((counts >= d) & (distinct_lo < d))),
            "trace_ratio": 1 + 2 * trC / trG, "min_rel_eig": min(eig) if eig else None}
    for o in (out_c, out_a):
        counts.tofile(o / f"{w}.gram.counts.i64")
        (o / f"{w}.gram.f32.part").rename(o / f"{w}.gram.f32")
    (out_c / f"blk.{layer}.diag.json").write_text(json.dumps(diag, indent=1) + "\n", encoding="utf-8")
    (out_c / f"blk.{layer}.done").touch()  # last: a layer counts as combined only with both arms, counts and diag
    print(json.dumps(diag))


if __name__ == "__main__":
    main()
