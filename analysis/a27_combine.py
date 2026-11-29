"""Amendment 27 (note 1): the visit-weighted Gram per expert from a per-visit capture, in the pooled-Gram format that
scripts/refine-codes.py reads (upper triangle valid, strict lower triangle zero, float32; counts int64).

For expert e with visit inputs z_tp (zero when token t is not routed to e on visit p) and weights a_p,

    M = sum_t s_t s_t^T,  s_t = sum_p a_p z_tp  =  sum_p a_p^2 G_p + 2 sum_{p<q} a_p a_q C_pq

where G_p is stored as its upper triangle and C_pq is the stored symmetrised cross Gram (x_p x_q^T + x_q x_p^T) / 2,
so the full cross sum over p != q is 2 C_pq. Arms (CHANGELOG amendment 27 note 1): C uses a = (1, 1, 1) with cross
terms; the control A' is the same weights without them (the pooled Gram). Accumulates in float64.

    python -I analysis/a27_combine.py VISITS_DIR LAYER OUT_C OUT_A

writes OUT_C/blk.L.ffn_gate_up_exps.weight.gram.{f32,counts.i64} and the same in OUT_A, plus OUT_C/blk.L.diag.json
(trace ratio 1 + 2 sum tr C / sum tr G, the descriptive prediction for isotropic noise at equal weights, and the
smallest eigenvalue of M relative to the largest per expert). Stops if an expert's M has an eigenvalue below
-1e-6 of its largest, since M is PSD in exact arithmetic.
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
    w = f"blk.{layer}.ffn_gate_up_exps.weight"
    ng = [np.fromfile(vis / f"{w}.vgram.p{p + 1}.counts.i64", dtype=np.int64) for p in range(P)]
    E = len(ng[0])
    d = int(round((Path(vis / f"{w}.vgram.p1.f32").stat().st_size / 4 / E) ** 0.5))
    mm = lambda p: np.memmap(p, dtype=np.float32, mode="r", shape=(E, d, d))  # noqa: E731
    G = [mm(vis / f"{w}.vgram.p{p + 1}.f32") for p in range(P)]
    C = {pq: mm(vis / f"{w}.vgram.x{pq[0] + 1}{pq[1] + 1}.f32") for pq in PAIRS}
    counts = sum(ng)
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
        oc[e] = np.triu(Mc).astype(np.float32)
        oa[e] = np.triu(Ma).astype(np.float32)
        trG += float(np.trace(Ma))
        trC += sum(float(np.trace(np.asarray(c, dtype=np.float64))) for c in Ce.values())
        if counts[e] > 0:
            ev = np.linalg.eigvalsh(Mc)
            eig.append(float(ev[0] / ev[-1]) if ev[-1] > 0 else 0.0)
            if ev[-1] > 0 and ev[0] < -1e-6 * ev[-1]:
                sys.exit(f"STOP: layer {layer} expert {e}: M has eigenvalue {ev[0]:.4g} against largest {ev[-1]:.4g}")
    oc.flush(); oa.flush()
    del oc, oa
    for o in (out_c, out_a):
        counts.tofile(o / f"{w}.gram.counts.i64")
        (o / f"{w}.gram.f32.part").rename(o / f"{w}.gram.f32")
    diag = {"layer": layer, "experts": E, "width": d, "rows": int(counts.sum()),
            "pair_rows": {f"{p + 1}{q + 1}": int(np.fromfile(vis / f"{w}.vgram.x{p + 1}{q + 1}.counts.i64", dtype=np.int64).sum())
                          for p, q in PAIRS},
            "trace_ratio": 1 + 2 * trC / trG, "min_rel_eig": min(eig) if eig else None}
    (out_c / f"blk.{layer}.diag.json").write_text(json.dumps(diag, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(diag))


if __name__ == "__main__":
    main()
