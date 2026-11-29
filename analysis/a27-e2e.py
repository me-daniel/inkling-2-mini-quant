"""Amendment 27, end-to-end check of the per-visit Gram capture (pending patches 0008/0009) on the real model.

    python -I analysis/a27-e2e.py POOLED_DIR VISITS_DIR WEIGHT

POOLED_DIR holds the sibling's pooled capture (<w>.gram.f32), VISITS_DIR the per-visit one (<w>.vgram.*), both from
the same chunks. Checks, per expert: counts of the three visits sum to the pooled counts; the three visit Grams sum to
the pooled Gram (upper triangle, relative max error); the cross-visit Grams are symmetric and obey
|tr C_pq| <= sqrt(tr G_p tr G_q). Reports the share of routed (token, slot) rows that meet the same expert on both
visits and the trace coupling tr C_pq / sqrt(tr G_p tr G_q), descriptive.
"""

import sys
from pathlib import Path

import numpy as np

pooled, visits, w = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
n0 = np.fromfile(pooled / f"{w}.gram.counts.i64", dtype=np.int64)
E = len(n0)
nv = [np.fromfile(visits / f"{w}.vgram.p{p}.counts.i64", dtype=np.int64) for p in (1, 2, 3)]
nx = {pq: np.fromfile(visits / f"{w}.vgram.x{pq}.counts.i64", dtype=np.int64) for pq in ("12", "13", "23")}
d = int(round((Path(pooled / f"{w}.gram.f32").stat().st_size / 4 / E) ** 0.5))
mm = lambda p: np.memmap(p, dtype=np.float32, mode="r", shape=(E, d, d))  # noqa: E731
G0 = mm(pooled / f"{w}.gram.f32")
G = [mm(visits / f"{w}.vgram.p{p}.f32") for p in (1, 2, 3)]
C = {pq: mm(visits / f"{w}.vgram.x{pq}.f32") for pq in nx}
iu = np.triu_indices(d)
ok = True
counts_ok = bool(np.array_equal(sum(nv), n0))
ok &= counts_ok
worst_sum, worst_sym, cs_ok, coup = 0.0, 0.0, True, {pq: [] for pq in nx}
for e in range(E):
    if n0[e] == 0:
        continue
    s = sum(g[e].astype(np.float64)[iu] for g in G)
    ref = G0[e].astype(np.float64)[iu]
    worst_sum = max(worst_sum, float(np.max(np.abs(s - ref)) / (np.max(np.abs(ref)) + 1e-30)))
    tr = [float(np.trace(g[e].astype(np.float64))) for g in G]
    for pq, c in C.items():
        ce = c[e].astype(np.float64)
        worst_sym = max(worst_sym, float(np.max(np.abs(ce - ce.T)) / (np.max(np.abs(ce)) + 1e-30)))
        p, q = int(pq[0]) - 1, int(pq[1]) - 1
        bound = (tr[p] * tr[q]) ** 0.5
        cs_ok &= abs(np.trace(ce)) <= bound * (1 + 1e-5)
        if bound > 0:
            coup[pq].append(np.trace(ce) / bound)
ok &= worst_sum < 1e-4 and worst_sym < 1e-6 and cs_ok
print(f"weight {w}: {E} experts, width {d}, pooled rows {int(n0.sum()):,}")
print(f"- counts: sum of visits equals pooled: {'yes' if counts_ok else 'NO'}")
print(f"- Grams: max relative error of sum of visits against pooled {worst_sum:.2e} (bound 1e-4)")
print(f"- cross-visit symmetric: max relative asymmetry {worst_sym:.2e}; Cauchy-Schwarz holds: {'yes' if cs_ok else 'NO'}")
for pq in nx:
    share = nx[pq].sum() / max(1, min(nv[int(pq[0]) - 1].sum(), nv[int(pq[1]) - 1].sum()))
    print(f"- visits {pq[0]} and {pq[1]}: {share:.1%} of rows meet the same expert on both; trace coupling median "
          f"{np.median(coup[pq]):.3f} (descriptive)")
print("e2e check:", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
