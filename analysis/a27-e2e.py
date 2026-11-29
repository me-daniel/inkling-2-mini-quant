"""Amendment 27, end-to-end check of the per-visit Gram capture (pending patches 0008/0009/0011) on the real model.

    python -I analysis/a27-e2e.py POOLED_DIR VISITS_DIR WEIGHT TRACE

POOLED_DIR holds the sibling's pooled capture (<w>.gram.f32), VISITS_DIR the per-visit one (<w>.vgram.*), TRACE the
GRAM_TRACE dump of the per-visit run, all from the same chunks. The acceptance check (Astra's ruling, reviews/
2026-11-29-a27-astra-xhigh.md) reconstructs the capture from the trace without the capture's own visit logic:

- the visits directory holds exactly the requested weight;
- every execution has one marker, then exactly P calls with the same strictly increasing slots, on the marker's
  token count; the visit is taken from the slot's rank, never from a call counter;
- every token has n_ids distinct in-range experts on every visit;
- token identity across visits: each visit-q row's nearest visit-1 row (cosine) is the same token for at least half
  the tokens (chance is 1 / n_tokens); the rate is reported;
- per-visit and pair counts rebuilt from the trace equal the files exactly, pair labels 12/13/23 included;
- the visit Grams and cross Grams of four experts (the most co-routed ones) rebuilt in float64 match the files
  (max abs error over max abs value below 1e-4);
- counts of the three visits sum to the pooled counts exactly, and the visit Grams sum to the pooled Gram (1e-4);
- cross Grams are symmetric and obey |v'C v| <= sqrt(v'G_p v * v'G_q v) on 8 random vectors per expert.

Descriptive: co-routing share per pair, trace coupling, and the tied-noise ratio the Grams predict for isotropic
noise at equal weights, 1 + 2 sum tr C / sum tr G (the measured 1.14 used whole-model noise; coverage differs).
"""

import sys
from pathlib import Path

import numpy as np

pooled, visits, w, trace = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
P, PAIRS = 3, ("12", "13", "23")
ok = True


def check(cond: bool, what: str) -> None:
    global ok
    ok &= bool(cond)
    print(f"- {what}: {'yes' if cond else 'NO'}")


# --- trace
raw = trace.read_bytes()
recs, off = [], 0
while off < len(raw):
    h = np.frombuffer(raw, dtype=np.int64, count=9, offset=off)
    off += 72
    assert h[0] == 0x56475452, f"bad trace record at byte {off - 72}"
    kind, ex, slot, visit, nt, nids, ne0, ne1 = (int(v) for v in h[1:])
    r = {"kind": kind, "exec": ex, "slot": slot, "visit": visit, "nt": nt}
    if kind == 1:
        r["ids"] = np.frombuffer(raw, dtype=np.int32, count=nt * nids, offset=off).reshape(nt, nids)
        off += 4 * nt * nids
        r["x"] = np.frombuffer(raw, dtype=np.float32, count=nt * ne1 * ne0, offset=off).reshape(nt, ne1, ne0)
        off += 4 * nt * ne1 * ne0
    recs.append(r)

n0 = np.fromfile(pooled / f"{w}.gram.counts.i64", dtype=np.int64)
E = len(n0)
files = sorted(p.name for p in visits.glob("*.vgram.*"))
check(all(f.startswith(w + ".vgram.") for f in files) and len(files) == 2 * (P + len(PAIRS)),
      f"visits directory holds exactly {w} ({len(files)} files)")

execs, cur = [], None
for r in recs:
    if r["kind"] == 0:
        cur = {"id": r["exec"], "nt": r["nt"], "calls": []}
        execs.append(cur)
    else:
        assert cur is not None and r["exec"] == cur["id"], "matched call outside its execution"
        cur["calls"].append(r)
execs = [e for e in execs if e["calls"]]  # markers of graphs without the weight (none expected)
slots0 = [c["slot"] for c in execs[0]["calls"]]
check([e["id"] for e in execs] == list(range(execs[0]["id"], execs[0]["id"] + len(execs))), f"{len(execs)} executions, consecutive ids")
check(len(slots0) == P and slots0 == sorted(set(slots0)), f"first execution: {P} strictly increasing slots {slots0}")
check(all([c["slot"] for c in e["calls"]] == slots0 for e in execs), "every execution has the same slots")
check(all(c["nt"] == e["nt"] for e in execs for c in e["calls"]), "every call runs on its execution's token count")
check(all(c["visit"] == slots0.index(c["slot"]) for e in execs for c in e["calls"]), "the capture's visit equals the slot rank")
ids_ok = all(((c["ids"] >= 0) & (c["ids"] < E)).all() and all(len(set(row)) == len(row) for row in c["ids"].tolist())
             for e in execs for c in e["calls"])
check(ids_ok, "every token has distinct in-range experts on every visit")

rates = []
with np.errstate(all="ignore"):  # numpy's Accelerate matmul raises spurious FP warnings on macOS
    for e in execs:
        x1 = e["calls"][0]["x"][:, 0, :].astype(np.float64)
        x1 /= np.linalg.norm(x1, axis=1, keepdims=True) + 1e-30
        for q in (1, 2):
            xq = e["calls"][q]["x"][:, 0, :].astype(np.float64)
            xq /= np.linalg.norm(xq, axis=1, keepdims=True) + 1e-30
            rates.append(float(np.mean(np.argmax(xq @ x1.T, axis=1) == np.arange(len(xq)))))
check(min(rates) >= 0.5, f"token identity: nearest visit-1 row is the same token for {min(rates):.1%}-{max(rates):.1%} "
      f"of tokens (chance {1 / execs[0]['nt']:.2%})")

# counts rebuilt from the trace, visits from the slot rank
ng = np.zeros((P, E), dtype=np.int64)
nc = {pq: np.zeros(E, dtype=np.int64) for pq in PAIRS}
co = {pq: [] for pq in PAIRS}  # (exec index, token, slot on p, slot on q, expert)
for ei, e in enumerate(execs):
    by = {slots0.index(c["slot"]): c for c in e["calls"]}
    for p in range(P):
        np.add.at(ng[p], by[p]["ids"].ravel(), 1)
    for pq in PAIRS:
        a, b = int(pq[0]) - 1, int(pq[1]) - 1
        ia, ib = by[a]["ids"], by[b]["ids"]
        for t in range(len(ia)):
            for ka, ex in enumerate(ia[t].tolist()):
                kb = np.nonzero(ib[t] == ex)[0]
                if len(kb):
                    nc[pq][ex] += 1
                    co[pq].append((ei, t, ka, int(kb[0]), ex))
nv = [np.fromfile(visits / f"{w}.vgram.p{p}.counts.i64", dtype=np.int64) for p in (1, 2, 3)]
nx = {pq: np.fromfile(visits / f"{w}.vgram.x{pq}.counts.i64", dtype=np.int64) for pq in PAIRS}
check(all(np.array_equal(ng[p], nv[p]) for p in range(P)), "per-visit counts rebuilt from the trace equal the files")
check(all(np.array_equal(nc[pq], nx[pq]) for pq in PAIRS), "pair counts rebuilt from the trace equal the files (labels 12, 13, 23)")
check(np.array_equal(sum(nv), n0), "counts of the three visits sum to the pooled counts")

d = int(round((Path(pooled / f"{w}.gram.f32").stat().st_size / 4 / E) ** 0.5))
mm = lambda p: np.memmap(p, dtype=np.float32, mode="r", shape=(E, d, d))  # noqa: E731
G0 = mm(pooled / f"{w}.gram.f32")
G = [mm(visits / f"{w}.vgram.p{p}.f32") for p in (1, 2, 3)]
C = {pq: mm(visits / f"{w}.vgram.x{pq}.f32") for pq in PAIRS}
iu = np.triu_indices(d)
rel = lambda a, b: float(np.max(np.abs(a - b)) / (np.max(np.abs(b)) + 1e-30))  # noqa: E731

# float64 reconstruction for the four most co-routed experts
top = [int(v) for v in np.argsort(-(nc["12"] + nc["13"] + nc["23"]))[:4]]
worst = 0.0
for ex in top:
    for p in range(P):
        rows = [c["x"][t, k % c["x"].shape[1]] for e in execs for c in e["calls"] if slots0.index(c["slot"]) == p
                for t, k in zip(*np.nonzero(c["ids"] == ex))]
        X = np.array(rows, dtype=np.float64).reshape(-1, d)
        worst = max(worst, rel(G[p][ex].astype(np.float64)[iu], (X.T @ X)[iu]))
    for pq in PAIRS:
        a, b = int(pq[0]) - 1, int(pq[1]) - 1
        M = np.zeros((d, d))
        for ei, t, ka, kb, e2 in co[pq]:
            if e2 != ex:
                continue
            ca = next(c for c in execs[ei]["calls"] if slots0.index(c["slot"]) == a)
            cb = next(c for c in execs[ei]["calls"] if slots0.index(c["slot"]) == b)
            xa = ca["x"][t, ka % ca["x"].shape[1]].astype(np.float64)
            xb = cb["x"][t, kb % cb["x"].shape[1]].astype(np.float64)
            M += 0.5 * (np.outer(xa, xb) + np.outer(xb, xa))
        worst = max(worst, rel(C[pq][ex].astype(np.float64), M))
check(worst < 1e-4, f"visit and cross Grams of experts {top} rebuilt in float64 match the files (max rel error {worst:.2e})")

# pooled sums, symmetry, Cauchy-Schwarz on random vectors, descriptive coupling
rng = np.random.default_rng(0)
worst_sum = worst_sym = 0.0
cs_ok, coup, trG, trC = True, {pq: [] for pq in PAIRS}, 0.0, 0.0
for e in range(E):
    if n0[e] == 0:
        continue
    Gs = [G[p][e].astype(np.float64) for p in range(P)]
    worst_sum = max(worst_sum, rel(sum(g[iu] for g in Gs), G0[e].astype(np.float64)[iu]))
    Gf = [np.triu(g) + np.triu(g, 1).T for g in Gs]  # the valid upper triangle, mirrored
    tr = [float(np.trace(g)) for g in Gf]
    trG += sum(tr)
    V = rng.standard_normal((d, 8))
    for pq in PAIRS:
        ce = C[pq][e].astype(np.float64)
        worst_sym = max(worst_sym, float(np.max(np.abs(ce - ce.T)) / (np.max(np.abs(ce)) + 1e-30)))
        a, b = int(pq[0]) - 1, int(pq[1]) - 1
        qc = np.einsum("ij,ik,kj->j", V, ce, V)
        qa, qb = np.einsum("ij,ik,kj->j", V, Gf[a], V), np.einsum("ij,ik,kj->j", V, Gf[b], V)
        cs_ok &= bool(np.all(np.abs(qc) <= np.sqrt(qa * qb) * (1 + 1e-5) + 1e-12))
        trC += float(np.trace(ce))
        if tr[a] * tr[b] > 0:
            coup[pq].append(np.trace(ce) / (tr[a] * tr[b]) ** 0.5)
check(worst_sum < 1e-4, f"visit Grams sum to the pooled Gram (max rel error {worst_sum:.2e})")
check(worst_sym < 1e-6, f"cross Grams symmetric (max rel asymmetry {worst_sym:.2e})")
check(cs_ok, "Cauchy-Schwarz on 8 random vectors per expert and pair")

print(f"\nweight {w}: {E} experts, width {d}, pooled rows {int(n0.sum()):,}, {len(execs)} executions of {execs[0]['nt']} tokens")
for pq in PAIRS:
    share = nx[pq].sum() / max(1, min(nv[int(pq[0]) - 1].sum(), nv[int(pq[1]) - 1].sum()))
    print(f"- visits {pq[0]} and {pq[1]}: {share:.1%} of rows meet the same expert on both (uniform random routing: "
          f"{execs[0]['calls'][0]['ids'].shape[1] / E:.1%}); trace coupling median {np.median(coup[pq]):.3f}")
print(f"- predicted tied-noise ratio at equal weights, isotropic noise: 1 + 2 sum tr C / sum tr G = {1 + 2 * trC / trG:.3f} "
      "(descriptive; measured 1.14 [1.12, 1.16] used whole-model noise on all loop layers)")
print("e2e check:", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
