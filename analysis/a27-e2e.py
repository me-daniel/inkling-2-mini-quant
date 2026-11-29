"""Amendment 27, end-to-end acceptance check of the per-visit Gram capture (pending patches 0008/0009/0011).

    python -I analysis/a27-e2e.py POOLED_DIR VISITS_DIR WEIGHT TRACE EXPECT

POOLED_DIR holds the sibling's pooled capture (<w>.gram.f32), VISITS_DIR the per-visit one (<w>.vgram.*), TRACE the
GRAM_TRACE dump of the per-visit run, all from the same chunks. EXPECT pins the run: experts,width,top-k,tokens,slots,
e.g. 128,2304,8,4096,6:24:36. The check (Astra's ruling, reviews/2026-11-29-a27-astra-xhigh.md, hardened after Sol's
review of 0011, reviews/2026-11-29-a27-sol-0011.md) rebuilds the capture from the trace without the capture's own
visit logic:

- the visits directory holds exactly the requested weight, every file at its exact byte size;
- the trace parses to the end; every execution marker is followed by exactly P calls with the expected slots, on
  the marker's token count; ids are consecutive; the tokens over all executions equal the expected total; the visit
  is the slot's rank, never a call counter, and the capture's own visit agrees;
- every token has top-k distinct in-range experts on every visit;
- token identity across visits: each visit-q row's nearest visit-1 row (cosine) is the same token for at least half
  the tokens (chance 1 / n_tokens). Diagnostic strength only: the callback sees no token positions, so row order
  within an execution rests on the graph (no token gather inside the loop core);
- per-visit and pair counts rebuilt from the trace equal the files exactly (pair labels 12/13/23 included), and sum
  to the pooled counts and the expected route totals;
- every expert's visit Grams and cross Grams rebuilt in float64 match the files (max abs error over max abs value
  below 1e-4, finite), and experts with no routes have all-zero blocks;
- the visit Grams sum to the pooled Gram (1e-4); cross Grams are symmetric and obey |v'C v| <= sqrt(v'G_p v v'G_q v)
  on 8 random vectors per expert.

Descriptive: co-routing share per pair, trace coupling, and the tied-noise ratio the Grams predict for isotropic
noise at equal weights, 1 + 2 sum tr C / sum tr G (the measured 1.14 used whole-model noise; coverage differs).
"""

import math
import sys
from pathlib import Path

import numpy as np

pooled, visits, w, trace = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
xE, xD, xK, xT, xS = sys.argv[5].split(",")
xE, xD, xK, xT, xS = int(xE), int(xD), int(xK), int(xT), [int(v) for v in xS.split(":")]
P, PAIRS = 3, ("12", "13", "23")
PI = {pq: (int(pq[0]) - 1, int(pq[1]) - 1) for pq in PAIRS}
ok = True


def check(cond, what: str) -> None:
    global ok
    ok &= bool(cond)
    print(f"- {what}: {'yes' if cond else 'NO'}")


def rel(a: np.ndarray, b: np.ndarray) -> float:
    """max |a - b| / max |b|; inf unless both are finite."""
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return math.inf
    return float(np.max(np.abs(a - b)) / (np.max(np.abs(b)) + 1e-30))


# --- files
E, d = xE, xD
sizes = {f"{w}.vgram.p{p}.f32": E * d * d * 4 for p in (1, 2, 3)} | {f"{w}.vgram.x{pq}.f32": E * d * d * 4 for pq in PAIRS} \
    | {f"{w}.vgram.p{p}.counts.i64": E * 8 for p in (1, 2, 3)} | {f"{w}.vgram.x{pq}.counts.i64": E * 8 for pq in PAIRS}
files = {p.name: p.stat().st_size for p in visits.glob("*.vgram.*")}
check(files == sizes, f"visits directory holds exactly {w}, {len(sizes)} files at their exact sizes")
check((pooled / f"{w}.gram.f32").stat().st_size == E * d * d * 4 and (pooled / f"{w}.gram.counts.i64").stat().st_size == E * 8,
      "pooled files at their exact sizes")
if not ok:
    print("e2e check: FAIL")
    sys.exit(1)

# --- trace
raw = trace.read_bytes()
recs, off, parse_ok = [], 0, True
while off < len(raw):
    if off + 72 > len(raw):
        parse_ok = False
        break
    h = np.frombuffer(raw, dtype=np.int64, count=9, offset=off)
    kind, ex, slot, visit, nt, nids, ne0, ne1 = (int(v) for v in h[1:])
    if h[0] != 0x56475452 or kind not in (0, 1):
        parse_ok = False
        break
    off += 72
    r = {"kind": kind, "exec": ex, "slot": slot, "visit": visit, "nt": nt}
    if kind == 1:
        need = 4 * nt * nids + 4 * nt * ne1 * ne0
        if off + need > len(raw) or nids != xK or ne0 != d:
            parse_ok = False
            break
        r["ids"] = np.frombuffer(raw, dtype=np.int32, count=nt * nids, offset=off).reshape(nt, nids)
        off += 4 * nt * nids
        r["x"] = np.frombuffer(raw, dtype=np.float32, count=nt * ne1 * ne0, offset=off).reshape(nt, ne1, ne0)
        off += 4 * nt * ne1 * ne0
    recs.append(r)
check(parse_ok and off == len(raw), f"trace parses to its end ({len(recs)} records, top-{xK}, width {d})")

execs, cur, order_ok = [], None, parse_ok
for r in recs:
    if r["kind"] == 0:
        cur = {"id": r["exec"], "nt": r["nt"], "calls": []}
        execs.append(cur)
    elif cur is None or r["exec"] != cur["id"]:
        order_ok = False
    else:
        cur["calls"].append(r)
check(order_ok and execs, "every matched call follows its own execution marker")
check([e["id"] for e in execs] == list(range(len(execs))), f"{len(execs)} executions with ids 0..{len(execs) - 1}")
check(all([c["slot"] for c in e["calls"]] == xS for e in execs), f"every execution has exactly the calls with slots {xS}")
check(sum(e["nt"] for e in execs) == xT, f"tokens over all executions {sum(e['nt'] for e in execs)} (expected {xT})")
check(all(c["nt"] == e["nt"] for e in execs for c in e["calls"]), "every call runs on its execution's token count")
check(all(c["visit"] == xS.index(c["slot"]) for e in execs for c in e["calls"]), "the capture's visit equals the slot rank")
if not ok:
    print("e2e check: FAIL")
    sys.exit(1)
ids_ok = all(((c["ids"] >= 0) & (c["ids"] < E)).all() and all(len(set(row)) == xK for row in c["ids"].tolist())
             for e in execs for c in e["calls"])
check(ids_ok, f"every token has {xK} distinct in-range experts on every visit")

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

# --- routes from the trace: per visit, rows and experts; per pair, matched row indices
X, EX = [], []  # per visit: all routed input rows (float32) and their experts
for p in range(P):
    xs, es = [], []
    for e in execs:
        c = e["calls"][p]
        nt, k1 = c["ids"].shape[0], c["x"].shape[1]
        slot_rows = c["x"][np.arange(nt)[:, None], np.arange(xK)[None, :] % k1]  # [nt, k, d]
        xs.append(slot_rows.reshape(-1, d)); es.append(c["ids"].reshape(-1))
    X.append(np.concatenate(xs)); EX.append(np.concatenate(es))
base = np.cumsum([0] + [e["nt"] * xK for e in execs])[:-1]  # row offset of each execution in X[p]
pair_rows = {}
for pq, (a, b) in PI.items():
    ra, rb = [], []
    for ei, e in enumerate(execs):
        ia, ib = e["calls"][a]["ids"], e["calls"][b]["ids"]
        hit = ia[:, :, None] == ib[:, None, :]  # [nt, ka, kb]
        t, ka, kb = np.nonzero(hit)
        ra.append(base[ei] + t * xK + ka); rb.append(base[ei] + t * xK + kb)
    pair_rows[pq] = (np.concatenate(ra), np.concatenate(rb))
ng = np.stack([np.bincount(EX[p], minlength=E) for p in range(P)])
nc = {pq: np.bincount(EX[PI[pq][0]][ra], minlength=E) for pq, (ra, rb) in pair_rows.items()}

n0 = np.fromfile(pooled / f"{w}.gram.counts.i64", dtype=np.int64)
nv = [np.fromfile(visits / f"{w}.vgram.p{p}.counts.i64", dtype=np.int64) for p in (1, 2, 3)]
nx = {pq: np.fromfile(visits / f"{w}.vgram.x{pq}.counts.i64", dtype=np.int64) for pq in PAIRS}
check(all(np.array_equal(ng[p], nv[p]) for p in range(P)), "per-visit counts rebuilt from the trace equal the files")
check(all(np.array_equal(nc[pq], nx[pq]) for pq in PAIRS), "pair counts rebuilt from the trace equal the files (labels 12, 13, 23)")
check(np.array_equal(sum(nv), n0), "counts of the three visits sum to the pooled counts")
check(all(int(v.sum()) == xT * xK for v in nv), f"routes per visit {[int(v.sum()) for v in nv]} (expected {xT * xK})")

mm = lambda p: np.memmap(p, dtype=np.float32, mode="r", shape=(E, d, d))  # noqa: E731
G0 = mm(pooled / f"{w}.gram.f32")
G = [mm(visits / f"{w}.vgram.p{p}.f32") for p in (1, 2, 3)]
C = {pq: mm(visits / f"{w}.vgram.x{pq}.f32") for pq in PAIRS}
iu = np.triu_indices(d)
by_e = [np.argsort(EX[p], kind="stable") for p in range(P)]
start = [np.searchsorted(EX[p][by_e[p]], np.arange(E + 1)) for p in range(P)]
pair_e = {pq: EX[PI[pq][0]][ra] for pq, (ra, rb) in pair_rows.items()}

rng = np.random.default_rng(0)
worst_rec = worst_sum = worst_sym = 0.0
zero_ok = cs_ok = True
coup, trG, trC = {pq: [] for pq in PAIRS}, 0.0, 0.0
with np.errstate(all="ignore"):
    for e in range(E):
        Gs = [G[p][e].astype(np.float64) for p in range(P)]
        Cs = {pq: C[pq][e].astype(np.float64) for pq in PAIRS}
        if n0[e] == 0:
            zero_ok &= all(not g.any() for g in Gs) and all(not c.any() for c in Cs.values()) and not np.asarray(G0[e]).any()
            continue
        for p in range(P):
            Xe = X[p][by_e[p][start[p][e]:start[p][e + 1]]].astype(np.float64)
            worst_rec = max(worst_rec, rel(Gs[p][iu], (Xe.T @ Xe)[iu]))
        for pq, (ra, rb) in pair_rows.items():
            sel = pair_e[pq] == e
            A_, B_ = X[PI[pq][0]][ra[sel]].astype(np.float64), X[PI[pq][1]][rb[sel]].astype(np.float64)
            ref = 0.5 * (A_.T @ B_ + B_.T @ A_)
            worst_rec = max(worst_rec, rel(Cs[pq], ref) if sel.any() else (0.0 if not Cs[pq].any() else math.inf))
        worst_sum = max(worst_sum, rel(sum(g[iu] for g in Gs), G0[e].astype(np.float64)[iu]))
        Gf = [np.triu(g) + np.triu(g, 1).T for g in Gs]
        tr = [float(np.trace(g)) for g in Gf]
        trG += sum(tr)
        V = rng.standard_normal((d, 8))
        for pq, ce in Cs.items():
            worst_sym = max(worst_sym, rel(ce, ce.T))
            a, b = PI[pq]
            qc = np.einsum("ij,ik,kj->j", V, ce, V)
            qa, qb = np.einsum("ij,ik,kj->j", V, Gf[a], V), np.einsum("ij,ik,kj->j", V, Gf[b], V)
            cs_ok &= bool(np.all(np.isfinite(qc)) and np.all(np.abs(qc) <= np.sqrt(np.maximum(qa * qb, 0)) * (1 + 1e-5) + 1e-12))
            trC += float(np.trace(ce))
            if tr[a] * tr[b] > 0:
                coup[pq].append(np.trace(ce) / (tr[a] * tr[b]) ** 0.5)
check(worst_rec < 1e-4, f"all {E} experts' visit and cross Grams rebuilt in float64 match the files (max rel error {worst_rec:.2e})")
check(zero_ok, "experts without routes have all-zero blocks")
check(worst_sum < 1e-4, f"visit Grams sum to the pooled Gram (max rel error {worst_sum:.2e})")
check(worst_sym < 1e-6, f"cross Grams symmetric (max rel asymmetry {worst_sym:.2e})")
check(cs_ok, "Cauchy-Schwarz on 8 random vectors per expert and pair")

print(f"\nweight {w}: {E} experts, width {d}, pooled rows {int(n0.sum()):,}, {len(execs)} executions, {xT} tokens")
for pq in PAIRS:
    share = nx[pq].sum() / max(1, min(nv[PI[pq][0]].sum(), nv[PI[pq][1]].sum()))
    print(f"- visits {pq[0]} and {pq[1]}: {share:.1%} of rows meet the same expert on both (uniform random routing: "
          f"{xK / E:.1%}); trace coupling median {np.median(coup[pq]):.3f}")
print(f"- predicted tied-noise ratio at equal weights, isotropic noise: 1 + 2 sum tr C / sum tr G = {1 + 2 * trC / trG:.3f} "
      "(descriptive; measured 1.14 [1.12, 1.16] used whole-model noise on all loop layers)")
print("e2e check:", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
