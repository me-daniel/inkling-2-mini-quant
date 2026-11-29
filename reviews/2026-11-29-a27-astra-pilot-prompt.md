You are a code reviewer. Find correctness bugs in a combination function, its tests, an unattended pilot run script and its report: anything that would give a wrong result silently, crash after hours, destroy data, or break a registered rule. Context: a looped MoE (layers 6-17 run three times per token); a patched imatrix tool captures per-expert per-visit Grams G_p (upper triangle valid, float32, [128][2304][2304]) and symmetrized cross-visit Grams C_pq (full) with int64 counts. The registered pilot: arm C uses M = sum G_p + 2 sum C_pq; control A' uses sum G_p (equal to the pooled Gram). Both go to an existing refiner that reads <w>.gram.f32 (upper triangle valid, strict lower must be zero, else it stops) and <w>.gram.counts.i64 (counts gate experts with fewer than 2304 rows). Decision rule on DV: G(C / release) upper 95% bound below 1 → register a 12-layer rebuild. Machine: 48 GB Mac, 176 GiB free disk, one GPU job at a time under a lock. Earlier steps (BF16 model, starting codes) are kept for the pilot by the preceding script.

Answer as a numbered list of at most 10 findings, most severe first: [measured]/[inference], file and line, failure scenario, fix. If nothing is wrong, say so. Under 800 words.

## analysis/a27_combine.py
```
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
```

## tests/test_a27_combine.py
```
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
    subprocess.run([sys.executable, "-I", str(ROOT / "analysis" / "a27_combine.py"), str(vis), "6", str(oc), str(oa)], check=True,
                   capture_output=True)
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
```

## scripts/a27-pilot.sh
```
#!/bin/sh
# Addendum H amendment 27 (note 1): the stage-3 pilot. Needs the capture acceptance check to have passed
# (results/a27/e2e.txt). Per loop layer 6, 7, 8, 12, one run each: per-visit Grams of gate_up on the first 400 chunks of
# calib-mixc (v2c's text) with cand at P = 3 (patched vendor/llama.cpp-vg), then analysis/a27_combine.py writes arm C
# (M = sum G_p + 2 sum C_pq) and control A' (sum G_p) in the pooled format and the raw files are deleted. Both are
# refined from v2a's starting codes with v2c's settings, spliced into v2c-A and scored on DV, unless A' reproduces
# v2c-A's tensors byte for byte (then v2c-A's score stands for it). analysis/a27.py writes results/a27/a27.md. Resumes.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd -P); cd "$ROOT"
BIN=vendor/llama.cpp/build/bin; VG=vendor/llama.cpp-vg/build/bin/llama-imatrix
M=models; L=logs; R=$M/refined; GR=$M/grams; PY=".venv/bin/python -I"
BF=$M/Inkling-2-Mini-BF16.gguf; INIT=$M/tmp/a26-init.gguf
LAYERS="6 7 8 12"; RX="6|7|8|12"; GC=$GR/a27-C; GA=$GR/a27-A
. scripts/gpu-lock.sh
step() { echo "[$(date '+%H:%M:%S')] $*"; }
done_log() { [ -f "$1" ] && grep -q 'Mean *KLD' "$1"; }
free_gb() { df -g "$M" | awk 'NR==2{print $4}'; }
dv_done() { for d in python javascript german english math; do done_log $L/ppl-dv-$d-$1-P3.log || return 1; done; }
mkdir -p results/a27 $R $M/tmp $GC $GA

grep -q '^e2e check: OK' results/a27/e2e.txt || { step "STOP: the capture acceptance check has not passed"; exit 1; }
while pgrep -f 'scripts/a2[56]\.sh|kld-precision-check' > /dev/null; do sleep 60; done

# ---- 1: per-visit capture and combination, one layer per run -------------------------------------------------------
for l in $LAYERS; do
    w=blk.$l.ffn_gate_up_exps.weight
    [ -f $GC/$w.gram.f32 ] && [ -f $GA/$w.gram.f32 ] && continue
    D=$GR/a27-vis-$l; mkdir -p $D
    if [ ! -f $D/done ]; then
        [ "$(free_gb)" -ge 40 ] || { step "STOP: under 40 GB free for layer $l's capture"; exit 1; }
        step "capture layer $l per visit (GPU lock)"; mem_wait; gpu_take
        GRAM_DIR=$D GRAM_MATCH="^blk\\.$l\\.ffn_gate_up_exps\\.weight\$" GRAM_VISITS=3 $VG -m $M/cand.gguf -f data/calib-mixc.txt \
            --chunks 400 -c 512 -ngl 99 --parse-special --override-kv "inkling2_loop.loop.count=int:3" -o $D/imatrix.gguf \
            > $L/a27-capture-$l.log 2>&1 || { gpu_give; step "FAIL: $L/a27-capture-$l.log"; exit 1; }
        gpu_give
        grep -q "computing over 400 chunks" $L/a27-capture-$l.log || { step "STOP: layer $l capture did not use 400 chunks"; exit 1; }
        touch $D/done
    fi
    step "combine layer $l (CPU lock)"; cpu_take
    $PY analysis/a27_combine.py $D $l $GC $GA > $L/a27-combine-$l.log 2>&1 || { cpu_give; step "FAIL: $L/a27-combine-$l.log"; exit 1; }
    cpu_give; cat $L/a27-combine-$l.log
    rm -rf "${D:?}"
done
touch $GC/done $GA/done

# ---- 2: refine both arms with v2c's settings -------------------------------------------------------------------------
[ -f $BF ] && [ -f $INIT ] || { step "STOP: $BF or $INIT missing (amendment 26 keeps them for this pilot)"; exit 1; }
for arm in C A; do
    out=$R/a27-$arm-6-7-8-12.gguf; gd=$GR/a27-$arm
    [ -f $out.json ] && continue
    step "refine arm $arm (CPU lock, 4 workers)"; cpu_take
    n=0
    until $PY scripts/refine-codes.py --quant $INIT --bf16 $BF --grams $gd --layers $LAYERS --sweeps 4 --tol 1e-4 \
        --shrink 0.1 --min-tokens 2304 --workers 4 --out $out > $L/refine-a27-$arm.log 2>&1; do
        grep -q 'STOP: memory_pressure' $L/refine-a27-$arm.log && [ $n -lt 30 ] || { cpu_give; step "FAIL: $L/refine-a27-$arm.log"; exit 1; }
        n=$((n + 1)); step "memory low, retry $n in 60 s"; sleep 60; mem_wait
    done
    $PY scripts/v2r-check.py group $out $INIT $gd $LAYERS > $L/a27-check-$arm.txt
    cpu_give; cat $L/a27-check-$arm.txt
done
rm -f $BF $INIT
step "refinement done; BF16 and starting codes deleted"

# ---- 3: does A' reproduce v2c-A's tensors? ---------------------------------------------------------------------------
$PY -c "
from gguf import GGUFReader
want = {f'blk.{l}.ffn_gate_up_exps.weight' for l in (6, 7, 8, 12)}
a = {t.name: t for t in GGUFReader('$R/a27-A-6-7-8-12.gguf').tensors if t.name in want}
b = {t.name: t for t in GGUFReader('$M/v2c-A.gguf').tensors if t.name in want}
same = [n for n in sorted(want) if n in a and n in b and a[n].tensor_type == b[n].tensor_type and a[n].data.tobytes() == b[n].data.tobytes()]
print('identical:', len(same), 'of 4', ' '.join(same))
" > results/a27/a-prime-bytes.txt
cat results/a27/a-prime-bytes.txt
NAMES="a27-C"; grep -q '^identical: 4 of 4' results/a27/a-prime-bytes.txt || NAMES="a27-C a27-A"

# ---- 4: splice and score -----------------------------------------------------------------------------------------------
for n in $NAMES; do
    dv_done $n && continue
    if [ ! -f $M/$n.gguf ]; then
        step "splice $n (CPU lock)"; cpu_take; set -f
        $PY scripts/splice.py $M/v2c-A.gguf $M/tmp/$n.part.gguf --take $R/$n-6-7-8-12.gguf "^blk\\.($RX)\\.ffn_gate_up_exps\\.weight\$" \
            --verify > $L/splice-$n.json
        set +f; cpu_give; mv $M/tmp/$n.part.gguf $M/$n.gguf
    fi
    [ "$(stat -f %z $M/$n.gguf)" = "$(stat -f %z $M/v2c-A.gguf)" ] || { step "STOP: $n bytes differ from v2c-A"; exit 1; }
    shasum -a 256 $M/$n.gguf >> results/a27/sha256.txt
    NAMES=$n sh scripts/dv-score.sh
done
$PY analysis/a27.py > results/a27/a27.md
cat results/a27/a27.md
step "a27 pilot done"
```

## analysis/a27.py
```
"""Addendum H amendment 27 (note 1): the stage-3 pilot on DV.

    python -I analysis/a27.py    report (Markdown)

Primary (registered): G(a27-C / v2c-A), chunk level, with its rule. Secondary: G(a27-C / A'), where A' is a27-A, or
v2c-A when A' reproduced v2c-A's four tensors byte for byte (results/a27/a-prime-bytes.txt). Descriptive: document
level G, per-domain ratios, the predicted tied-noise ratio per layer (a27_combine diag), and the refiner's energies
per arm, summed over experts: eᵀMe (JG) and the damped eᵀ(M + 0.1 diag M)e (J), before the first and after the last
sweep, each arm under its own M.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from a18 import DOMAINS  # noqa: E402
from a24 import dv  # noqa: E402
from a25 import fmt, g  # noqa: E402

BASE, LAYERS = "v2c-A", (6, 7, 8, 12)


def energies(arm: str) -> tuple[float, float, float, float]:
    j = json.loads((ROOT / f"models/refined/a27-{arm}-6-7-8-12.gguf.json").read_text())
    jg0 = jg1 = j0 = j1 = 0.0
    for l in LAYERS:
        for r in j["layers"][str(l)]["experts"]:
            s = r.get("sweeps") or []
            if s:
                jg0 += s[0]["JG_before"]; jg1 += s[-1]["JG_after"]; j0 += s[0]["J_before"]; j1 += s[-1]["J_after"]
    return jg0, jg1, j0, j1


def main() -> None:
    same = (ROOT / "results/a27/a-prime-bytes.txt").read_text().startswith("identical: 4 of 4")
    ref = BASE if same else "a27-A"
    m = g("a27-C")
    if m[2] < 1:
        rule = "upper bound below 1: a 12-layer rebuild gets its own registration"
    elif m[1] > 1:
        rule = "lower bound above 1: this implementation worsened KL; no expansion"
    else:
        rule = "interval touches 1: unresolved; no expansion"
    x, y = dv("a27-C"), dv(BASE)
    L = ["# Amendment 27: stage-3 pilot (visit-coupled objective)", "",
         "Built by `analysis/a27.py`. DV, P = 3. a27-C = v2c-A with gate_up 6, 7, 8, 12 refined under M = Σ Gₚ + 2 Σ Cₚq "
         "(per-visit capture, calib-mixc, 400 chunks); same starting codes, settings and byte count.", "",
         f"- G(a27-C / v2c-A), chunk level (registered, primary): {fmt(m)}",
         f"- Rule: {rule}.",
         f"- document level: {fmt(g('a27-C', doc=True))}",
         f"- A' (summed visits, no cross terms) reproduces v2c-A's four tensors byte for byte: {'yes' if same else 'no'}",
         f"- G(a27-C / A'), chunk level (secondary, what the cross terms add): {fmt(g('a27-C', ref))}"]
    if not same:
        L.append(f"- G(A' / v2c-A), chunk level (capture drift): {fmt(g('a27-A'))}")
    L += ["", "| domain | ratio C / v2c-A |", "|---|---|"]
    L += [f"| {d} | {np.exp(np.mean(np.log(x[d] / y[d]))):.3f} |" for d in DOMAINS]
    L += ["", "| layer | predicted tied ratio (isotropic, equal weights) | min eigenvalue / max (C) |", "|---|---|---|"]
    for l in LAYERS:
        dg = json.loads((ROOT / f"models/grams/a27-C/blk.{l}.diag.json").read_text())
        L.append(f"| {l} | {dg['trace_ratio']:.3f} | {dg['min_rel_eig']:.2e} |")
    L += ["", "| arm | eᵀMe before | after | damped before | after |", "|---|---|---|---|---|"]
    for arm in ("C", "A"):
        jg0, jg1, j0, j1 = energies(arm)
        L.append(f"| {arm} | {jg0:.4g} | {jg1:.4g} ({jg1 / jg0 - 1:+.1%}) | {j0:.4g} | {j1:.4g} ({j1 / j0 - 1:+.1%}) |")
    print("\n".join(L))


if __name__ == "__main__":
    main()
```
