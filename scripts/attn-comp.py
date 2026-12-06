"""Asymmetric (error-compensating) Q8_0 target for dense attention weights (amendment 33, CHANGELOG 5 Dec; Neon,
reviews/2026-12-05-attn-neon.md points 5-7).

    python -I scripts/attn-comp.py --quant models/c1-b3p.gguf --xr DIR[,DIR] --xq DIR[,DIR] --alpha 0.25 0.5 1 \
        --lam 0.1 --out models/refined/a33-attc

X_r and X_q are the fp16 input rows of each dense weight from `llama-imatrix` with XDUMP_DIR/XDUMP_MATCH (patch 0014)
on the reference (Q8_0) and on the quantized file, same text and settings, so row i of both is the same token and visit.
Per tensor W (out x d, the Q8_0 weights of --quant, which equal the reference's), with G_qq = X_q^T X_q, G_qr = X_q^T X_r:

    W*(alpha) = W + alpha * W (G_qr^T - G_qq) (G_qq + lam * Diag(G_qq))^-1

the damped least-squares solution of min ||W' X_q^T - W X_r^T||_F. W* is encoded as plain Q8_0 (gguf-py) and written
to OUT.gguf for splice.py --take. The Grams are fitted on the first (1 - holdout) of the rows of each dump dir and
(alpha, lam) is chosen per tensor from the grid by the output error on the held-out rest (other text), with
alpha = 0 (no change) always in the grid; OUT-half.gguf holds the same shifts at half the chosen alpha. Only tensors
that are Q8_0 in --quant are touched. The log (OUT.json) gives per tensor the row alignment (median cosine of X_q and
X_r rows) and the held-out output error ||W' X_q - W X_r|| / ||W X_r|| for W' = W and the chosen W*.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor/llama.cpp/gguf-py"))
import gguf  # noqa: E402
from gguf.quants import dequantize, quantize  # noqa: E402

Q8 = gguf.GGMLQuantizationType.Q8_0


def rows(dirs: list[str], name: str, d: int, holdout: float):
    """(fit, held-out) row blocks per dump dir: the last `holdout` of each dir's rows is held out."""
    fit, held = [], []
    for x in dirs:
        r = np.memmap(f"{x}/{name}.x.f16", dtype=np.float16, mode="r").reshape(-1, d)
        k = int(round(len(r) * (1 - holdout)))
        fit.append(r[:k]); held.append(r[k:])
    return fit, held


def grams(xqs: list, xrs: list, step: int = 8192):
    d = xqs[0].shape[1]
    gqq, gqr, grr = (np.zeros((d, d)) for _ in range(3))
    for xq, xr in zip(xqs, xrs):
        for i in range(0, len(xq), step):
            a = np.asarray(xq[i:i + step], dtype=np.float32)
            b = np.asarray(xr[i:i + step], dtype=np.float32)
            gqq += a.T @ a
            gqr += a.T @ b
            grr += b.T @ b
    return gqq, gqr, grr


def out_err(w2, w, gqq, gqr, grr) -> float:
    """||W2 Xq^T - W Xr^T||_F / ||W Xr^T||_F from the Grams."""
    num = np.sum((w2 @ gqq) * w2) - 2 * np.sum((w2 @ gqr) * w) + np.sum((w @ grr) * w)
    return float(np.sqrt(max(num, 0.0) / np.sum((w @ grr) * w)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", required=True)
    ap.add_argument("--xr", required=True, help="dump dirs of the reference run, comma-joined, in text order")
    ap.add_argument("--xq", required=True, help="dump dirs of the quantized run, same order")
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.125, 0.25, 0.5, 1.0])
    ap.add_argument("--lam", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    ap.add_argument("--holdout", type=float, default=0.2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    xr_dirs, xq_dirs = args.xr.split(","), args.xq.split(",")
    names = sorted(p.name[:-len(".x.f16")] for p in Path(xr_dirs[0]).glob("*.x.f16"))
    T = {t.name: t for t in gguf.GGUFReader(args.quant).tensors}
    log = {"quant": args.quant, "xr": xr_dirs, "xq": xq_dirs, "alpha": args.alpha, "lam": args.lam,
           "holdout": args.holdout, "tensors": {}}
    outs = {"": {}, "-half": {}}
    for n in names:
        t = T[n]
        if t.tensor_type != Q8:
            log["tensors"][n] = {"skipped": t.tensor_type.name}
            continue
        w = dequantize(np.asarray(t.data), Q8).astype(np.float64)
        w = w.reshape(int(t.shape[1]), -1)
        d = w.shape[1]
        (fq, hq), (fr, hr) = rows(xq_dirs, n, d, args.holdout), rows(xr_dirs, n, d, args.holdout)
        if [x.shape for x in fq + hq] != [x.shape for x in fr + hr]:
            sys.exit(f"STOP: {n} rows differ between the X_q and X_r dumps")
        a = np.concatenate([np.asarray(x[np.linspace(0, len(x) - 1, 256).astype(int)], np.float64) for x in fq])
        b = np.concatenate([np.asarray(x[np.linspace(0, len(x) - 1, 256).astype(int)], np.float64) for x in fr])
        cos = float(np.median(np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-30)))
        if cos < 0.8:
            sys.exit(f"STOP: {n} rows not aligned, median cosine {cos:.3f}")
        fg, hg = grams(fq, fr), grams(hq, hr)
        rec = {"rows_fit": int(sum(len(x) for x in fq)), "rows_held": int(sum(len(x) for x in hq)), "d": d,
               "cos": round(cos, 5), "err_fit_base": round(out_err(w, w, *fg), 6), "err_held_base": round(out_err(w, w, *hg), 6)}
        best = (rec["err_held_base"], 0.0, None, None)  # alpha 0: keep W
        gqq, gqr, _ = fg
        for lam in args.lam:
            m = np.linalg.solve((gqq + lam * np.diag(np.diag(gqq))).T, (gqr.T - gqq).T).T  # (Gqr^T - Gqq) A^-1
            for al in args.alpha:
                ws = w + al * (w @ m)
                if not np.all(np.isfinite(ws)):
                    sys.exit(f"STOP: {n} non-finite target at alpha {al}, lam {lam}")
                qb = quantize(ws.astype(np.float32), Q8)
                wq = dequantize(qb, Q8).astype(np.float64).reshape(w.shape)
                e = out_err(wq, w, *hg)
                rec[f"err_held_a{al:g}_l{lam:g}"] = round(e, 6)
                if e < best[0]:
                    best = (e, al, lam, m)
        e, al, lam, m = best
        rec.update(alpha=al, lam=lam, err_held=round(e, 6))
        for tag, f in (("", 1.0), ("-half", 0.5)):
            ws = w if m is None else w + f * al * (w @ m)
            qb = np.asarray(t.data) if m is None else quantize(ws.astype(np.float32), Q8)
            outs[tag][n] = qb
            rec[f"shift{tag}"] = round(float(np.linalg.norm(dequantize(qb, Q8).reshape(w.shape) - w) / np.linalg.norm(w)), 6)
        log["tensors"][n] = rec
        print(n, json.dumps(rec), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for tag, ts in outs.items():
        p = f"{args.out}{tag}.gguf"
        wr = gguf.GGUFWriter(p + ".part", arch="inkling2_loop")
        wr.add_string("attn_comp.quant", args.quant)
        for n, qb in ts.items():
            wr.add_tensor(n, qb, raw_dtype=Q8)
        wr.write_header_to_file()
        wr.write_kv_data_to_file()
        wr.write_tensors_to_file()
        wr.close()
        Path(p + ".part").rename(p)
    Path(args.out + ".json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
