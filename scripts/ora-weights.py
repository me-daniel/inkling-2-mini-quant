"""Weight-space comparison of the 9 GB tier's expert tensors against BF16: Ora 2.6bpw, UD-IQ2_XXS and ours.

    python -I scripts/ora-weights.py results/ora/weights.tsv [--experts 0:128:16]

For every layer, ffn_gate_up_exps and ffn_down_exps, and each file, per sampled expert e: dequantize (gguf-py), multiply
by the file's per-expert `.scale[e]` where present, and compute against our BF16 file
  rel    = ||Q - W|| / ||W||
  rel_w  = the same, each input column weighted by the ggml-org imatrix (in_sum2 / counts of that expert)
  gain   = median over output rows of <q_r, w_r> / <w_r, w_r>       (attenuation below 1)
  gain_w = the same with the imatrix weighting
then averages over the sampled experts. Weight-space numbers predicted KL badly at this tier (under10 CL:47, 71), so
this describes the files; it decides nothing.
"""

import argparse
import sys

import numpy as np

import gguf
from gguf import GGMLQuantizationType as Q
from gguf.quants import dequantize

FILES = {
    "ora": "models/ora/Inkling-2-Mini-Ora-2.6bpw.gguf",
    "ud": "models/UD-IQ2_XXS.gguf",
    "c1A": "models/c1-A.gguf",
    "m0rk": "../inkling-2-mini-under10/models/release/m0rk.gguf",
}
BF16 = "models/Inkling-2-Mini-BF16.gguf"
IMATRIX = "models/ggml-org/imatrix.gguf"


def deq(t: gguf.ReaderTensor, e: int) -> np.ndarray:
    raw = np.asarray(t.data[e])
    if t.tensor_type == Q.BF16:
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return dequantize(raw, t.tensor_type).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--experts", default="0:128:16")
    a = ap.parse_args()
    experts = list(range(*(int(x) for x in a.experts.split(":"))))
    tens = {k: {t.name: t for t in gguf.GGUFReader(p).tensors} for k, p in FILES.items()}
    bf = {t.name: t for t in gguf.GGUFReader(BF16).tensors}
    imat = {t.name: t for t in gguf.GGUFReader(IMATRIX).tensors}
    out = open(a.out, "w", encoding="utf-8")
    out.write(f"# experts {a.experts}\nlayer\ttensor\tfile\ttype\tscaled\trel\trel_w\tgain\tgain_w\n")
    for layer in range(24):
        for kind in ("gate_up", "down"):
            name = f"blk.{layer}.ffn_{kind}_exps.weight"
            sums = np.asarray(imat[name + ".in_sum2"].data, dtype=np.float64)
            counts = np.asarray(imat[name + ".counts"].data, dtype=np.float64).reshape(-1)
            acc = {k: [] for k in FILES}
            for e in experts:
                w = deq(bf[name], e).astype(np.float64)
                h = sums[e] / counts[e] if counts[e] > 0 else np.ones(w.shape[1])
                h = np.maximum(h, 1e-12)
                ww, wwh = (w * w).sum(1), (h * w * w).sum(1)
                n, nw = ww.sum(), wwh.sum()
                for k in FILES:
                    q = deq(tens[k][name], e).astype(np.float64).reshape(w.shape)
                    sc = tens[k].get(name.replace(".weight", ".scale"))
                    if sc is not None:
                        q *= float(sc.data[e])
                    d2 = (q - w) ** 2
                    g = (q * w).sum(1) / ww
                    gw = (h * q * w).sum(1) / wwh
                    acc[k].append((np.sqrt(d2.sum() / n), np.sqrt((h * d2).sum() / nw), np.median(g), np.median(gw)))
            for k in FILES:
                m = np.mean(acc[k], axis=0)
                t = tens[k][name]
                scaled = int(name.replace(".weight", ".scale") in tens[k])
                out.write(f"{layer}\t{kind}\t{k}\t{t.tensor_type.name}\t{scaled}\t" + "\t".join(f"{x:.5f}" for x in m) + "\n")
            out.flush()
            print(layer, kind, " ".join(f"{k}:{tens[k][name].tensor_type.name}" for k in FILES), file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
