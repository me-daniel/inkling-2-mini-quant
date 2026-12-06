"""Output-weighted relative error tr(E G E^T) / tr(W G W^T) of gate_up codes, per Gram (mixc, gen)."""
import os, sys; sys.path.insert(0, "vendor/llama.cpp/gguf-py")
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize
def T(f): return {t.name: t for t in GGUFReader(f).tensors}
names = {"UD": "models/UD-IQ2_XXS.gguf", "stock-uds": "models/tmp/map-uds.gguf", "stock-ggml": "models/tmp/map-ggml.gguf",
         "m0rk-A": "models/m0rk-A.gguf", "p-gen0": "models/a33-p-gen0.gguf"}
F = {k: T(v) for k, v in names.items() if os.path.exists(v)}
B = T("models/Inkling-2-Mini-BF16.gguf")
def wt(G, X): return float(np.sum((X @ G) * X))
for L in (10, 15):
    n = f"blk.{L}.ffn_gate_up_exps.weight"
    G = {g: np.memmap(f"models/grams/gu-7-10-12-15-{g}/{n}.gram.f32", dtype=np.float32, mode="r", shape=(128, 2304, 2304)) for g in ("mixc", "gen")}
    cnt = np.fromfile(f"models/grams/gu-7-10-12-15-gen/{n}.gram.counts.i64", dtype=np.int64)
    sc = np.array(F["UD"][f"blk.{L}.ffn_gate_up_exps.scale"].data, dtype=np.float32)
    acc = {}
    for e in np.argsort(-cnt)[:4]:
        w = (np.asarray(B[n].data[e]).view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(-1, 2304)
        Gs = {g: np.asarray(GG[e], dtype=np.float32) for g, GG in G.items()}
        den = {g: wt(Gg, w) for g, Gg in Gs.items()}
        for k, f in F.items():
            q = dequantize(np.asarray(f[n].data[e]), f[n].tensor_type).astype(np.float32).reshape(w.shape) * (sc[e] if k == "UD" else 1)
            E = q - w
            for g, Gg in Gs.items():
                acc.setdefault((k, g), []).append(wt(Gg, E) / den[g])
    print(n, "output-weighted rel. error, top-4 experts by gen tokens: mixc Gram | gen Gram", flush=True)
    for k in F:
        print(f"  {k:10s} {np.mean(acc[(k,'mixc')]):.4f} | {np.mean(acc[(k,'gen')]):.4f}", flush=True)
