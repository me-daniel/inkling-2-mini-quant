"""Amendment 33 G3 gate (plan v3): held-out Gram check for p-mix's calibration, offline.

    python -I analysis/a33-heldout.py > results/a33/heldout.md

Per expert e of the refined slice, relative error J / tr(W H W^T) with H = G + 0.1 diag G (the refiner's objective)
for: m0rk-A's codes, UD-IQ2_XXS's codes (times its per-expert .scale), arm A (start-only refinement on the document
Grams calib-mixc) and arm B (the same on calib-mixc + calib-gen-A, token-weighted), each under two Grams: calib-gen-B
(model-written chat, held out from both arms) and calib-mixc (arm A's own, a guard). Rule (CHANGELOG, fixed before
the data): B / A on gen-B at or below 0.95 (mean over experts of the per-expert ratio) and on mixc at or below 1.02
passes; then p-mix runs on all four pilot layers.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

import gguf
from gguf.quants import dequantize

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("rc", ROOT / "scripts/refine-codes.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)
G = ROOT / "models/grams"
EVAL = {"gen-B (held out)": G / "gu-7-10-12-15-genB", "mixc": G / "gu-7-10-12-15-mixc"}
FILES = {"m0rk-A": "models/m0rk-A.gguf", "UD": "models/UD-IQ2_XXS.gguf",
         "A (mixc)": "models/refined/a33-ho-A.gguf", "B (mixc + gen-A)": "models/refined/a33-ho-B.gguf"}


def weights(reader, name: str, e: int) -> np.ndarray:
    t = reader[name]
    w = dequantize(np.asarray(t.data[e]), t.tensor_type).astype(np.float64).reshape(int(t.shape[1]), -1)
    s = reader.get(name.replace(".weight", ".scale"))
    return w * float(np.asarray(s.data)[e]) if s is not None else w


def main() -> None:
    log = json.loads((ROOT / f"{FILES['A (mixc)']}.json").read_text())
    rd = {k: {t.name: t for t in gguf.GGUFReader(ROOT / v).tensors} for k, v in FILES.items()}
    bf = {t.name: t for t in gguf.GGUFReader(ROOT / "models/Inkling-2-Mini-BF16.gguf").tensors}
    out = ["# Amendment 33 G3: held-out Gram check for p-mix", "", "Built by `analysis/a33-heldout.py`. Relative error "
           "J / tr(W H W^T), H = G + 0.1 diag G, mean over the experts listed; ratio = mean of per-expert ratios.", ""]
    ratios = {k: [] for k in EVAL}
    for l, rec in sorted(log["layers"].items(), key=lambda x: int(x[0])):
        n = f"blk.{l}.ffn_gate_up_exps.weight"
        experts = [x["expert"] for x in rec["experts"]]
        out += [f"## Layer {l} ({rec['type']}), experts {experts}", "",
                "| Gram | " + " | ".join(FILES) + " | B / A |", "|---|" + "---|" * (len(FILES) + 1)]
        for ek, gd in EVAL.items():
            rc.ge.GRAMS = str(gd)
            u, _ = rc.load_gram(int(l), "gate_up")
            rel = {k: [] for k in FILES}
            for e in experts:
                with np.errstate(all="ignore"):
                    g = rc.ge.symmetrise(np.asarray(u[e], dtype=np.float32)).astype(np.float64)
                    h = g + 0.1 * np.diag(np.diag(g))
                    w = rc.deq_bf16(bf[n], e).astype(np.float64)
                    den = float(np.sum(w * (w @ h)))
                    for k in FILES:
                        d = weights(rd[k], n, e) - w
                        rel[k].append(float(np.sum(d * (d @ h))) / den)
            r = np.array(rel["B (mixc + gen-A)"]) / np.array(rel["A (mixc)"])
            ratios[ek] += list(r)
            out.append(f"| {ek} | " + " | ".join(f"{np.mean(rel[k]):.5f}" for k in FILES) + f" | {r.mean():.4f} |")
        out.append("")
    ho, gd = float(np.mean(ratios["gen-B (held out)"])), float(np.mean(ratios["mixc"]))
    ok = ho <= 0.95 and gd <= 1.02
    out += [f"All experts: B / A on gen-B {ho:.4f}, on mixc {gd:.4f}. Rule: gen-B at or below 0.95 and mixc at or "
            f"below 1.02. Outcome: {'pass, p-mix runs' if ok else 'fail, p-mix does not run'}."]
    print("\n".join(out))
    sys.exit(0)


if __name__ == "__main__":
    main()
