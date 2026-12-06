"""Amendment 33: arm p-nf's refine log and the p-f rule (CL, "Note on arm p-f", 2026-12-03 ~23:40), descriptive.

    python -I analysis/a33-pnf.py > results/a33/pnf.md

p-f rule: per expert, output gain under H = G + 0.1 diag G, gain = sum_r q_r H w_r / sum_r w_r H w_r, for m0rk-A's codes
(the start) and p-nf's refined codes, on the calib-mixc Grams. p-f is dropped if no expert's gain falls by more than
0.01 and no layer's mean gain falls; otherwise it runs as registered.
Speed (path check item 4): the share of each expert's J reduction (under H) from the error-feedback start and from each
sweep, from the refine log.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

import gguf

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("rc", ROOT / "scripts/refine-codes.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)
REF, BASE = ROOT / "models/refined/a33-p-nf.gguf", ROOT / "models/m0rk-A.gguf"
BF, GR = ROOT / "models/Inkling-2-Mini-BF16.gguf", ROOT / "models/grams/gu-7-10-12-15-mixc"


def main() -> None:
    log = json.loads(Path(f"{REF}.json").read_text())
    rc.ge.GRAMS = str(GR)
    q0 = {t.name: t for t in gguf.GGUFReader(BASE).tensors}
    q1 = {t.name: t for t in gguf.GGUFReader(REF).tensors}
    bf = {t.name: t for t in gguf.GGUFReader(BF).tensors}
    out = ["# Amendment 33: arm p-nf, refine log and the p-f rule", "", "Built by `analysis/a33-pnf.py`; "
           f"refine run {log['run_id']}, {log['seconds_total']:.0f} s wall.", "",
           "| layer | type | refined | gain m0rk-A (mean) | gain p-nf (mean) | min change | experts with change < -0.01 |",
           "|---|---|---|---|---|---|---|"]
    fall, layer_fall = 0, False
    shares = []
    for l, rec in sorted(log["layers"].items(), key=lambda x: int(x[0])):
        n = f"blk.{l}.ffn_gate_up_exps.weight"
        f = rc.FMTS[q0[n].tensor_type]
        u, _ = rc.ge.load_gram(int(l))
        g0, g1 = [], []
        for e in range(len(rec["experts"])):
            with np.errstate(all="ignore"):
                g = rc.ge.symmetrise(np.asarray(u[e], dtype=np.float32)).astype(np.float64)
                h = g + 0.1 * np.diag(np.diag(g))
                w = rc.ge.deq(bf[n], e).astype(np.float64)
                uw = w @ h
                den = float(np.sum(w * uw))
                a = rc.decode(f, np.array(q0[n].data[e])).astype(np.float64)
                b = rc.decode(f, np.array(q1[n].data[e])).astype(np.float64)
            g0.append(float(np.sum(a * uw)) / den if den > 0 else np.nan)
            g1.append(float(np.sum(b * uw)) / den if den > 0 else np.nan)
        g0, g1 = np.array(g0), np.array(g1)
        ch = g1 - g0
        k = int(np.sum(ch < -0.01))
        fall += k
        layer_fall |= bool(np.nanmean(g1) < np.nanmean(g0))
        out.append(f"| {l} | {rec['type']} | {rec['n_refined']} | {np.nanmean(g0):.4f} | {np.nanmean(g1):.4f} | "
                   f"{np.nanmin(ch):+.4f} | {k} |")
        for x in rec["experts"]:
            sw, ld = x["sweeps"], x.get("ldlq")
            if not sw or not ld:
                continue
            j0, js = ld["J_quant"], [ld["J_start"]] + [s["J_after"] for s in sw]
            tot = j0 - js[-1]
            if tot > 0:
                shares.append([(j0 - js[0]) / tot] + [(js[i] - js[i + 1]) / tot for i in range(len(sw))])
    drop = fall == 0 and not layer_fall
    out += ["", f"p-f rule: {fall} experts with a gain fall above 0.01; a layer mean fell: {layer_fall}. "
            f"Outcome: p-f is {'dropped' if drop else 'run as registered'}.", ""]
    if shares:
        L = max(len(s) for s in shares)
        m = np.array([s + [0.0] * (L - len(s)) for s in shares])
        out += ["Share of each expert's J reduction under H (mean over refined experts; error-feedback start, then sweeps):",
                "", "| step | " + " | ".join(["start"] + [f"sweep {i}" for i in range(1, L)]) + " |",
                "|---|" + "---|" * L, "| mean share | " + " | ".join(f"{x:.3f}" for x in m.mean(0)) + " |",
                "| cumulative | " + " | ".join(f"{x:.3f}" for x in np.cumsum(m.mean(0))) + " |",
                "", f"Experts: {len(shares)}."]
    print("\n".join(out))
    sys.exit(0)


if __name__ == "__main__":
    main()
