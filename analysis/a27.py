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
