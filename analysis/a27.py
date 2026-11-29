"""Addendum H amendment 27 (note 1): the stage-3 pilot on DV.

    python -I analysis/a27.py    report (Markdown)

Primary (registered): G(a27-C / v2c-A), chunk level, with its rule. Secondary: G(a27-C / A'), where A' is a27-A, or
v2c-A when A' reproduced v2c-A's four tensors byte for byte (results/a27/a-prime-bytes.txt). Descriptive: document
level G, per-domain ratios, the predicted tied-noise ratio per layer (a27_combine diag), and the refiner's energies
per arm, summed over experts: eᵀMe (JG) and the damped eᵀ(M + 0.1 diag M)e (J), before the first and after the last
sweep, each arm under its own M. Note 2 (descriptive): arm W (visit weights 1, 1/sqrt 2, 1/2, cross terms kept),
G(W / C) and G(W / v2c-A). Note 4 (descriptive): the optimizer arms L and Lu on A''s Grams, G(L / A'), G(Lu / A')
and G(Lu / L) (what dropping the gain floor does).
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


def energies(arm: str) -> tuple[float, float, float, float, int]:
    j = json.loads((ROOT / f"models/refined/a27-{arm}-6-7-8-12.gguf.json").read_text())
    jg0 = jg1 = j0 = j1 = 0.0
    n = 0
    for l in LAYERS:
        for r in j["layers"][str(l)]["experts"]:
            s = r.get("sweeps") or []
            if s:
                n += 1
                jg0 += s[0]["JG_before"]; jg1 += s[-1]["JG_after"]; j0 += s[0]["J_before"]; j1 += s[-1]["J_after"]
    return jg0, jg1, j0, j1, n


def pct(a: float, b: float) -> str:
    return f"{a / b - 1:+.1%}" if b else "N/A"


def main() -> None:
    same = (ROOT / "results/a27/a-prime-bytes.txt").read_text().startswith("identical: 4 of 4")
    ref = BASE if same else "a27-A"
    m = g("a27-C", BASE)
    if not (all(np.isfinite(m)) and m[1] <= m[0] <= m[2]):
        raise SystemExit(f"STOP: invalid primary interval {m}")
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
         f"- document level: {fmt(g('a27-C', BASE, doc=True))}",
         f"- A' (summed visits, no cross terms) reproduces v2c-A's four tensors byte for byte: {'yes' if same else 'no'}",
         f"- G(a27-C / A'), chunk level (secondary, what the cross terms add): {fmt(g('a27-C', ref))}"]
    if not same:
        L.append(f"- G(A' / v2c-A), chunk level (capture drift): {fmt(g('a27-A', BASE))}")
    L += [f"- G(W / C), chunk level (note 2, descriptive: does the early-visit tilt help?): {fmt(g('a27-W', 'a27-C'))}",
          f"- G(W / v2c-A), chunk level (descriptive): {fmt(g('a27-W', BASE))}",
          f"- G(L / A'), chunk level (note 4: error-feedback start, gain floor kept): {fmt(g('a27-L', ref))}",
          f"- G(Lu / A'), chunk level (note 4: error-feedback start, no gain floor): {fmt(g('a27-Lu', ref))}",
          f"- G(Lu / L), chunk level (what dropping the floor does): {fmt(g('a27-Lu', 'a27-L'))}"]
    xw = dv("a27-W")
    L += ["", "| domain | ratio C / v2c-A | ratio W / v2c-A |", "|---|---|---|"]
    L += [f"| {d} | {np.exp(np.mean(np.log(x[d] / y[d]))):.3f} | {np.exp(np.mean(np.log(xw[d] / y[d]))):.3f} |" for d in DOMAINS]
    L += ["", "| layer | predicted tied ratio (isotropic, equal weights) | min eigenvalue / max (C) | experts refined "
          "(of them, distinct-token lower bound under the width) |", "|---|---|---|---|"]
    for l in LAYERS:
        dg = json.loads((ROOT / f"models/grams/a27-C/blk.{l}.diag.json").read_text())
        L.append(f"| {l} | {dg['trace_ratio']:.3f} | {dg['min_rel_eig']:.2e} | {dg['experts_gated_in']} "
                 f"({dg['experts_gated_in_with_distinct_lower_bound_below_width']}) |")
    L += ["", "| arm | experts refined | eᵀMe before | after | damped before | after |", "|---|---|---|---|---|---|"]
    for arm in ("C", "A", "W", "L", "Lu"):
        jg0, jg1, j0, j1, n = energies(arm)
        L.append(f"| {arm} | {n} | {jg0:.4g} | {jg1:.4g} ({pct(jg1, jg0)}) | {j0:.4g} | {j1:.4g} ({pct(j1, j0)}) |")
    print("\n".join(L))


if __name__ == "__main__":
    main()
