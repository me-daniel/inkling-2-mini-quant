"""Addendum H amendment 28: the optimizer pilot on DV (scripts/a28.sh).

    python -I analysis/a28.py    report (Markdown)

Primary (registered; note 1 moved it from L to Lu before any data): G(a28-Lu / a26-gen), chunk level; rule as amendment
27's (upper bound below 1: a full rebuild with the error-feedback start gets its own registration). Arm L runs only on
note 1's condition; when scored: G(a28-L / a26-gen) and G(a28-Lu / a28-L), descriptive. Each file against v2c-A and UD,
document level, per domain, and the refiner's start and end energies per arm.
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

BASE = "a26-gen"


def energies(arm: str) -> str:
    j = json.loads((ROOT / f"models/refined/a28-{arm}-6-7-8-12-gen.gguf.json").read_text())
    q = s0 = s1 = 0.0
    kept = rows = n = 0
    for lay in j["layers"].values():
        for r in lay["experts"]:
            sw = r.get("sweeps") or []
            if sw and "ldlq" in r:
                n += 1
                q += r["ldlq"]["J_quant"]; s0 += sw[0]["J_before"]; s1 += sw[-1]["J_after"]
                kept += r["ldlq"]["kept_rows"]; rows += r["ldlq"]["rows"]
    return (f"| {arm} | {n} | {q:.4g} | {s0:.4g} ({s0 / q - 1:+.1%}) | {s1:.4g} ({s1 / q - 1:+.1%}) | "
            f"{kept / rows:.1%} |" if n else f"| {arm} | 0 | | | | |")


def main() -> None:
    m = g("a28-Lu", BASE)
    if not (all(np.isfinite(m)) and m[1] <= m[0] <= m[2]):
        raise SystemExit(f"STOP: invalid primary interval {m}")
    rule = ("upper bound below 1: a full rebuild with the error-feedback start gets its own registration" if m[2] < 1
            else "lower bound above 1: the start worsened KL" if m[1] > 1 else "interval touches 1: unresolved")
    has_l = (ROOT / "logs/ppl-dv-math-a28-L-P3.log").exists()
    arms = ("Lu", "L") if has_l else ("Lu",)
    L = ["# Amendment 28: optimizer pilot (error-feedback start)", "",
         "Built by `analysis/a28.py`. DV, P = 3. a28-Lu (and a28-L, if run) = a26-gen with gate_up 6, 7, 8, 12 refined "
         "from the error-feedback start on the same calib-gen Grams (Lu: no gain floor; L: floor kept); same bytes.", "",
         f"- G(Lu / a26-gen), chunk level (registered, primary): {fmt(m)}", f"- Rule: {rule}.",
         f"- document level: {fmt(g('a28-Lu', BASE, doc=True))}"]
    if has_l:
        L += [f"- G(L / a26-gen), chunk level (descriptive): {fmt(g('a28-L', BASE))}",
              f"- G(Lu / L), chunk level (what dropping the floor does): {fmt(g('a28-Lu', 'a28-L'))}"]
    else:
        L.append("- Arm L: not run (note 1's condition not met or not yet decided).")
    for n in [f"a28-{a}" for a in arms] + [BASE]:
        L.append(f"- G({n} / v2c-A): {fmt(g(n, 'v2c-A'))}; G({n} / UD): {fmt(g(n, 'UD-IQ3_XXS'))}")
    y = dv(BASE); xs = {a: dv(f"a28-{a}") for a in arms}
    L += ["", "| domain | " + " | ".join(f"{a} / a26-gen" for a in arms) + " |", "|---" * (len(arms) + 1) + "|"]
    L += [f"| {d} | " + " | ".join(f"{np.exp(np.mean(np.log(xs[a][d] / y[d]))):.3f}" for a in arms) + " |" for d in DOMAINS]
    L += ["", "Refiner energies J under H summed over refined experts: llama-quantize codes, the start actually used, "
          "after the sweeps; share of rows that kept the feedback codes.", "",
          "| arm | experts | J quant | J start | J end | rows kept |", "|---|---|---|---|---|---|"]
    L += [energies(a) for a in arms]
    print("\n".join(L))


if __name__ == "__main__":
    main()
