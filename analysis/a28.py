"""Addendum H amendment 28: the optimizer pilot on DV (scripts/a28.sh).

    python -I analysis/a28.py    report (Markdown)

Primary (registered): G(a28-L / a26-gen), chunk level; rule as amendment 27's (upper bound below 1: a full rebuild with
the error-feedback start gets its own registration). Descriptive: G(a28-Lu / a26-gen), G(a28-Lu / a28-L), each against
v2c-A and UD, document level, per domain, and the refiner's start and end energies per arm.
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
    m = g("a28-L", BASE)
    if not (all(np.isfinite(m)) and m[1] <= m[0] <= m[2]):
        raise SystemExit(f"STOP: invalid primary interval {m}")
    rule = ("upper bound below 1: a full rebuild with the error-feedback start gets its own registration" if m[2] < 1
            else "lower bound above 1: the start worsened KL" if m[1] > 1 else "interval touches 1: unresolved")
    L = ["# Amendment 28: optimizer pilot (error-feedback start)", "",
         "Built by `analysis/a28.py`. DV, P = 3. a28-L and a28-Lu = a26-gen with gate_up 6, 7, 8, 12 refined from the "
         "error-feedback start on the same calib-gen Grams (L: gain floor kept; Lu: no floor); same bytes.", "",
         f"- G(L / a26-gen), chunk level (registered, primary): {fmt(m)}", f"- Rule: {rule}.",
         f"- document level: {fmt(g('a28-L', BASE, doc=True))}",
         f"- G(Lu / a26-gen), chunk level (descriptive): {fmt(g('a28-Lu', BASE))}",
         f"- G(Lu / L), chunk level (what dropping the floor does): {fmt(g('a28-Lu', 'a28-L'))}"]
    for n in ("a28-L", "a28-Lu", BASE):
        L.append(f"- G({n} / v2c-A): {fmt(g(n, 'v2c-A'))}; G({n} / UD): {fmt(g(n, 'UD-IQ3_XXS'))}")
    x, xu, y = dv("a28-L"), dv("a28-Lu"), dv(BASE)
    L += ["", "| domain | L / a26-gen | Lu / a26-gen |", "|---|---|---|"]
    L += [f"| {d} | {np.exp(np.mean(np.log(x[d] / y[d]))):.3f} | {np.exp(np.mean(np.log(xu[d] / y[d]))):.3f} |" for d in DOMAINS]
    L += ["", "Refiner energies J under H summed over refined experts: llama-quantize codes, the start actually used, "
          "after the sweeps; share of rows that kept the feedback codes.", "",
          "| arm | experts | J quant | J start | J end | rows kept |", "|---|---|---|---|---|---|",
          energies("L"), energies("Lu")]
    print("\n".join(L))


if __name__ == "__main__":
    main()
