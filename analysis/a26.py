"""Addendum H amendment 26: pilot of model-generated calibration text, scored on DV against v2c-A.

    python -I analysis/a26.py    report (Markdown)

G as analysis/a24.py (chunk level, registered); document-level G beside it (analysis/a25.py). Per-domain ratio:
the geometric mean over a domain's chunks of KL(a26-gen) / KL(v2c-A), descriptive.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from a18 import DOMAINS  # noqa: E402
from a24 import dv  # noqa: E402
from a25 import fmt, g  # noqa: E402

N, BASE = "a26-gen", "v2c-A"


def main() -> None:
    m = g(N)
    x, y = dv(N), dv(BASE)
    if m[2] < 1:
        rule = "upper bound below 1: model-generated calibration helps; a full rebuild gets its own registration"
    elif m[1] > 1:
        rule = "lower bound above 1: model-generated calibration hurts; the route stops"
    else:
        rule = "no difference resolved: no rebuild on this evidence"
    L = ["# Amendment 26: model-generated calibration (pilot)", "",
         "Built by `analysis/a26.py`. DV, P = 3. a26-gen = v2c-A with gate_up 6, 7, 8, 12, 15, 16, 20, 21 refined on "
         "Grams from `data/calib-gen.txt` instead of calib-mixc (same starting codes, settings and byte count).", "",
         f"- G(a26-gen / v2c-A), chunk level (registered): {fmt(m)}",
         f"- document level: {fmt(g(N, doc=True))}",
         f"- Rule: {rule}.", "", "| domain | ratio |", "|---|---|"]
    L += [f"| {d} | {np.exp(np.mean(np.log(x[d] / y[d]))):.3f} |" for d in DOMAINS]
    print("\n".join(L))


if __name__ == "__main__":
    main()
