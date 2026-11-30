"""Addendum H amendment 28 note 2: arm Lm on DV (scripts/a28m.sh).

    python -I analysis/a28m.py    report (Markdown)

Primary (registered before data): G(a28-Lm / v2c-A), chunk level. Upper bound below 1: the full rebuild uses the
error-feedback start without the floor on calib-mixc (its own registration); lower bound above 1: the start hurts on
this text; else unresolved. Descriptive: document level, per domain, against UD.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from a18 import DOMAINS  # noqa: E402
from a24 import dv  # noqa: E402
from a25 import fmt, g  # noqa: E402

N, BASE = "a28-Lm", "v2c-A"


def main() -> None:
    m = g(N, BASE)
    if not (all(np.isfinite(m)) and m[1] <= m[0] <= m[2]):
        raise SystemExit(f"STOP: invalid primary interval {m}")
    rule = ("upper bound below 1: the rebuild uses this start (own registration)" if m[2] < 1
            else "lower bound above 1: the start hurts on calib-mixc" if m[1] > 1 else "interval touches 1: unresolved")
    x, y = dv(N), dv(BASE)
    L = ["# Amendment 28 note 2: error-feedback start, no floor, on calib-mixc", "",
         "Built by `analysis/a28m.py`. DV, P = 3. a28-Lm = v2c-A with gate_up 6, 7, 8, 12 refined from the error-feedback "
         "start without the gain floor on calib-mixc Grams (v2c-A: today's refiner on the same text); same bytes.", "",
         f"- G(Lm / v2c-A), chunk level (registered, primary): {fmt(m)}", f"- Rule: {rule}.",
         f"- document level: {fmt(g(N, BASE, doc=True))}",
         f"- G(Lm / UD): {fmt(g(N, 'UD-IQ3_XXS'))}", "",
         "| domain | Lm / v2c-A |", "|---|---|"]
    L += [f"| {d} | {np.exp(np.mean(np.log(x[d] / y[d]))):.3f} |" for d in DOMAINS]
    print("\n".join(L))


if __name__ == "__main__":
    main()
