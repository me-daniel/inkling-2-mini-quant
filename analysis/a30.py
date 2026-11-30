"""Addendum H amendment 30: the full rebuild a30-r on DV (scripts/a30.sh).

    python -I analysis/a30.py    report (Markdown)

Primary (registered before data): G(a30-r / a25-c1), chunk level. Upper bound below 1: a30-r goes to the fresh test
(its design registered separately, before its data); else a30-r is not shipped and the rebuild is reported as failed.
Descriptive: document level, against UD and v2c-A, per domain. DV has been used for selection many times, so the
comparison with UD here decides nothing.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from a18 import DOMAINS  # noqa: E402
from a24 import dv  # noqa: E402
from a25 import fmt, g  # noqa: E402

N, BASE, UD = "a30-r", "a25-c1", "UD-IQ3_XXS"


def main() -> None:
    m = g(N, BASE)
    if not (all(np.isfinite(m)) and m[1] <= m[0] <= m[2]):
        raise SystemExit(f"STOP: invalid primary interval {m}")
    rule = "upper bound below 1: a30-r goes to the fresh test" if m[2] < 1 else "upper bound not below 1: not shipped"
    x, y, u = dv(N), dv(BASE), dv(UD)
    L = ["# Amendment 30: full rebuild with the error-feedback start", "",
         "Built by `analysis/a30.py`. DV, P = 3. a30-r = a25-c1 with gate_up 1-3, 5-23 refined from the error-feedback "
         "start without the gain floor on calib-mixc Grams (6 and 7 from arm Lm); 0 and 4 unchanged; same bytes.", "",
         f"- G(a30-r / a25-c1), chunk level (registered, primary): {fmt(m)}", f"- Rule: {rule}.",
         f"- document level: {fmt(g(N, BASE, doc=True))}",
         f"- G(a30-r / UD): {fmt(g(N, UD))} (descriptive; DV is a selection set)",
         f"- G(a25-c1 / UD): {fmt(g(BASE, UD))}; G(a30-r / v2c-A): {fmt(g(N, 'v2c-A'))}", "",
         "| domain | a30-r / a25-c1 | a30-r / UD |", "|---|---|---|"]
    L += [f"| {d} | {np.exp(np.mean(np.log(x[d] / y[d]))):.3f} | {np.exp(np.mean(np.log(x[d] / u[d]))):.3f} |"
          for d in DOMAINS]
    print("\n".join(L))


if __name__ == "__main__":
    main()
