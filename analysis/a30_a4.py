"""Amendment 31 (descriptive): a30-r on A4's four domains (scripts/a30-a4.sh), with a25_a4's estimator.

    python -I analysis/a30_a4.py > results/a30/a4.md
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a25_a4 import a4, fmt, g_weighted  # noqa: E402

N = "a30-r"
x = a4(N)
L = ["# a30-r on A4 (descriptive)", "", "Built by `analysis/a30_a4.py`. A4's python, javascript, english and math (German not built), "
     "P = 3, Q8_0 reference rebuilt and checked equal to the old reference log. Not the confirmatory test (A5).", ""]
for base in ("UD-IQ3_XXS", "a25-c1", "v2c-A"):
    y = a4(base)
    L.append(f"- G({N} / {base}): {fmt(g_weighted({d: (x[d], y[d]) for d in x}))}")
y = a4("UD-IQ3_XXS")
L += ["", f"| domain | {N} / UD |", "|---|---|"] + [f"| {d} | {np.exp(np.mean(np.log(x[d] / y[d]))):.3f} |" for d in x]
print("\n".join(L))
