"""Amendment 32 (descriptive): A5 against the exact reference (scripts/a32-exact.sh), with a31's estimator.

    python -I analysis/a32.py > results/a32/a32.md
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a31 import D, WEIGHT, fmt, g, kl  # noqa: E402

q8, x, y = kl("Inkling-2-Mini-Q8_0", "a5x"), kl("a30-r", "a5x"), kl("UD-IQ3_XXS", "a5x")
xq, yq = kl("a30-r"), kl("UD-IQ3_XXS")  # the registered A5 scores (Q8_0 reference)
reg, one = g(x, y, WEIGHT), g(x, y, {d: 1 for d in D})
L = ["# Amendment 32: A5 against the exact reference (descriptive)", "",
     "Built by `analysis/a32.py` from `logs/ppl-a5x-*-P3.log` (`scripts/a32-exact.sh`). Reference: `models/ref-exact.gguf`, "
     "the release's own weights (NVFP4 experts 0-19 repacked bit for bit, the rest BF16), on vendor/llama.cpp-nvfp4, Metal, P = 3.", "",
     f"- G(a30-r / UD) against the exact reference, registered weights: {fmt(reg)} (dropped chunks: {reg[3]})",
     f"- same at German weight 1: {fmt(one)}",
     f"- the registered A5 result against Q8_0, for comparison: {fmt(g(xq, yq, WEIGHT))}", "",
     "Mean KL to the exact reference per domain:", "",
     "| domain | Q8_0 | a30-r | UD | a30-r / UD (exact ref) | a30-r / UD (Q8_0 ref) |", "|---|---|---|---|---|---|"]
for d in D:
    L.append(f"| {d} | {q8[d].mean():.5f} | {x[d].mean():.5f} | {y[d].mean():.5f} | "
             f"{np.exp(np.mean(np.log(x[d] / y[d]))):.3f} | {np.exp(np.mean(np.log(xq[d] / yq[d]))):.3f} |")
tot = {k: np.mean([v[d].mean() for d in D]) for k, v in (("q8", q8), ("x", x), ("y", y))}
L += ["", f"Q8_0's mean KL to the exact reference is {tot['q8'] / tot['x']:.1%} of a30-r's and {tot['q8'] / tot['y']:.1%} of UD's "
      "(unweighted means over the five domains)."]
print("\n".join(L))
