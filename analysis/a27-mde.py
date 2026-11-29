"""Amendment 27, Sol point 8: how small a G shift the registered DV bootstrap can resolve, from paired files already
scored against v2c-A. Per comparison: log-space CI half-width h = (log U - log L) / 2. A file resolves as better
(upper bound < 1) only if log G < -h, so exp(-h) is the largest G that still resolves at that comparison's noise.
Files whose DV logs are incomplete are skipped and listed.

    .venv/bin/python -I analysis/a27-mde.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a25  # noqa: E402

CAND = ["b-U", "b-Uc", "e-g-att", "e-g-gu", "e-g-rest", "e-att-qgo", "e-att-kvr", "e-att-v", "e-out-q6", "e-out-q4",
        "e-emb-q3", "e-U67", "e-U812"]
rows, skipped = [], []
for n in CAND:
    try:
        G, lo, hi = a25.g(n)
    except (SystemExit, FileNotFoundError):
        skipped.append(n)
        continue
    h = (math.log(hi) - math.log(lo)) / 2
    rows.append((n, G, lo, hi, h))
print("| file | G vs v2c-A | 95% CI | log half-width | largest resolvable G |")
print("|---|---|---|---|---|")
for n, G, lo, hi, h in rows:
    print(f"| {n} | {G:.3f} | [{lo:.3f}, {hi:.3f}] | {h:.4f} | {math.exp(-h):.4f} |")
hs = sorted(r[4] for r in rows)
med = hs[len(hs) // 2]
print(f"\n{len(rows)} comparisons; median half-width {med:.4f}, so a file must reach G <= {math.exp(-med):.4f} "
      f"(a {1 - math.exp(-med):.1%} gain) to resolve at median noise; range {hs[0]:.4f}-{hs[-1]:.4f}.")
if skipped:
    print("skipped (incomplete DV logs):", ", ".join(skipped))
