"""Amendment 25, third note: the frozen candidate with UD's same-type gate_up codes, on DV (diagnostic, never shipped).

    python -I analysis/a25-donor.py FROZEN
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a25 import fmt, g  # noqa: E402

fz, n = sys.argv[1], "a25-donor-gu"
base = (Path(__file__).resolve().parent.parent / "results/a25/donor-base.txt").read_text().splitlines()
d_c, d_ud, gu = g(n, fz), g(n, "UD-IQ3_XXS"), g("e-g-gu")
print("\n".join([
    "# Amendment 25, third note: UD's gate_up codes on the frozen candidate (diagnostic, never shipped)", "",
    f"Built by `analysis/a25-donor.py`. Base {fz}; {base[-1]}. DV, P = 3, chunk-level G with document bootstrap.", "",
    "| comparison | G | doc-level G |", "|---|---|---|",
    f"| donor vs {fz} | {fmt(d_c)} | {fmt(g(n, fz, doc=True))} |",
    f"| donor vs UD | {fmt(d_ud)} | {fmt(g(n, 'UD-IQ3_XXS', doc=True))} |",
    f"| {fz} vs UD | {fmt(g(fz, 'UD-IQ3_XXS'))} | {fmt(g(fz, 'UD-IQ3_XXS', doc=True))} |",
    f"| for reference: UD gate_up on v2c-A (e-g-gu) vs v2c-A | {fmt(gu)} | |", "",
    f"Share of the v2c-A donor gain that survives on {fz} (log ratio): {np.log(d_c[0]) / np.log(gu[0]):.2f}.",
    "Reading (registered before data): the donor-vs-UD row is the KL this byte layout would reach if our gate_up encoding "
    "matched UD's in the shared-type layers; it is the target for amendments 26 and 27, not a claim about any shipped file."]))
