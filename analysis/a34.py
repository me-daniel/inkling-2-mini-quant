"""Amendment 34: the 8.9G file (c1-F2) against Ora 2.6bpw, UD-IQ2_XXS and ISTA-IQ2_S on A5 (scripts/a33-a5-score.sh).

    python -I analysis/a34.py > results/a33/a5-confirm.md

Same estimator as analysis/a31.py: G = exp(weighted mean over domains of the mean per-chunk log KL ratio), weights german
1/2, others 1; paired bootstrap over documents within domains, 10,000, seed 0, 95% percentile. DV beside it (selection).
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from a31 import D, WEIGHT, fmt, g, kl  # noqa: E402

F = sys.argv[1] if len(sys.argv) > 1 else "c1-F2"  # 10 Dec: any candidate (c3-dn, a35-full)
RIVALS = [("ora-2.6bpw", "ora-2.6bpw", "Ora 2.6bpw", 8449059776), ("UD-IQ2_XXS", "UD-IQ2_XXS", "UD-IQ2_XXS", 8486237632),
          ("ista-IQ2_S", "ista-IQ2_S", "ISTA-IQ2_S", 8975863424)]
BYTES = (ROOT / f"models/{F}.gguf").stat().st_size
a33 = (ROOT / "results/a33/a33.md").read_text()
dv = dict(re.findall(rf"^\| {F} / ([\w.-]+) \| ([\d.]+ \[[\d.]+, [\d.]+\]) \| {F} closer", a33, re.M))
x = kl(F)
print(f"# A5 (document confirmation): {F} against the rivals\n")
print("Built by `analysis/a34.py` from `logs/ppl-a5-*-P3.log`. KL against Q8_0 logits, P = 3, -c 1024, 5 domains x 12 "
      "documents x 4 chunks; weights german 1/2. DV is the selection set the pick used; A5 never picked anything in the 9 GB work.\n")
print(f"| rival | size difference ({F} minus rival) | A5, registered weights | A5, German weight 1 | DV (selection) |\n|---|---|---|---|---|")
for log, key, label, b in RIVALS:
    y = kl(log)
    print(f"| {label} | {(BYTES - b) / 1e6:+.0f} MB | {fmt(g(x, y, WEIGHT))} | {fmt(g(x, y, {d: 1 for d in D}))} | {dv.get(key, '-')} |")
