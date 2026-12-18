"""Case ids still to run: cases [FROM, TO) of each category's seed-0 order, minus those already finished (scored, no
error) in results/bfcl-inspect/NAME/*.eval. Prints them comma-separated (empty when nothing is left).

    python -I scripts/pod/todo_ids.py NAME FROM TO
"""
import glob
import json
import sys
from pathlib import Path

from inspect_ai.log import read_eval_log

ROOT = Path(__file__).resolve().parents[2]
name, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
done = {s.id for f in glob.glob(str(ROOT / f"results/bfcl-inspect/{name}/*.eval"))
        for s in (read_eval_log(f).samples or []) if s.scores and not s.error}
order = json.load(open(ROOT / "configs/bfcl-inspect-mt-order.json"))
print(",".join(i for c in sorted(order) for i in order[c][lo:hi] if i not in done))
