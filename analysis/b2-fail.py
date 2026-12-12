"""Battery B2 (100 BFCL live_simple tool calls): why each wrong item failed (silent-zero's action/format split).

    python -I analysis/b2-fail.py NAME ...      (after analysis/battery_B.py has scored results/battery/B-NAME.jsonl)

Per wrong item, from the raw reply: wrong call (a parsed tool call that scored wrong); call as text (no parsed call,
but the content holds the model's call: the invoke tag or a JSON object naming a function; stock llama-server drops
it, as BFCL's parser drops silent-zero's near misses); announce-and-stop (no call and no JSON; the reasoning's last
200 characters plan the call, "call" or "do it", and the reply only says it will act); no call (the rest).
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results/battery"
CLASSES = ["right", "wrong call", "call as text", "announce-and-stop", "no call"]


def classify(rec: dict, ok: bool) -> str:
    if ok:
        return "right"
    if rec.get("tool_calls"):
        return "wrong call"
    text = rec.get("content") or ""
    if "<|content_invoke_tool" in text or re.search(r'\{\s*"name"\s*:', text):
        return "call as text"
    if re.search(r"\bcall\b|\bdo it\b", (rec.get("reasoning_content") or "")[-200:], re.I):
        return "announce-and-stop"
    return "no call"


def main(names: list[str]) -> None:
    sc = json.loads((RES / "B-scores.json").read_text())
    print("| file | " + " | ".join(CLASSES) + " |\n|---|" + "---|" * len(CLASSES))
    for n in names:
        recs = [json.loads(x) for x in (RES / f"B-{n}.jsonl").read_text().splitlines()]
        c = [classify(r, sc[n][r["id"]]) for r in recs if r["task"] == "B2"]
        print(f"| {n} | " + " | ".join(str(c.count(k)) for k in CLASSES) + " |")


if __name__ == "__main__":
    main(sys.argv[1:]) if len(sys.argv) > 1 else sys.exit(__doc__)
