"""The 8.9G release (c1-F2) against Ora, ISTA-IQ2_S and UD-IQ2_XXS, from the existing reports and logs.

    python -I analysis/release9.py > results/a33/release.md

Documents (DV) and set M from results/a33/a33.md, chat written tokens from analysis/mt-tokens.py, battery B from
analysis/battery_B.py, BFCL multi-turn base from results/bfcl-mt/NAME/score/data_multi_turn.csv. Missing runs print "-".
"""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv/bin/python")
F = "c1-F2"
RIVALS = [("ora-2.6bpw", "ora", "Ora 2.6bpw"), ("ista-IQ2_S", "ista-IQ2_S", "ISTA-IQ2_S"), ("UD-IQ2_XXS", "UD-IQ2_XXS", "UD-IQ2_XXS"), ("c1", "c1", "the old 8.9G file")]
CI = r"([\d.]+ \[[\d.]+, [\d.]+\])"


def run(*a):
    return subprocess.run([PY, "-I", *a], cwd=ROOT, capture_output=True, text=True).stdout


a33 = (ROOT / "results/a33/a33.md").read_text()
dv = dict(re.findall(rf"^\| {F} / ([\w.-]+) \| {CI} \| {F} closer", a33, re.M))
m = {}
for r, v in re.findall(rf"^\| {F} / ([\w.-]+) \| {CI} \| 53 \|", a33, re.M):
    m[r] = v
mt = {}
for r, _, _ in RIVALS:
    row = next((x for x in run("analysis/mt-tokens.py", r, F).splitlines() if x.startswith("| written (")), "")
    mt[r] = row.split("|")[5].strip() if row else "-"
bat = run("analysis/battery_B.py")
head = next(x for x in bat.splitlines() if x.startswith("| task |"))
cols = [c.strip() for c in head.strip("|").split("|")]
brows = {}
for x in bat.splitlines():  # the first table only; battery_B.py prints a paired table after it
    if re.match(r"\| B\d \|", x):
        brows.setdefault(x.split("|")[1].strip(), [c.strip() for c in x.strip("|").split("|")])


def bfcl(n):
    p = ROOT / f"results/bfcl-mt/{n}/score/data_multi_turn.csv"
    return p.read_text().splitlines()[1].split(",")[3] if p.exists() else "-"


print(f"# The 8.9G release ({F}) against the 9 GB rivals\n\nBuilt by `analysis/release9.py`. Ratios are {F} / rival, chunk bootstrap 95%; below 1 means closer to Q8_0.\n")
print("| rival | documents (DV) | chat, model-written tokens (Mt) | model-written text (M) |\n|---|---|---|---|")
for r, _, label in RIVALS:
    print(f"| {label} | {dv.get(r, '-')} | {mt[r]} | {m.get(r, '-')} |")
print("\nBattery B (items right) and BFCL multi-turn base (100 cases, official parsing):\n")
names = [("q8", "Q8_0"), ("F2", "this file")] + [(b, label) for _, b, label in RIVALS]
print("| task | n | " + " | ".join(label for _, label in names) + " |\n|---|---|" + "---|" * len(names))
for t, label in [("B1", "math (GSM8K)"), ("B2", "tool calls (BFCL live_simple)"), ("B3", "code (MBPP+)"), ("B4", "JSON schema")]:
    r = brows.get(t)
    print(f"| {label} | {r[1] if r else '-'} | " + " | ".join(r[cols.index(n)] if r and n in cols else "-" for n, _ in names) + " |")
print("| BFCL multi-turn base | 100 | " + " | ".join(bfcl(n) for n, _ in names) + " |")


# Paired per-item test (exact McNemar, two-sided) of this file against each rival on the two tool tasks.
import json
from math import comb


def mcnemar(ours, theirs):
    b = len(ours - theirs); c = len(theirs - ours); n = b + c
    p = min(1, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1
    return f"{b} / {c}, p = {p:.2f}"


def bfcl_right(n):
    p = ROOT / f"results/bfcl-mt/{n}/score/inkling-local-FC/multi_turn/BFCL_v4_multi_turn_base_score.json"
    if not p.exists():
        return None
    failed = {json.loads(x)["id"] for x in p.read_text().splitlines()[1:]}
    return {f"multi_turn_base_{i}" for i in range(200)} - failed  # ids of the 100 run cases are a subset; only differences matter


scores = json.loads((ROOT / "results/battery/B-scores.json").read_text())
b2 = lambda n: {i for i, ok in scores.get(n, {}).items() if i.startswith("live_simple_") and ok}
print("\nPaired tool-call tests (items only this file got right / only the rival got right, exact McNemar):\n")
print("| rival | simple tool calls (100) | BFCL multi-turn base (100) |\n|---|---|---|")
for n, label in [("q8", "Q8_0")] + [(b, label) for _, b, label in RIVALS if b != "c1"]:
    mt_o, mt_r = bfcl_right("F2"), bfcl_right(n)
    print(f"| {label} | {mcnemar(b2('F2'), b2(n)) if n in scores else '-'} | {mcnemar(mt_o, mt_r) if mt_o and mt_r else '-'} |")
