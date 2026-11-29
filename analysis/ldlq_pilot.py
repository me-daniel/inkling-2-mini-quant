"""Report of the offline error-feedback check (scripts/ldlq-pilot.py): logs/ldlq-pilot.jsonl (first version, no
per-row floor) and logs/ldlq-pilot2.jsonl (per-row floor). Values are J / tr(W H W^T) under H = G + 0.1 diag G on
amendment 26's calib-gen Grams; python -I analysis/ldlq_pilot.py"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
rows = {}
for f, ver in (("ldlq-pilot.jsonl", "unfloored"), ("ldlq-pilot2.jsonl", "floored")):
    for line in (ROOT / "logs" / f).read_text().splitlines():
        r = json.loads(line)
        key = (r["layer"], r["expert"])
        rows.setdefault(key, {"tokens": r["tokens"]})[r["init"] if r["init"] == "quant" else f"ldlq-{ver}"] = r
L = ["| layer | expert | tokens | today: start, refined | feedback, no floor: start, refined (gain) | feedback, floor: "
     "start, refined (rows kept of 2304) | refined, floor / today |", "|---|---|---|---|---|---|---|"]
for (l, e), v in sorted(rows.items()):
    q, u, g = v.get("quant"), v.get("ldlq-unfloored"), v.get("ldlq-floored")
    c = lambda r: f"{r['start_rel']:.4f}, {r['end_rel']:.4f}" if r else "n/a"  # noqa: E731
    L.append(f"| {l} | {e} | {v['tokens']:,} | {c(q)} (gain {q['ogain_end']:.3f}) | {c(u)}"
             + (f" (gain {u['ogain_end']:.3f})" if u else "") + f" | {c(g)}" + (f" ({g['kept_rows']})" if g else "")
             + f" | {g['end_rel'] / q['end_rel']:.3f} |" if q and g else " | n/a |")
print("# Error-feedback start, offline check\n\nBuilt by `analysis/ldlq_pilot.py`.\n\n" + "\n".join(L))
