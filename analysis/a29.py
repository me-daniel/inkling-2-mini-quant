"""Addendum H amendment 29: summary of scripts/a29-pilot.py (descriptive, decides nothing on its own).

    python -I analysis/a29.py results/a29/pilot.jsonl    report (Markdown)

Per arm, the held-out full error (both halves) as the geometric mean over experts of its ratio to UD's error on the same
expert and Gram, the in-sample ratio on the fitting Gram, the mean held-out output gain, and the same held-out numbers
after the per-expert scalars s_err and s_g1. Gate and up are reported separately for the arms fit on calib-gen.
"""
import json
import sys
from collections import defaultdict

import numpy as np


def main() -> None:
    rows = [json.loads(x) for x in open(sys.argv[1])]
    if any("skipped" in r for r in rows):
        sys.exit("STOP: skipped experts: " + ", ".join(f"{r['layer']}/{r['expert']} {r['arm']}" for r in rows if "skipped" in r))
    ud = {(r["layer"], r["expert"]): r for r in rows if r["arm"] == "UD"}
    by = defaultdict(list)
    for r in rows:
        by[(r["arm"], r["fit"])].append(r)

    def udv(r, gram_is_eval: bool, half: str):
        u = ud[(r["layer"], r["expert"])]
        # UD was scored with fit = calib-gen: its eval_scores are on calib-mixc and its fit_scores on calib-gen
        on_mixc = (r["fit"] == "keep-6-7-8-12-gen") == gram_is_eval
        return u["eval_scores" if on_mixc else "fit_scores"][half][0]

    def gm(v):
        return float(np.exp(np.mean(np.log(v))))

    out = ["# Amendment 29: refiner pilot with a held-out Gram (descriptive)", "",
           "Built by `analysis/a29.py`. Layers 6 and 7, four experts each. Error = tr(dW G dW^T) / tr(W G W^T); "
           "ratios to UD are geometric means over experts on the same Gram (below 1: lower error than UD).", "",
           "| arm | fit on | n | held-out / UD | in-sample / UD | held-out gain | s_err: held-out / UD, gain | s_g1: held-out / UD, gain |",
           "|---|---|---|---|---|---|---|---|"]
    for (arm, fit), rs in sorted(by.items(), key=lambda k: (k[0][1], k[0][0])):
        ho = gm([r["eval_scores"]["both"][0] / udv(r, True, "both") for r in rs])
        ins = gm([r["fit_scores"]["both"][0] / udv(r, False, "both") for r in rs])
        gain = np.mean([r["eval_scores"]["both"][1] for r in rs])
        sc = ["", ""]
        if "scaled_eval" in rs[0]:
            sc = [f"{gm([r['scaled_eval'][k]['both'][0] / udv(r, True, 'both') for r in rs]):.3f}, "
                  f"{np.mean([r['scaled_eval'][k]['both'][1] for r in rs]):.4f}" for k in ("s_err", "s_g1")]
        out.append(f"| {arm} | {fit.split('-')[-1]} | {len(rs)} | {ho:.3f} | {ins:.3f} | {gain:.4f} | {sc[0]} | {sc[1]} |")
    out += ["", "Per half, arms fit on calib-gen, held-out / UD:", "", "| arm | gate | up |", "|---|---|---|"]
    for (arm, fit), rs in sorted(by.items()):
        if fit == "keep-6-7-8-12-gen":
            out.append(f"| {arm} | " + " | ".join(f"{gm([r['eval_scores'][h][0] / udv(r, True, h) for r in rs]):.3f}"
                                                for h in ("gate", "up")) + " |")
    s = [r["scalars"]["s_err"] for r in rows if "scalars" in r]
    out += ["", f"s_err over arms and experts: min {min(s):.4f}, median {np.median(s):.4f}, max {max(s):.4f}."]
    print("\n".join(out))


if __name__ == "__main__":
    main()
