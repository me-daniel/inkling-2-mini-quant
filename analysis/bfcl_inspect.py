"""BFCL multi-turn on Ora's harness (amendment 43): accuracy per file and paired comparisons.

    .venv-inspect/bin/python -I analysis/bfcl_inspect.py NAME [NAME ...] > results/bfcl-inspect/report.md

Reads every inspect .eval log under results/bfcl-inspect/NAME/ (a pilot and its continuation may sit in separate logs;
a case id seen twice keeps its first finished score). A case with no score or an error counts as wrong. Overall =
correct / cases, as on Ora's card (200 per category there, so the same as the mean over categories). Pairs: every NAME
against the first, on the cases both ran: exact two-sided sign test on discordant cases and a paired bootstrap of the
difference in points (10,000 resamples over cases, stratified by category, seed 0, 95%).
"""

import glob
import sys
from math import comb
from pathlib import Path

import numpy as np
from inspect_ai.log import read_eval_log

ROOT = Path(__file__).resolve().parent.parent


def cases(name: str) -> dict[str, int]:
    out: dict[str, int] = {}
    finished: set[str] = set()  # an error stays wrong only until a retry of the same case finishes
    for f in sorted(glob.glob(str(ROOT / f"results/bfcl-inspect/{name}/*.eval"))):
        for s in read_eval_log(f).samples or []:
            if s.id in finished:
                continue
            ok = bool(s.scores) and not s.error
            v = next(iter(s.scores.values())).value if ok else 0
            out[s.id] = int(v == 1 or v == "C")
            if ok:
                finished.add(s.id)
    return out


def cat(i: str) -> str:
    return i.rsplit("_", 1)[0]


def sign_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2**n)


def boot(a: np.ndarray, b: np.ndarray, strata: np.ndarray, n: int = 10_000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    idx = np.concatenate([rng.choice(np.flatnonzero(strata == s), size=(n, (strata == s).sum()))
                          for s in np.unique(strata)], axis=1)
    d = (a[idx] - b[idx]).mean(1) * 100
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def main() -> None:
    names = sys.argv[1:]
    res = {n: cases(n) for n in names}
    cats = sorted({cat(i) for r in res.values() for i in r})
    out = ["# BFCL multi-turn, inspect_evals port (Ora's harness)", "",
           "Built by `analysis/bfcl_inspect.py`. Accuracy in points; errors and unscored cases count as wrong.", "",
           "| file | cases | overall | " + " | ".join(c.removeprefix("multi_turn_") for c in cats) + " |",
           "|---|---|---|" + "---|" * len(cats)]
    for n, r in res.items():
        per = [[v for i, v in r.items() if cat(i) == c] for c in cats]
        cell = [f"{100 * np.mean(p):.1f} ({len(p)})" if p else "-" for p in per]
        out.append(f"| {n} | {len(r)} | {100 * np.mean(list(r.values())):.1f} | " + " | ".join(cell) + " |")
    if len(names) > 1:
        out += ["", f"Paired against {names[0]} (cases both ran):", "",
                "| file | cases | difference, points [95% CI] | only this right / only first right | sign test p |",
                "|---|---|---|---|---|"]
        base = res[names[0]]
        for n in names[1:]:
            ids = sorted(set(base) & set(res[n]))
            a = np.array([res[n][i] for i in ids]); b = np.array([base[i] for i in ids])
            lo, hi = boot(a, b, np.array([cat(i) for i in ids]))
            w, l = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
            out.append(f"| {n} | {len(ids)} | {100 * (a.mean() - b.mean()):+.1f} [{lo:+.1f}, {hi:+.1f}] | {w} / {l} | {sign_p(w, l):.2f} |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
