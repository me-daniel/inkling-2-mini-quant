"""Two descriptive checks from existing DV logs (amendment 27 note 2's review, points 1 and 8).

    python -I analysis/side_checks.py    report (Markdown)

1. Per-visit contrasts (amendment 25, layer 6): G between visit arms and the interaction log G(all) - sum_p log G(p),
   all against v2c-A, with one paired document bootstrap per domain (10,000 resamples, seed 0) carrying every arm.
2. Screening backtest: every file with a complete DV score, G against v2c-A on full DV and on a quarter of it (one
   chunk position per document, three documents per position in each domain, fixed by seed 1 and shared by all
   files). Reports rank agreement and, for each top-k on full DV, whether the screen's top-(k + 2) holds it.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from a18 import DOMAINS  # noqa: E402
from a24 import dv  # noqa: E402

BASE, N_BOOT = "v2c-A", 10000
ARMS = ("s-v1", "s-v2", "s-v3", "s-all")


def logs(name: str) -> dict[str, np.ndarray]:
    x, y = dv(name), dv(BASE)
    return {d: np.log(x[d] / y[d]).reshape(-1, 4) for d in DOMAINS}  # [document, chunk]


def visits() -> list[str]:
    L = {a: logs(a) for a in ARMS}
    rng = np.random.default_rng(0)
    acc = {a: np.zeros(N_BOOT) for a in ARMS}
    for d in DOMAINS:
        n = L[ARMS[0]][d].shape[0]
        idx = rng.integers(0, n, size=(N_BOOT, n))
        for a in ARMS:
            acc[a] += L[a][d][idx].mean(axis=(1, 2))
    point = {a: np.mean([L[a][d].mean() for d in DOMAINS]) for a in ARMS}
    boot = {a: acc[a] / len(DOMAINS) for a in ARMS}

    def ci(v: np.ndarray) -> str:
        return f"[{np.percentile(v, 2.5):+.4f}, {np.percentile(v, 97.5):+.4f}]"

    out = ["## 1. Per-visit contrasts (layer 6, paired document bootstrap)", "",
           "| contrast | log G | 95% CI | G |", "|---|---|---|---|"]
    for a, b in (("s-v1", "s-v2"), ("s-v2", "s-v3"), ("s-v1", "s-v3")):
        out.append(f"| {a} against {b} | {point[a] - point[b]:+.4f} | {ci(boot[a] - boot[b])} | {np.exp(point[a] - point[b]):.3f} |")
    inter = point["s-all"] - sum(point[a] for a in ARMS[:3])
    out.append(f"| all minus the sum of single visits | {inter:+.4f} | "
               f"{ci(boot['s-all'] - sum(boot[a] for a in ARMS[:3]))} | |")
    out += ["", f"Single-visit log G against v2c-A: " + ", ".join(f"{a} {point[a]:+.4f}" for a in ARMS) + "."]
    return out


def screen() -> list[str]:
    names = sorted(p.name[len("ppl-dv-python-"):-len("-P3.log")] for p in ROOT.glob("logs/ppl-dv-python-*-P3.log"))
    names = [n for n in names if n not in (BASE, "ref")]
    rng = np.random.default_rng(1)
    pos = {d: rng.permutation(np.arange(12) % 4) for d in DOMAINS}  # 3 documents per chunk position
    full, quart = {}, {}
    for n in names:
        try:
            L = logs(n)
        except SystemExit:
            continue
        full[n] = np.mean([L[d].mean() for d in DOMAINS])
        quart[n] = np.mean([L[d][np.arange(12), pos[d]].mean() for d in DOMAINS])
    ns = list(full)
    rf = {n: r for r, n in enumerate(sorted(ns, key=full.get))}
    rq = {n: r for r, n in enumerate(sorted(ns, key=quart.get))}
    x = np.array([rf[n] for n in ns], float); y = np.array([rq[n] for n in ns], float)
    rho = float(np.corrcoef(x, y)[0, 1])
    diff = np.array([quart[n] - full[n] for n in ns])
    out = ["## 2. Screening backtest (a quarter of DV against full DV, G against v2c-A)", "",
           f"Files: {len(ns)}. Spearman rank correlation {rho:.3f}. Quarter minus full log G: median abs "
           f"{np.median(np.abs(diff)):.4f}, max abs {np.max(np.abs(diff)):.4f}.", "",
           "| k | full-DV top k kept in the screen's top k + 2 |", "|---|---|"]
    for k in (1, 2, 3, 5):
        top = sorted(ns, key=full.get)[:k]; keep = set(sorted(ns, key=quart.get)[:k + 2])
        miss = [n for n in top if n not in keep]
        out.append(f"| {k} | {'yes' if not miss else 'no, misses ' + ', '.join(miss)} |")
    out += ["", "| file | full G | quarter G | rank full | rank quarter |", "|---|---|---|---|---|"]
    out += [f"| {n} | {np.exp(full[n]):.3f} | {np.exp(quart[n]):.3f} | {rf[n] + 1} | {rq[n] + 1} |" for n in sorted(ns, key=full.get)]
    return out


if __name__ == "__main__":
    print("\n".join(["# Side checks (descriptive)", "", "Built by `analysis/side_checks.py` from DV logs, P = 3.", ""]
                    + visits() + [""] + screen()))
