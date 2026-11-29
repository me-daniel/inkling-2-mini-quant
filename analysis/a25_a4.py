"""Amendment 25 part 4 (fourth note): A4, scored once for the frozen candidate, v2c-A and UD.

    python -I analysis/a25_a4.py FROZEN   report (Markdown) into results/a25/a4.md via the run script

G = exp(sum_d w_d m_d / sum_d w_d), m_d the mean log chunk-KL ratio of domain d, w_d = n_docs_d / 12 (German may hold
fewer documents); the bootstrap resamples documents within each domain (10,000, seed 0) with the same weights.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from a18 import DOMAINS, PER_DOC, outcome  # noqa: E402
from maptable import parse  # noqa: E402

N_FULL = 12


def g_weighted(pairs: dict[str, tuple[np.ndarray, np.ndarray]], n_boot: int = 10000, seed: int = 0):
    """pairs: domain -> (KL of a, KL of b) per chunk, PER_DOC chunks per document. Returns (G, lo, hi)."""
    rng = np.random.default_rng(seed)
    logs = {d: np.log(a / b).reshape(-1, PER_DOC) for d, (a, b) in pairs.items()}
    w = {d: x.shape[0] / N_FULL for d, x in logs.items()}
    tw = sum(w.values())
    point = float(np.exp(sum(w[d] * x.mean() for d, x in logs.items()) / tw))
    acc = np.zeros(n_boot)
    for d, x in logs.items():
        idx = rng.integers(0, x.shape[0], size=(n_boot, x.shape[0]))
        acc += w[d] * x[idx].mean(axis=(1, 2))
    boots = np.exp(acc / tw)
    return point, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def ndocs() -> dict[str, int]:
    """Documents per built domain; German is built later (fifth note), so it may be missing for an interim report."""
    m = json.loads((ROOT / "results/a25/A4-manifest.json").read_text())
    return {d: len(m[d]) for d in DOMAINS if d in m}


def a4(name: str) -> dict[str, np.ndarray]:
    n, out = ndocs(), {}
    for d in n:
        r = parse(ROOT / f"logs/ppl-a4-{d}-{name}-P3.log")
        if r is None or len(r["per_chunk"]) != PER_DOC * n[d]:
            raise SystemExit(f"{d} {name}: no complete A4 log")
        out[d] = np.array(r["per_chunk"])
    return out


def fmt(t) -> str:
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def main() -> None:
    fz = sys.argv[1]
    n = ndocs()
    D = list(n)
    runs = {k: a4(k) for k in (fz, "v2c-A", "UD-IQ3_XXS")}
    final = len(D) == len(DOMAINS)
    L = [f"# Amendment 25 part 4: A4, scored once{'' if final else ' (INTERIM: German not built yet, no verdict)'}", "",
         f"Built by `analysis/a25_a4.py`. Frozen: {fz}. Documents per domain: "
         + ", ".join(f"{d} {n[d]}" for d in D) + f"; weight in G = documents / {N_FULL}.", "",
         "| comparison | G | registered reading |", "|---|---|---|"]
    gv = g_weighted({d: (runs[fz][d], runs["v2c-A"][d]) for d in D})
    gu = g_weighted({d: (runs[fz][d], runs["UD-IQ3_XXS"][d]) for d in D})
    tag = "" if final else "interim: "
    rv = tag + ("improvement over v2c-A confirmed" if gv[2] < 1 else "improvement over v2c-A not confirmed") + \
         ("; ≥ 3% closer" if gv[2] <= 0.97 else "")
    L.append(f"| {fz} vs v2c-A | {fmt(gv)} | {rv} |")
    L.append(f"| {fz} vs UD | {fmt(gu)} | {tag}{outcome(*gu, fz, 'UD-IQ3_XXS')} |")
    L.append(f"| v2c-A vs UD | {fmt(g_weighted({d: (runs['v2c-A'][d], runs['UD-IQ3_XXS'][d]) for d in D}))} | descriptive |")
    L += ["", "## Per domain (descriptive)", "", f"| domain | docs | mean KL {fz} | v2c-A | UD | {fz}/v2c-A | {fz}/UD |", "|---|---|---|---|---|---|---|"]
    for d in D:
        k = {x: runs[x][d] for x in runs}
        r = lambda a, b: float(np.exp(np.mean(np.log(k[a] / k[b]))))  # noqa: E731
        L.append(f"| {d} | {n[d]} | {k[fz].mean():.5f} | {k['v2c-A'].mean():.5f} | {k['UD-IQ3_XXS'].mean():.5f} | "
                 f"{r(fz, 'v2c-A'):.3f} | {r(fz, 'UD-IQ3_XXS'):.3f} |")
    print("\n".join(L))


if __name__ == "__main__":
    main()
