"""Amendment 31: the confirmatory result on A5 (scripts/a31-a5-score.sh), as registered in notes 3 and 4.

    python -I analysis/a31.py > results/a31/a31.md
    python -I analysis/a31.py --selftest   (the estimator at equal weights reproduces a18's g_stat on DV for a30-r / UD)

G = exp(weighted mean over domains of the mean per-chunk log ratio of KL, a30-r over UD); weights german 1/2, others
1 (registered), and at German weight 1 beside it. Paired bootstrap over documents within domains (10,000, seed 0),
95% percentile interval. A chunk with a non-positive or non-finite KL for either file is dropped for both and counted.
Win rule: G <= 0.97 and upper bound < 1.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from a18 import DOMAINS, g_stat, outcome  # noqa: E402
from maptable import parse  # noqa: E402

D = DOMAINS  # a18's order (python, javascript, german, english, math): the bootstrap draws follow it
WEIGHT = {"python": 1, "javascript": 1, "german": 0.5, "english": 1, "math": 1}
PER_DOC, NDOC = 4, 12


def kl(name: str, prefix: str = "a5") -> dict[str, np.ndarray]:
    out = {}
    for d in D:
        r = parse(ROOT / f"logs/ppl-{prefix}-{d}-{name}-P3.log")
        if r is None or len(r["per_chunk"]) != PER_DOC * NDOC:
            raise SystemExit(f"{d} {name}: no complete {prefix} log")
        out[d] = np.array(r["per_chunk"], dtype=float)
    return out


def g(x: dict, y: dict, w: dict, n_boot: int = 10000, seed: int = 0) -> tuple[float, float, float, int]:
    """Returns (G, lo, hi, dropped chunks)."""
    rng = np.random.default_rng(seed)
    logs, dropped = {}, 0
    for d in w:
        ok = np.isfinite(x[d]) & np.isfinite(y[d]) & (x[d] > 0) & (y[d] > 0)
        dropped += int((~ok).sum())
        r = np.full(x[d].shape, np.nan)
        r[ok] = np.log(x[d][ok] / y[d][ok])
        logs[d] = r.reshape(-1, PER_DOC)
    tw = sum(w.values())
    point = float(np.exp(sum(w[d] * np.nanmean(v) for d, v in logs.items()) / tw))
    acc = np.zeros(n_boot)
    for d, v in logs.items():
        idx = rng.integers(0, v.shape[0], size=(n_boot, v.shape[0]))
        acc += w[d] * np.nanmean(v[idx], axis=(1, 2))
    boots = np.exp(acc / tw)
    return point, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), dropped


def fmt(t) -> str:
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def selftest() -> None:
    from a24 import dv
    x, y = dv("a30-r"), dv("UD-IQ3_XXS")
    mine = g(x, y, {d: 1 for d in D})[:3]
    ref = g_stat({d: (x[d], y[d]) for d in D})
    assert np.allclose(mine, ref, rtol=0, atol=1e-12), (mine, ref)
    print(f"selftest OK: {fmt(mine)} = a18 g_stat on DV")


def main() -> None:
    if "--selftest" in sys.argv:
        selftest()
        return
    x, y = kl("a30-r"), kl("UD-IQ3_XXS")
    reg = g(x, y, WEIGHT)
    one = g(x, y, {d: 1 for d in D})
    verdict = outcome(*reg[:3], "a30-r", "UD")
    L = ["# Amendment 31: a30-r vs UD-IQ3_XXS on A5 (confirmatory)", "",
         "Built by `analysis/a31.py` from `logs/ppl-a5-*-P3.log` (`scripts/a31-a5-score.sh`). KL against Q8_0 logits, P = 3, "
         "-c 1024, 5 domains x 12 documents x 4 chunks; weights german 1/2, others 1 (amendment 31 note 3).", "",
         f"- G(a30-r / UD), registered weights: {fmt(reg)}",
         f"- Rule (G <= 0.97 and upper bound < 1): {'met' if reg[0] <= 0.97 and reg[2] < 1 else 'not met'} ({verdict})",
         f"- G at German weight 1: {fmt(one)}{'' if (one[0] <= 0.97 and one[2] < 1) == (reg[0] <= 0.97 and reg[2] < 1) else ' (rule outcome differs from the registered weights)'}",
         f"- Chunks dropped (non-positive or non-finite KL): {reg[3]}", "",
         "| domain | weight | a30-r / UD | mean KL a30-r | mean KL UD |", "|---|---|---|---|---|"]
    L += [f"| {d} | {WEIGHT[d]} | {np.exp(np.mean(np.log(x[d] / y[d]))):.3f} | {x[d].mean():.5f} | {y[d].mean():.5f} |" for d in D]
    print("\n".join(L))


if __name__ == "__main__":
    main()
