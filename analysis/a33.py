"""Amendment 33: the 9 GB tier on DV (and T1/T2, descriptive).

    python -I analysis/a33.py > results/a33/a33.md

DV: per domain mean KL against Q8_0 (P = 3, -c 1024, 48 chunks), G = exp(mean over domains of the per-domain mean log
chunk ratio) with analysis/a18.py's document bootstrap (4 chunks per document, 10,000 resamples, seed 0), as
analysis/a23-dv.py. Files and pairs without complete logs are listed as missing, not dropped silently.
T1 / T2: mean KL from logs/ppl-final-<name>-<set>-P3.log, ratio of means only (descriptive).
"""

import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from a18 import DOMAINS, g_stat, outcome  # noqa: E402
from maptable import parse  # noqa: E402

NAMES = ["UD-IQ2_XXS", "ora-2.6bpw", "c1", "c1-A", "m0rk-A", "a33-p-nf", "a33-p-f", "a33-p-ud", "a30-r", "UD-IQ3_XXS", "m0rk-A-udne", "m0rk-A-uddn", "abenzerps-IQ2_XS", "a33-p-dn-g", "a33-p-dn-nf", "a33-p-dn-ud", "m0rk-A-udgu", "m0rk-A-p46",
         "a33-p-gen0", "a33-p-mix0", "ista-IQ2_S", "m0rk-A-udgu-negen", "m0rk-A-udgu-dn4-gen", "a33-fa-ggml",
         "a33-fa-uds", "a33-fa-gen", "c1-b3p", "c1-b3-n21p", "c1-b3-swap", "c1-F1", "c1-F2", "c1-F3"] + [f"c1-b{i}" for i in range(5)] + ["a35-p-udr", "UD-lb16", "a35-full", "c2-att", "c3-dn", "UD-IQ1_S", "ora-2.4bpw", "a41-k1", "a44-att", "a44-ref"]
PAIRS = [("ora-2.6bpw", "UD-IQ2_XXS"), ("c1-A", "UD-IQ2_XXS"), ("c1-A", "ora-2.6bpw"), ("m0rk-A", "UD-IQ2_XXS"),
         ("a33-p-nf", "m0rk-A"), ("a33-p-f", "m0rk-A"), ("a33-p-ud", "m0rk-A"), ("a33-p-nf", "a33-p-ud"),
         ("a33-p-f", "a33-p-ud"), ("a33-p-nf", "a33-p-f"), ("a30-r", "UD-IQ3_XXS"),
         ("m0rk-A-udne", "m0rk-A"), ("m0rk-A-uddn", "m0rk-A"),
         ("abenzerps-IQ2_XS", "UD-IQ2_XXS"), ("a33-p-nf", "abenzerps-IQ2_XS"),
         ("a33-p-dn-g", "m0rk-A"), ("a33-p-dn-nf", "m0rk-A"), ("a33-p-dn-ud", "m0rk-A"), ("a33-p-dn-g", "a33-p-dn-ud"),
         ("a33-p-dn-nf", "a33-p-dn-ud"), ("a33-p-dn-g", "a33-p-dn-nf"),
         ("m0rk-A-udgu", "m0rk-A"), ("m0rk-A-udgu", "UD-IQ2_XXS"), ("m0rk-A-p46", "m0rk-A"),
         ("a33-p-gen0", "a33-p-nf"), ("a33-p-mix0", "a33-p-gen0"), ("a33-p-mix0", "a33-p-nf"),
         ("c1-A", "ista-IQ2_S"), ("ista-IQ2_S", "UD-IQ2_XXS"), ("m0rk-A-udgu-negen", "m0rk-A-udgu"),
         ("m0rk-A-udgu-dn4-gen", "m0rk-A-udgu"), ("a33-fa-uds", "a33-fa-ggml"), ("a33-fa-gen", "a33-fa-ggml"),
         ("c1-b0", "c1-A")] + [(f"c1-b{i}", f"c1-b{i - 1}") for i in range(1, 5)] \
        + [(f"c1-b{i}", r) for i in range(5) for r in ("ora-2.6bpw", "ista-IQ2_S", "UD-IQ2_XXS")] \
        + [("c1-b3p", "c1-b3"), ("c1-b3p", "ora-2.6bpw"), ("c1-b3p", "ista-IQ2_S"), ("c1-b3p", "UD-IQ2_XXS")] \
        + [("c1-b3-n21p", "c1-b3p"), ("c1-b3-swap", "c1-b3p"), ("c1-F2", "c1-F1"), ("c1-F2", "c1-F3"), ("c1-F2", "c1")] \
        + [(f, r) for f in ("c1-F1", "c1-F2", "c1-F3") for r in ("c1-b4", "ora-2.6bpw", "ista-IQ2_S", "UD-IQ2_XXS")] \
        + [("a35-p-udr", "UD-IQ2_XXS"), ("a35-p-udr", "ora-2.6bpw"), ("UD-lb16", "UD-IQ2_XXS"),
           ("a35-full", "UD-IQ2_XXS"), ("a35-full", "ora-2.6bpw"), ("a35-full", "c1-F2"),
           ("c2-att", "c1-F2"), ("c2-att", "UD-IQ2_XXS"), ("c2-att", "ora-2.6bpw"),
           ("c3-dn", "c2-att"), ("c3-dn", "c1-F2"), ("c3-dn", "UD-IQ2_XXS"), ("c3-dn", "ora-2.6bpw"),
           ("a41-k1", "UD-IQ1_S"), ("a41-k1", "ora-2.4bpw"), ("ora-2.4bpw", "UD-IQ1_S"), ("a41-k1", "a35-full"),
           ("a44-att", "UD-IQ1_S"), ("a44-att", "ora-2.4bpw"), ("a44-ref", "UD-IQ1_S"), ("a44-ref", "ora-2.4bpw"), ("a44-ref", "a44-att")]  # amendments 35, 38, 39, 41


def chunks(name: str, d: str):
    p = ROOT / f"logs/ppl-dv-{d}-{name}-P3.log"
    r = parse(p) if p.exists() else None
    return np.array(r["per_chunk"]) if r is not None and len(r["per_chunk"]) == 48 else None


def mean_kl(name: str, s: str):
    p = ROOT / f"logs/ppl-final-{name}-{s}-P3.log"
    m = re.search(r"Mean\s+KLD:\s+([\d.]+)", p.read_text(errors="replace")) if p.exists() else None
    return float(m.group(1)) if m else None


def main() -> None:
    kl = {(n, d): chunks(n, d) for n in NAMES for d in DOMAINS}
    have = [n for n in NAMES if all(kl[n, d] is not None for d in DOMAINS)]
    out = ["# Amendment 33: the 9 GB tier on DV", "", "Built by `analysis/a33.py`. Mean KL against Q8_0, P = 3.", "",
           "| file | " + " | ".join(DOMAINS) + " |", "|---|" + "---|" * len(DOMAINS)]
    out += [f"| {n} | " + " | ".join(f"{kl[n, d].mean():.5f}" for d in DOMAINS) + " |" for n in have]
    miss = [n for n in NAMES if n not in have]
    if miss:
        out += ["", "No complete DV logs yet: " + ", ".join(miss) + "."]
    out += ["", "| a / b | G [95% CI] | outcome (amendment 18 bands) | per domain |", "|---|---|---|---|"]
    for a, b in PAIRS:
        if a in have and b in have:
            g, lo, hi = g_stat({d: (kl[a, d], kl[b, d]) for d in DOMAINS})
            per = ", ".join(f"{d} {np.exp(np.mean(np.log(kl[a, d] / kl[b, d]))):.3f}" for d in DOMAINS)
            out.append(f"| {a} / {b} | {g:.3f} [{lo:.3f}, {hi:.3f}] | {outcome(g, lo, hi, a, b)} | {per} |")
    out += ["", "## T1, T2, M and Mt (descriptive mean KL; T2 = reasoning traces and M = chat replies, both written by the "
            "Q8_0 reference; Mt = M with its prompts in the chat template)", "", "| file | T1 | T2 | M | Mt |", "|---|---|---|---|---|"]
    for n in NAMES:
        v = [mean_kl(n, s) for s in ("T1", "T2", "M", "Mt")]
        if any(x is not None for x in v):
            out.append(f"| {n} | " + " | ".join("" if x is None else f"{x:.5f}" for x in v) + " |")
    for s in ("M", "Mt"):
        mk = {}
        for n in NAMES:
            p = ROOT / f"logs/ppl-final-{n}-{s}-P3.log"
            r = parse(p) if p.exists() else None
            if r is not None and r["per_chunk"]:
                mk[n] = np.array(r["per_chunk"])
        rows = []
        for a, b in PAIRS:
            if a in mk and b in mk and len(mk[a]) == len(mk[b]):
                g, lo, hi = g_stat({s: (mk[a], mk[b])}, per_doc=1)  # chunk bootstrap: replies run across chunks
                rows.append(f"| {a} / {b} | {g:.3f} [{lo:.3f}, {hi:.3f}] | {len(mk[a])} |")
        if rows:
            out += ["", f"Set {s}, paired (geometric mean of chunk ratios, chunk bootstrap, 10,000 resamples, seed 0):", "",
                    "| a / b | G [95% CI] | chunks |", "|---|---|---|"] + rows
    print("\n".join(out))


if __name__ == "__main__":
    main()
