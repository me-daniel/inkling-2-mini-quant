"""The v1.3 card figure: ours against Unsloth UD-IQ3_XXS on the registered test (amendment 31).

    .venv/bin/python -I scripts/fig_v13.py [--out figures]

Writes figures/v13-comparison.png and .svg in the style of scripts/figures.py (its helpers are reused). Nothing is
typed in. The overall ratio and its interval come from results/a31/a31.md, the exact-reference ratio from
results/a32/a32.md, the per-area ratios from the per-chunk KL in logs/ppl-a5-*-P3.log (read as analysis/a31.py reads
them, and checked against the table in a31.md), the file sizes from the "Files for scoring" line of CHANGELOG.md.

Per-area interval: paired bootstrap over the 12 documents of the area (10,000 resamples, seed 0, 95% percentile) on
the geometric mean ratio of per-chunk KL, the statistic of the a31.md table.
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "analysis"))
import a31  # noqa: E402
import figures as F  # noqa: E402
from figures import C, plt  # noqa: E402

OURS, REF = "a30-r", "UD-IQ3_XXS"
AREA = {"python": "Python code", "javascript": "JavaScript code", "german": "German Wikipedia",
        "english": "English Wikipedia", "math": "Maths papers (arXiv)"}
TRIPLE = r"(\d\.\d+) \[(\d\.\d+), (\d\.\d+)\]"


def registered() -> tuple[tuple[float, float, float], dict[str, float]]:
    """Overall ratio with its interval, and the per-area ratios, from results/a31/a31.md."""
    text = (ROOT / "results/a31/a31.md").read_text()
    g = tuple(float(v) for v in re.search(r"registered weights: " + TRIPLE, text).groups())
    rows = re.findall(r"^\| (\w+) \| [\d.]+ \| ([\d.]+) \|", text, flags=re.M)
    return g, {d: float(v) for d, v in rows}


def exact() -> tuple[float, float, float]:
    text = (ROOT / "results/a32/a32.md").read_text()
    return tuple(float(v) for v in re.search(r"exact reference, registered weights: " + TRIPLE, text).groups())


def sizes() -> tuple[int, int]:
    """Bytes of ours and of UD-IQ3_XXS, from the scoring record in CHANGELOG.md."""
    line = next(l for l in (ROOT / "CHANGELOG.md").read_text().splitlines() if l.startswith("- Files for scoring:"))
    ours = re.search(OURS + r" sha256 \S+ ([\d,]+) bytes", line).group(1)
    ref = re.search(REF + r" sha256 \S+ ([\d,]+) bytes", line).group(1)
    return int(ours.replace(",", "")), int(ref.replace(",", ""))


def area_ratio(x: np.ndarray, y: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """Geometric mean ratio of per-chunk KL with a paired bootstrap over documents."""
    logs = np.log(x / y).reshape(a31.NDOC, a31.PER_DOC)
    idx = np.random.default_rng(seed).integers(0, a31.NDOC, size=(n, a31.NDOC))
    b = np.exp(logs[idx].mean(axis=(1, 2)))
    return float(np.exp(logs.mean())), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def less(r: float) -> float:
    """A ratio ours/Unsloth as percent less drift."""
    return (1 - r) * 100


def fig_v13(out: Path) -> None:
    g, table = registered()
    x, y = a31.kl(OURS), a31.kl(REF)
    assert np.allclose(a31.g(x, y, a31.WEIGHT)[:3], g, atol=5e-4), "logs do not reproduce a31.md"
    areas = {d: area_ratio(x[d], y[d]) for d in a31.D}
    assert all(abs(areas[d][0] - table[d]) < 5e-4 for d in areas), "per-area ratios differ from a31.md"
    order = sorted(areas, key=lambda d: areas[d][0])
    rows = [("All five areas", g, True)] + [(AREA[d], areas[d], False) for d in order]
    ypos = [len(order) + 0.8] + list(range(len(order) - 1, -1, -1))

    fig, ax = F.new()
    for yi, (label, (r, lo, hi), overall) in zip(ypos, rows):
        v, a, b = less(r), less(hi), less(lo)  # a..b is the interval in percent less
        ax.barh(yi, v, height=0.62 if overall else 0.5, color=C["other"] if v < 0 else (C["ours"] if overall else C["ours"] + "b0"), zorder=3,
                linewidth=0)
        F.err(ax, yi, v, a, b, horizontal=True)
        tie = a < 0 < b
        text = f"{abs(v):.1f}% {'less' if v > 0 else 'more'}" + (", within the noise" if tie else "")
        ax.text(b + 0.5, yi, text, va="center", ha="left", fontsize=9 if overall else 8.5,
                fontweight="bold" if overall else "normal")
    ax.axvline(0, color=C["ref"], linewidth=1.8, zorder=5)
    top = ypos[0] + 0.62
    for x0, x1, ha, col, txt in ((0.4, 2.4, "left", C["ours_dark"], "ours closer to the original"),
                                 (-0.4, -2.4, "right", C["other"], "Unsloth closer")):
        ax.annotate("", xy=(x1, top + 0.55), xytext=(x0, top + 0.55),
                    arrowprops=dict(arrowstyle="-|>", color=col, linewidth=1.2, mutation_scale=8))
        ax.text(x1 + (0.4 if ha == "left" else -0.4), top + 0.55, txt, ha=ha, va="center", fontsize=8,
                fontweight="bold", color="#6a7eb9" if col == C["other"] else col)  # one shade darker to read as text
    sp = ax.spines["bottom"]
    ax.axhline((ypos[0] + ypos[1]) / 2, color=sp.get_edgecolor(), linewidth=sp.get_linewidth())
    ax.set_yticks(ypos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5, color=C["ink"])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_ylim(-0.6, top + 1.0)
    lo_x = min(less(r[1][2]) for r in rows)
    hi_x = max(less(r[1][1]) for r in rows)
    ax.set_xlim(min(lo_x - 1.5, -3), hi_x + 9)
    ax.xaxis.set_major_formatter(lambda v, _: "same" if v == 0 else f"{abs(v):g}% {'less' if v > 0 else 'more'}")
    ax.set_xlabel("Drift of ours from the original, compared with Unsloth's (KL, less is better)", fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="both", length=0, labelsize=8)
    ax.tick_params(axis="y", labelsize=8.5)

    ours_b, ref_b = sizes()
    e = exact()
    F.head(fig, f"Ours drifts {less(g[0]):.1f}% less from the original than Unsloth's UD-IQ3_XXS",
           f"KL measures how far a file's next-word predictions drift from the original model's (its Q8_0 build). "
           f"The test text was never used for any choice. {a31.NDOC} documents per area, lines are 95% intervals.",
           bottom=0.105)
    gb = f"{ours_b / 1e9:.2f} GB"
    both = f"Both files are {gb}" if gb == f"{ref_b / 1e9:.2f} GB" else f"Ours is {gb}, Unsloth's {ref_b / 1e9:.2f} GB"
    F.foot(fig, f"{both}; ours is {(ref_b - ours_b) / 1e6:.0f} MB smaller. \"All five areas\" counts German at half "
                f"weight, as fixed before the test.\nMeasured against the original's exact weights instead of "
                f"Q8_0: {less(e[0]):.1f}% less (95% interval {less(e[2]):.1f} to {less(e[1]):.1f}).")
    eng = fig.get_layout_engine()  # extra gap under the two-line subtitle
    x0, y0, w, h = eng.get()["rect"]
    eng.set(rect=(x0, y0, w, h - 0.045))
    F.save(fig, out, "v13-comparison")
    for label, (r, lo, hi), _ in rows:
        print(f"  {label}: ratio {r:.3f} [{lo:.3f}, {hi:.3f}] = {less(r):.1f}% less [{less(hi):.1f}, {less(lo):.1f}]")
    print(f"  exact reference: {e}; bytes ours {ours_b}, Unsloth {ref_b}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "figures")
    args = ap.parse_args()
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    F.apply()
    plt.rcParams.update({"savefig.bbox": "standard", "svg.hashsalt": "figures"})
    fig_v13(args.out)


if __name__ == "__main__":
    main()
