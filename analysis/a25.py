"""Addendum H amendment 25: gap split, price list, v3 candidates and the per-visit test, all on DV against v2c-A.

    python -I analysis/a25.py select   two candidate edit lists, one per line (for scripts/a25.sh)
    python -I analysis/a25.py noop     exit 0 if s-noop reproduces v2c-A within 1e-5 mean KL per domain
    python -I analysis/a25.py prices   parts 1-2 and the predicted candidates, before the candidates are scored
    python -I analysis/a25.py          report (Markdown)

G and its CI as analysis/a24.py (chunk level, as registered); document-level G (4 chunks summed per document, fewer
roundings of the telescoped chunk values) is printed beside it. File bytes come from results/a25/bytes.txt (the
spliced files, `stat`); U's delta is the sum of its pairs' measured deltas.
"""

import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
from a18 import DOMAINS, g_stat, outcome  # noqa: E402
from a24 import dv  # noqa: E402
from maptable import parse  # noqa: E402

BASE = "v2c-A"
BASE_BYTES, UD_BYTES = 11_566_715_008, 11_663_310_784
FILE = {"U": "b-U", **{e: f"e-{e}" for e in ("att-qgo", "att-kvr", "att-v", "out-q6", "out-q4", "emb-q3", "U67", "U812")}}
ATOMS = {"U": {"U67", "U812"}, "att-kvr": {"att-v", "att-kr"}}  # for the "differs in at least two edits" rule


def g(a: str, b: str = BASE, doc: bool = False) -> tuple[float, float, float]:
    x, y = dv(a), dv(b)
    if doc:
        x = {d: v.reshape(-1, 4).mean(1).repeat(4) for d, v in x.items()}
        y = {d: v.reshape(-1, 4).mean(1).repeat(4) for d, v in y.items()}
    return g_stat({d: (x[d], y[d]) for d in DOMAINS})


def sizes() -> dict[str, int]:
    p = ROOT / "results/a25/bytes.txt"
    return {n: int(b) for b, n in (line.split() for line in p.read_text().splitlines())} if p.exists() else {}


def deltas() -> dict[str, int]:
    s = sizes()
    d = {e: s[f] - BASE_BYTES for e, f in FILE.items() if f in s}
    d["U"] = d["U67"] + d["U812"]
    return d


def combos() -> list[tuple[float, int, tuple[str, ...]]]:
    lg = {e: np.log(g(f)[0]) for e, f in FILE.items()}
    dl = deltas()
    out = []
    for u, o, kv, *rest in itertools.product([(), ("U67",), ("U812",), ("U",)], [(), ("out-q6",), ("out-q4",)],
                                            [(), ("att-v",), ("att-kvr",)], *[[(), (e,)] for e in ("att-qgo", "emb-q3")]):
        es = tuple(x for part in (u, o, kv, *rest) for x in part)
        b = BASE_BYTES + sum(dl[e] for e in es)
        if es and b <= UD_BYTES:
            out.append((float(sum(lg[e] for e in es)), b, es))
    return sorted(out)


def atoms(es: tuple[str, ...]) -> set[str]:
    return set().union(*(ATOMS.get(e, {e}) for e in es))


def select() -> list[tuple[str, ...]]:
    cs = combos()
    best = cs[0][2]
    second = next(c[2] for c in cs[1:] if len(atoms(c[2]) ^ atoms(best)) >= 2)
    return [best, second]


def noop() -> bool:
    for d in DOMAINS:
        a, b = parse(ROOT / f"logs/ppl-dv-{d}-s-noop-P3.log"), parse(ROOT / f"logs/ppl-dv-{d}-{BASE}-P3.log")
        if a is None or abs(a["mean_kl"] - b["mean_kl"]) > 1e-5:
            return False
    return True


def fmt(t: tuple[float, float, float]) -> str:
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def main() -> None:
    if sys.argv[1:] == ["select"]:
        print("\n".join(" ".join(es) for es in select()))
        return
    if sys.argv[1:] == ["noop"]:
        sys.exit(0 if noop() else 1)
    s, dl = sizes(), deltas()
    L = ["# Amendment 25: gap split, price list, v3 candidates, per-visit test", "", "Built by `analysis/a25.py`. DV, P = 3; G against v2c-A (chunk level, registered) and document level.", "",
         "## 1. Where the gap to UD sits (donor tensors, never shipped)", "", "| file | G | doc-level G |", "|---|---|---|"]
    parts = {"e-g-att": "UD attention", "e-g-gu": "UD gate_up + scales", "e-g-rest": "UD output, token_embd, downs 20-23", "UD-IQ3_XXS": "UD (all three)"}
    for f, label in parts.items():
        L.append(f"| {label} | {fmt(g(f))} | {fmt(g(f, doc=True))} |")
    inter = np.log(g("UD-IQ3_XXS")[0]) - sum(np.log(g(f)[0]) for f in list(parts)[:3])
    L += ["", f"Interaction, log G(UD) minus the sum of the three: {inter:+.4f}.", "",
          "## 2. Price list (own tensors, single edits on v2c-A)", "", "| edit | bytes vs v2c-A | G | doc-level G |", "|---|---|---|---|"]
    for e, f in FILE.items():
        L.append(f"| {e} | {dl[e] / 1e6:+.1f} MB | {fmt(g(f))} | {fmt(g(f, doc=True))} |")
    if sys.argv[1:] == ["prices"]:
        ud = g("UD-IQ3_XXS")[0]
        L += ["", "## Predicted combinations at UD's limit (sum of single log G; top 8)", "",
              "| edits | bytes | bytes left | predicted G vs v2c-A | predicted G vs UD |", "|---|---|---|---|---|"]
        for lg, b, es in combos()[:8]:
            L.append(f"| {' '.join(es)} | {b:,} | {UD_BYTES - b:,} | {np.exp(lg):.3f} | {np.exp(lg) / ud:.3f} |")
        L += ["", f"Selected by rule: {' / '.join(' '.join(es) for es in select())}."]
        print("\n".join(L))
        return
    L += ["", "## 3. Candidates (UD's byte limit, best predicted, then the best differing in two edits)", "",
          "| build | edits | bytes | predicted G | measured G | observed − predicted log G | margin rule |", "|---|---|---|---|---|---|---|"]
    pred = {es: (lg, b) for lg, b, es in combos()}
    passing = []
    for i, es in enumerate(select(), 1):
        n = f"a25-c{i}"  # not "c1": that is the 8.9 GB release, whose DV logs exist
        lg, _ = pred[es]
        m, b_real = g(n), s[n]  # measured bytes of the spliced file; no fallback to the prediction
        rule = outcome(*m, n, BASE) if b_real <= UD_BYTES else "ineligible: over UD's limit"
        if rule == f"{n} closer":
            passing.append((m[0], n))
        L.append(f"| {n} | {' '.join(es)} | {b_real:,} | {np.exp(lg):.3f} | {fmt(m)} | {np.log(m[0]) - lg:+.4f} | {rule} |")
    sha = dict(reversed(line.split()) for line in (ROOT / "results/a25/sha256.txt").read_text().splitlines())
    L += ["", "Margin rule (registered): file bytes at most UD's, G ≤ 0.97 and upper bound below 1. The lowest measured passing build is frozen; A4 waits for the owner.", "",
          f"Frozen: {min(passing)[1]} (sha256 {sha[min(passing)[1]]})" if passing else "No v3 at UD's size.", "",
          "## 5. Per-visit test, layer 6 gate_up IQ2_S → refined IQ3_XXS (descriptive)", "",
          f"No-op slot build reproduces v2c-A within 1e-5 per domain: {'yes' if noop() else 'NO'}.", "", "| arm | G | doc-level G |", "|---|---|---|"]
    for n, label in [("s-v1", "visit 1 only"), ("s-v2", "visit 2 only"), ("s-v3", "visit 3 only"), ("s-all", "all three visits")]:
        L.append(f"| {label} | {fmt(g(n))} | {fmt(g(n, doc=True))} |")
    ratio = np.log(g("s-all")[0]) / sum(np.log(g(n)[0]) for n in ("s-v1", "s-v2", "s-v3"))
    L += ["", f"log G(all) / sum of the three visits' log G: {ratio:.3f} (1 = additive over visits)."]
    print("\n".join(L))


if __name__ == "__main__":
    main()
