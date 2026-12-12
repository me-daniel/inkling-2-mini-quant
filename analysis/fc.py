"""Amendment 36: the card's chat line on the fresh chat set Fc, by amendment 33's registered statistic.

    python -I analysis/fc.py keep Fc-K              # after part K's reference: keep its token ids, so the 13 GB
                                                    # reference can be deleted
    python -I analysis/fc.py CAND RIVAL ... > results/a36/fc.md

Per conversation and file: mean KL to Q8_0 over the conversation's scored model-written tokens (thinking + reply, every
turn); equal weight per conversation; ratio = CAND's mean of conversation means / RIVAL's. CI: paired percentile
bootstrap over conversations, 90%, 10,000 resamples, seed 0, resampled within source strata. Level: CI inside
[1/1.05, 1.05]; closer: CI wholly below 1 (CHANGELOG, amendment 33 statistic, 5 Dec; amendment 36, 7 Dec).

Fc parts are scored with -c 1024, so only the second half of each chunk is scored (amendment 36 deviation). A
conversation starts at the first <|message_system|> after a non-system message (every Inkling template opens with
a system message). Conversations map to results/a36/manifest.json by order within each part; every fully contained
conversation's token count must match the manifest's, or the script stops.
"""

import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
classes = importlib.import_module("mt-tokens").classes
MAN = ROOT / "results/a36/manifest.json"
SYS, MSG = 200002, (200000, 200001, 200002, 200003)  # <|message_system|>; all <|message_*|> (tokenizer.json)
BAND = 1.05
PARTS = int(os.environ.get("FC_PARTS", "13"))  # 10 Dec trim: score parts 1..PARTS, reweight sources to the full set
LEVEL = float(os.environ.get("FC_LEVEL", "0.90"))  # 0.95 when parts 8-13 are a second look


def tok_path(part: str) -> Path:
    return ROOT / f"models/logits/tok-{part}.bin"


def keep(part: str) -> None:
    ref = ROOT / f"models/logits/ref-{part}-P3.kld"
    with ref.open("rb") as f:
        head = f.read(20)
        assert head[:8] == b"_logits_"
        n_ctx, _, n_chunk = np.frombuffer(head[8:], dtype=np.int32)
        body = f.read(4 * int(n_ctx) * int(n_chunk))
    assert len(body) == 4 * n_ctx * n_chunk
    tok_path(part).write_bytes(head + body)


def read_tokens(part: str) -> tuple[np.ndarray, int, int]:
    b = tok_path(part).read_bytes()
    n_ctx, _, n_chunk = np.frombuffer(b[8:20], dtype=np.int32)
    return np.frombuffer(b[20:], dtype=np.int32), int(n_ctx), int(n_chunk)


def conv_index(tok: np.ndarray) -> np.ndarray:
    """Per token: 0-based index of its conversation (a <|message_system|> after a non-system message starts one)."""
    out, c, role = np.empty(len(tok), dtype=np.int64), -1, None
    for i, t in enumerate(tok):
        if t in MSG:
            if t == SYS and role != SYS:
                c += 1
            role = t
        out[i] = max(c, 0)
    return out


def check_lengths(conv: np.ndarray, want: list[int], part: str) -> int:
    """Number of conversations seen; stops if a fully contained one differs from the manifest's token count."""
    seen = int(conv.max()) + 1
    got = np.bincount(conv, minlength=seen)
    if seen > len(want):
        sys.exit(f"STOP: {part}: {seen} conversations in the stream, {len(want)} in the manifest")
    for k in range(seen - 1):  # the last one may be cut by the final partial chunk
        # llama.cpp splits some words the HF tokenizer keeps whole (" minutes": 3 tokens vs 1; checked 10 Dec on
        # Fc-1/2), so the stream may run a few tokens long; a misaligned map would be off by hundreds. k = 0: BOS.
        if not 0 <= got[k] - want[k] <= max(16, want[k] // 50) + (k == 0):
            sys.exit(f"STOP: {part}: conversation {k} has {got[k]} tokens, manifest {want[k]}")
    return seen


def part_sums(part: str, rows: list[dict], names: list[str]) -> tuple[list[str], dict, np.ndarray, int]:
    """Per conversation of one part: ids, {name: summed written-token KL}, scored written-token count, written total."""
    tok, n_ctx, n_chunk = read_tokens(part)
    conv = conv_index(tok)
    seen = check_lengths(conv, [r["tokens"] for r in rows], part)
    cls, _ = classes(tok)
    written = np.isin(cls, (3, 4))
    sc = slice(n_ctx // 2 + 1, None)  # each scored position predicts the token after it
    w = written.reshape(n_chunk, n_ctx)[:, sc].ravel()
    cv = conv.reshape(n_chunk, n_ctx)[:, sc].ravel()[w]
    cnt = np.bincount(cv, minlength=seen).astype(np.float64)
    sums = {}
    for n in names:
        kl = np.fromfile(ROOT / f"logs/kld-tokens-{n}-{part}.f32", dtype=np.float32)
        if kl.size != w.size:
            sys.exit(f"STOP: {n} {part}: {kl.size} dumped positions, expected {w.size}")
        sums[n] = np.bincount(cv, weights=kl.astype(np.float64)[w], minlength=seen)
    return [r["id"] for r in rows[:seen]], sums, cnt, int(written.sum())


def boot(a: np.ndarray, b: np.ndarray, strata: np.ndarray, w: np.ndarray, n: int = 10_000,
         seed: int = 0) -> tuple[float, float, float]:
    """Weighted ratio of means a/b and its paired LEVEL percentile bootstrap CI, resampled within strata (stratum
    sizes stay fixed, so the source weights w do too)."""
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.flatnonzero(strata == s), size=(n, (strata == s).sum()))
                          for s in np.unique(strata)], axis=1)
    r = (a[idx] * w[idx]).sum(1) / (b[idx] * w[idx]).sum(1)
    t = (1 - LEVEL) / 2
    return (a * w).sum() / (b * w).sum(), float(np.quantile(r, t)), float(np.quantile(r, 1 - t))


def verdict(lo: float, hi: float) -> str:
    if hi < 1:
        return "closer" + (" (and level)" if lo > 1 / BAND else "")
    if lo > 1 / BAND and hi < BAND:
        return "level"
    return "further" if lo > 1 else "unresolved"


def main(names: list[str]) -> None:
    man = json.loads(MAN.read_text())
    rows = {}
    for r in man["Fc"]:
        rows.setdefault(r["file"].removesuffix(".txt"), []).append(r)
    ids, sums, cnt, w_all = [], {n: [] for n in names}, [], 0
    for part in [p for p in sorted(rows, key=lambda p: int(p.split("-")[1])) if int(p.split("-")[1]) <= PARTS]:
        i, s, c, w = part_sums(part, rows[part], names)
        ids += i
        cnt.append(c)
        w_all += w
        for n in names:
            sums[n].append(s[n])
    cnt = np.concatenate(cnt)
    keep_ = cnt > 0
    meta = {r["id"]: r for r in man["Fc"]}
    ids = [x for x, k in zip(ids, keep_) if k]
    mean = {n: np.concatenate(sums[n])[keep_] / cnt[keep_] for n in names}
    strata = np.array([meta[x]["source"] for x in ids])
    kind = np.array([meta[x]["kind"] for x in ids])
    full = {s: sum(r["source"] == s for r in man["Fc"]) / len(man["Fc"]) for s in set(strata)}
    assert len(full) == len({r["source"] for r in man["Fc"]}), "a source has no scored conversation"
    w = np.array([full[s] / (strata == s).mean() for s in strata])  # all ones when every part is scored
    out = ["# Fresh chat set Fc: the card's chat line (amendment 36)", "",
           "Built by `analysis/fc.py` from `KLD_TOKEN_DUMP` runs against Q8_0 at P = 3. Statistic and rule: "
           "amendment 33 (5 Dec); per-conversation mean KL over scored model-written tokens, equal weight per "
           f"conversation, paired bootstrap within source strata ({LEVEL:.0%}, 10,000, seed 0)."
           + (f" Parts 1-{PARTS} only, conversations reweighted to the full set's source mix (10 Dec)." if PARTS < 13 else ""), "",
           f"- Conversations: {len(man['Fc'])} in the set, {len(ids)} with scored written tokens; written tokens "
           f"scored {int(cnt.sum()):,} of {w_all:,} ({cnt.sum() / w_all:.0%}).", "",
           f"| file | mean of conversation means | {names[0]} / file [{LEVEL:.0%} CI] | reading |", "|---|---|---|---|"]
    out.append(f"| {names[0]} | {np.average(mean[names[0]], weights=w):.4f} | | |")
    for n in names[1:]:
        g, lo, hi = boot(mean[names[0]], mean[n], strata, w)
        out.append(f"| {n} | {np.average(mean[n], weights=w):.4f} | {g:.3f} [{lo:.3f}, {hi:.3f}] | {verdict(lo, hi)} |")
    out += ["", "By conversation kind (point ratios, no CI; diagnostics only):", "",
            "| kind | conversations | " + " | ".join(f"{names[0]} / {n}" for n in names[1:]) + " |",
            "|---|---|" + "---|" * (len(names) - 1)]
    for k in sorted(set(kind)):
        m = kind == k
        out.append(f"| {k} | {m.sum()} | " + " | ".join(f"{mean[names[0]][m].mean() / mean[n][m].mean():.3f}"
                                                      for n in names[1:]) + " |")
    print("\n".join(out))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "keep":
        keep(sys.argv[2])
    elif len(sys.argv) >= 3:
        main(sys.argv[1:])
    else:
        sys.exit(__doc__)
