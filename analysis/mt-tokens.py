"""Per-token KL on set Mt split by token class (Neon's test 1, reviews/2026-12-04-mt-neon.md point 1).

    python -I analysis/mt-tokens.py NAME ... > results/a33/mt-tokens.md

Reads the token ids from models/logits/ref-Mt-P3.kld and, per NAME, the raw float32 per-token KL that
`KLD_TOKEN_DUMP` (patch 0013) wrote to logs/kld-tokens-NAME-Mt.f32. Each scored position predicts the next token;
that token's class comes from the chat-template state of the token stream before it:
special (the predicted token is a template token), system, user, thinking (model, after <|content_thinking|>),
reply (model, after <|content_text|>). Chunks are consecutive slices of one token stream, so the state carries over
chunk boundaries. Ratios are of class means against the first NAME, with a chunk bootstrap (10,000, seed 0).
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SET = os.environ.get("SET", "Mt")  # amendment 36: SET=tools-B (or an Fc part) reads ref-SET and kld-tokens-NAME-SET
REF = ROOT / f"models/logits/ref-{SET}-P3.kld"
CLASSES = ["special", "system", "user", "thinking", "reply"]


def tokens() -> tuple[np.ndarray, int, int]:
    with REF.open("rb") as f:
        assert f.read(8) == b"_logits_"
        n_ctx, _, n_chunk = np.frombuffer(f.read(12), dtype=np.int32)
        return np.frombuffer(f.read(4 * n_ctx * n_chunk), dtype=np.int32), int(n_ctx), int(n_chunk)


def classes(tok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    added = json.loads((ROOT / "models/Inkling-2-Mini/tokenizer.json").read_text())["added_tokens"]
    special = {a["id"]: a["content"] for a in added if a["special"]}
    role, part, out = "system", "text", np.empty(len(tok), dtype=np.int8)
    pos, k = np.full(len(tok), -1, dtype=np.int64), 0  # pos: index of a written token within its model message
    for i, t in enumerate(tok):
        s = special.get(int(t))
        if s is not None:
            out[i] = 0
            if s.startswith("<|message_"):
                role, part, k = s[10:-2], "text", 0
            elif s.startswith("<|content_"):
                part = s[10:-2]
        elif role == "model":
            out[i] = 3 if part == "thinking" else 4
            pos[i], k = k, k + 1
        else:
            out[i] = 1 if role == "system" else 2
    return out, pos


def main() -> None:
    names = sys.argv[1:]
    tok, n_ctx, n_chunk = tokens()
    cls, pos = (a.reshape(n_chunk, n_ctx)[:, n_ctx // 2 + 1:] for a in classes(tok))  # of each predicted token
    kl = {n: np.fromfile(ROOT / f"logs/kld-tokens-{n}-{SET}.f32", dtype=np.float32).reshape(n_chunk, -1).astype(np.float64)
          for n in names}
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n_chunk, size=(10_000, n_chunk))
    out = ["# Set Mt, per-token KL by token class", "", "Built by `analysis/mt-tokens.py` from `KLD_TOKEN_DUMP` "
           "(patch 0013) runs; class = the predicted token's place in the chat template.", "",
           "| class | tokens | " + " | ".join(f"{n} mean KL" for n in names) + " | "
           + " | ".join(f"{n} / {names[0]} [95% CI]" for n in names[1:]) + " |",
           "|---|---|" + "---|" * (2 * len(names) - 1)]
    rows = [(None, "all"), ((3, 4), "written (thinking + reply)")] + list(enumerate(CLASSES))
    rows += [((pos >= 0) & (pos < 64), "written, first 64 of a model message"), (pos >= 256, "written, beyond 256")]
    for c, label in rows:
        m = np.ones_like(cls, dtype=bool) if c is None else c if isinstance(c, np.ndarray) else np.isin(cls, c)
        cnt = m.sum(1).astype(np.float64)
        if cnt.sum() == 0:
            continue
        sums = {n: (kl[n] * m).sum(1) for n in names}
        row = [label, f"{int(cnt.sum()):,}"] + [f"{sums[n].sum() / cnt.sum():.4f}" for n in names]
        for n in names[1:]:
            b = sums[n][idx].sum(1) / sums[names[0]][idx].sum(1)
            row.append(f"{sums[n].sum() / sums[names[0]].sum():.3f} [{np.quantile(b, 0.025):.3f}, {np.quantile(b, 0.975):.3f}]")
        out.append("| " + " | ".join(row) + " |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
