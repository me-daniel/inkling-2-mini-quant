"""Amendment 44, stage A: which attention tensors of UD-IQ1_S go to Q8_0 (from our Q8_0 reference) with the bytes that
storing its loop-control tensors as BF16 frees, staying at least MARGIN bytes under Ora 2.4bpw (the smaller rival).

    python -I scripts/a44-att.py   -> prints one regex for splice.py --take, then the plan on stderr

Order: all of attn_v, attn_k and attn_rel first (cheap; amendment 25 priced kv+rel best per byte), then the rest of the
attention projections (q, gate, output) from the lowest current type up, later layers first within a type, while
they fit. Every price is exact: Q8_0 bytes of the tensor minus its bytes in UD-IQ1_S.
"""

import re
import sys

import gguf
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType as Q

UD1, ORA = 7764293056, 7764270688
LOOP_FREED = 56623104  # F32 -> BF16 loop-control tensors (scripts/bf16-loop.py on UD-IQ1_S, 13 Dec)
MARGIN = 1_000_000
RANK = {"IQ3_XXS": 0, "Q4_K": 1, "Q5_K": 2, "Q6_K": 3}

budget = ORA - MARGIN - (UD1 - LOOP_FREED)
cands = []
for t in gguf.GGUFReader("models/UD-IQ1_S.gguf").tensors:
    m = re.match(r"blk\.(\d+)\.attn_(q|k|v|output|gate|rel)\.weight$", t.name)
    if m and t.tensor_type != Q.Q8_0:
        b, s = GGML_QUANT_SIZES[Q.Q8_0]
        cands.append((m[2], int(m[1]), t.tensor_type.name, int(t.n_elements) // b * s - int(t.n_bytes), t.name))
first = [c for c in cands if c[0] in ("v", "k", "rel")]
rest = sorted((c for c in cands if c[0] not in ("v", "k", "rel")), key=lambda c: (RANK[c[2]], -c[1]))
take, used = [], 0
for c in first + rest:
    if used + c[3] <= budget:
        take.append(c); used += c[3]
print("^(" + "|".join(re.escape(c[4]) for c in take) + ")$")
print(f"budget {budget:,} B, used {used:,} B, {len(take)} tensors to Q8_0:", file=sys.stderr)
for g in ("v", "k", "rel", "q", "gate", "output"):
    ls = sorted((c[1], c[2]) for c in take if c[0] == g)
    print(f"  attn_{g}: {ls}", file=sys.stderr)
