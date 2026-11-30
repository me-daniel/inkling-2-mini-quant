"""Amendment 27 note 2 closing check: does the encoders' absolute 1e-8 group skip ever fire on the BF16 gate_up weights?

    python -I scripts/eps-check.py > results/a27/eps-check.md

IQ3_XXS skips a 32-weight group and IQ2_S a 16-weight group when max |w| < 1e-8 (ggml-quants.c, GROUP_MAX_EPS_IQ3_XXS
and GROUP_MAX_EPS_IQ2_S). Only there can a per-expert multiplier change the codes beyond what free block scales absorb.
Counts groups below 1e-8, 1e-7 and 1e-6 per layer, and the smallest group max seen.
"""
from pathlib import Path

import gguf
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
r = gguf.GGUFReader(str(ROOT / "models/Inkling-2-Mini-BF16.gguf"))
TH = (1e-8, 1e-7, 1e-6)
print("# BF16 gate_up: groups the encoder's 1e-8 skip could hit\n")
print("Built by `scripts/eps-check.py`. Group max = max |w| over 32 (IQ3_XXS) or 16 (IQ2_S) consecutive input weights.\n")
print("| layer | groups of 32 | < 1e-8 | < 1e-7 | < 1e-6 | min max (32) | groups of 16 < 1e-8 | min max (16) |")
print("|---|---|---|---|---|---|---|---|")
tot = np.zeros(4, dtype=np.int64)
for t in r.tensors:
    if not t.name.endswith("ffn_gate_up_exps.weight"):
        continue
    l = int(t.name.split(".")[1])
    raw = t.data.view(np.uint16)
    c32, c16, n32 = np.zeros(3, dtype=np.int64), 0, 0
    m32 = m16 = np.inf
    for e in range(raw.shape[0]):
        w = np.abs((raw[e].astype(np.uint32) << 16).view(np.float32))
        g16 = w.reshape(-1, 16).max(axis=1)
        g32 = g16.reshape(-1, 2).max(axis=1)
        n32 += g32.size
        c32 += [int((g32 < th).sum()) for th in TH]
        c16 += int((g16 < 1e-8).sum())
        m32, m16 = min(m32, float(g32.min())), min(m16, float(g16.min()))
    tot += [n32, *c32]
    print(f"| {l} | {n32:,} | {c32[0]} | {c32[1]} | {c32[2]} | {m32:.3g} | {c16} | {m16:.3g} |", flush=True)
print(f"\nTotal: {tot[0]:,} groups of 32; below 1e-8: {tot[1]}, 1e-7: {tot[2]}, 1e-6: {tot[3]}.")
