"""Amendment 23: the release's own NVFP4 down experts, repacked into a GGUF that scripts/splice.py can take from.

    python -I scripts/nvfp4-repack.py CHECKPOINT.safetensors OUT.gguf [--layers 0-19] [--proj down|gate_up|both]
                                      [--check DONOR.gguf] [--bf16 BF16.gguf]

Per layer L the checkpoint holds model.llm.layers.L.mlp.experts.w2_weight (uint8, two E2M1 codes per byte, low nibble
first; [128, 2304, 576]), w2_weight_scale (E4M3, one per 16 codes; [128, 2304, 72]), w2_weight_amax ([128]) and
w2_weight_outer_scale_denominator ([1]). The value of a weight is E2M1(code) * E4M3(block scale) * amax / denominator.
ggml's NVFP4 block is 4 UE4M3 scales then 32 code bytes per 64 weights (upstream's conversion/base.py _nvfp4_pack);
Inkling's per-expert multiplier goes into blk.L.ffn_down_exps.scale (F32, [128]). Nothing is re-rounded: the codes and
block-scale bits are copied, and the only arithmetic is amax / denominator in float32.

gate_up (w13_weight, [128, 2 x 1152, 1152]) is stored gate/up interleaved by row in the checkpoint; the converter
(conversion/inkling2.py) writes the even rows first, then the odd ones, and so does this script, so the NVFP4 tensor
has the BF16 GGUF's row order.

--check compares every written tensor's bytes with the donor's (e.g. Unsloth's UD-IQ3_XXS) and exits 1 on a mismatch.
--bf16 decodes every written tensor (E2M1 x E4M3 x multiplier, float32, rounded to bfloat16 by round-to-nearest-even)
and compares it with the BF16 GGUF's tensor bit for bit; exits 1 on any difference.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

import gguf


def pack(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """codes uint8 [rows, cols/2] (low nibble first), scales uint8 E4M3 bits [rows, cols/16] -> ggml NVFP4 bytes."""
    rows, nb = scales.shape
    v = codes.reshape(rows, nb, 8)
    vals = np.stack([v & 0x0F, v >> 4], axis=-1).reshape(rows, nb, 16)
    qs = (vals[:, :, :8] | (vals[:, :, 8:] << 4)).astype(np.uint8)
    d = (scales & 0x7F).reshape(rows, nb // 4, 4)
    return np.concatenate([d, qs.reshape(rows, nb // 4, 32)], axis=-1).reshape(rows, nb // 4 * 36)


E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


def e4m3(b: np.ndarray) -> np.ndarray:
    """Unsigned E4M3 bits (bias 7, no inf; 0x7F is NaN and never stored here) -> float32."""
    e, m = (b >> 3).astype(np.int32), (b & 7).astype(np.float32)
    return np.where(e == 0, m / 8 * 2.0 ** -6, (1 + m / 8) * np.exp2(e - 7)).astype(np.float32)


def unpack(blocks: np.ndarray) -> np.ndarray:
    """ggml NVFP4 bytes [rows, nb64 * 36] -> float32 [rows, nb64 * 64] without the per-expert multiplier."""
    rows = blocks.shape[0]
    b = blocks.reshape(rows, -1, 36)
    d, qs = e4m3(b[:, :, :4]), b[:, :, 4:].reshape(rows, -1, 4, 8)
    vals = np.concatenate([E2M1[qs & 0x0F], E2M1[qs >> 4]], axis=-1)  # per 16-block: low nibbles are weights 0-7
    return (vals * d[..., None]).reshape(rows, -1)


def to_bf16_bits(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_check(out: dict, path: str) -> bool:
    ref = {t.name: t for t in gguf.GGUFReader(path).tensors}
    ok = True
    for n, blocks in out.items():
        if not n.endswith(".weight"):
            continue
        mult, r = out[n.replace(".weight", ".scale")], np.asarray(ref[n].data).view(np.uint16)
        bad = sum(int(np.count_nonzero(to_bf16_bits(unpack(blocks[e]) * mult[e]) != r[e].reshape(blocks.shape[1], -1)))
                  for e in range(blocks.shape[0]))
        print(f"{'same' if bad == 0 else 'DIFF'} {n} vs BF16: {bad} of {r.size:,} values differ")
        ok &= bad == 0
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--layers", default="0-19")
    ap.add_argument("--proj", default="down", choices=("down", "gate_up", "both"))
    ap.add_argument("--check")
    ap.add_argument("--bf16")
    a = ap.parse_args()
    lo, hi = map(int, a.layers.split("-"))
    f = safe_open(a.checkpoint, "pt")  # numpy has no float8 dtype; the E4M3 scales are read as raw bytes via torch
    w = gguf.GGUFWriter(a.out, "inkling2_loop")
    out = {}
    projs = {"down": [("w2_weight", "ffn_down_exps")], "gate_up": [("w13_weight", "ffn_gate_up_exps")]}
    projs["both"] = projs["gate_up"] + projs["down"]
    for L in range(lo, hi + 1):
        for src, dst in projs[a.proj]:
            p = f"model.llm.layers.{L}.mlp.experts.{src}"
            codes, sc = f.get_tensor(p).numpy(), f.get_tensor(p + "_scale").view(torch.uint8).numpy()
            if np.any(sc & 0x80):
                sys.exit(f"{p}_scale: negative block scale, UE4M3 cannot hold it")
            if src == "w13_weight":  # de-interleave gate/up rows as the converter does
                order = np.concatenate([np.arange(0, codes.shape[1], 2), np.arange(1, codes.shape[1], 2)])
                codes, sc = codes[:, order], sc[:, order]
            blocks = np.stack([pack(codes[e], sc[e]) for e in range(codes.shape[0])])
            mult = (f.get_tensor(p + "_amax").float().numpy() / f.get_tensor(p + "_outer_scale_denominator").float().numpy()).astype(np.float32)
            out[f"blk.{L}.{dst}.weight"] = blocks
            out[f"blk.{L}.{dst}.scale"] = mult
            w.add_tensor(f"blk.{L}.{dst}.weight", blocks, raw_dtype=gguf.GGMLQuantizationType.NVFP4)
            w.add_tensor(f"blk.{L}.{dst}.scale", mult)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    if a.bf16:
        sys.exit(0 if bf16_check(out, a.bf16) else 1)
    if a.check:
        r = gguf.GGUFReader(a.check)
        donor = {t.name: t for t in r.tensors}
        bad = 0
        for n, arr in out.items():
            t = donor.get(n)
            mine = np.ascontiguousarray(arr).view(np.uint8).ravel()
            theirs = None if t is None else np.asarray(t.data).view(np.uint8).ravel()
            if theirs is None or mine.size != theirs.size or not np.array_equal(mine, theirs):
                bad += 1
                where = "missing" if theirs is None else ("size" if mine.size != theirs.size else int(np.flatnonzero(mine != theirs)[0]))
                print(f"DIFF {n}: {where}")
            else:
                print(f"same {n} ({mine.size:,} bytes)")
        print(f"{len(out) - bad} of {len(out)} tensors byte-identical to {Path(a.check).name}")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
