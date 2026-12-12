"""Donor GGUF with a file's loop-control tensors stored as BF16 instead of F32 (amendment 35's size trim).

    python -I scripts/bf16-loop.py SRC.gguf OUT.gguf     then: splice.py SRC NEW --take OUT.gguf '<REGEX>' --verify

The loop_{q,k,v,ffn}_ctrl_{down,gain,forget} tensors in UD-IQ2_XXS are F32, but every value is a BF16 value (the low
16 bits are zero; 8 Dec check), so BF16 keeps the weights bit for bit and saves about 57 MB. Stops if any value is
not exact. loop_msg_query is not exact in BF16 and stays F32.
"""

import sys

import numpy as np

import gguf

REGEX = r"^blk\.\d+\.loop_(q|k|v|ffn)_ctrl_(down|gain|forget)\.weight$"


def main(src: str, out: str) -> None:
    import re
    rd = gguf.GGUFReader(src)
    sel = [t for t in rd.tensors if re.match(REGEX, t.name)]
    if not sel or any(t.tensor_type != gguf.GGMLQuantizationType.F32 for t in sel):
        sys.exit("STOP: no F32 loop-control tensors found")
    wr = gguf.GGUFWriter(out, arch="inkling2_loop")
    for t in sel:
        a = np.asarray(t.data, dtype=np.float32)
        bits = a.view(np.uint32)
        if np.any(bits & 0xFFFF):
            sys.exit(f"STOP: {t.name} holds values that BF16 cannot store exactly")
        wr.add_tensor(t.name, (bits >> 16).astype(np.uint16), raw_dtype=gguf.GGMLQuantizationType.BF16)
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file()
    wr.close()
    chk = {t.name: t for t in gguf.GGUFReader(out).tensors}
    for t in sel:
        c = chk[t.name]
        back = (np.asarray(c.data).view(np.uint16).astype(np.uint32) << 16).view(np.float32)  # reader gives BF16 as bytes
        if [int(x) for x in c.shape] != [int(x) for x in t.shape] or not np.array_equal(back, np.asarray(t.data)):
            sys.exit(f"STOP: re-read of {out} differs for {t.name}")
    print(f"{len(sel)} tensors, F32 {sum(int(t.n_bytes) for t in sel):,} B -> BF16 {sum(int(chk[t.name].n_bytes) for t in sel):,} B")


if __name__ == "__main__":
    main(*sys.argv[1:3]) if len(sys.argv) == 3 else sys.exit(__doc__)
