"""Byte-compare the tensors whose names match REGEX in two GGUF files.

    python -I scripts/tensor-eq.py A.gguf B.gguf REGEX

Prints one line per differing tensor and a summary "equal N of M"; exit 0 either way (a report, not a gate).
"""
import re
import sys

import numpy as np

import gguf

a, b, rx = sys.argv[1], sys.argv[2], re.compile(sys.argv[3])
A = {t.name: t for t in gguf.GGUFReader(a).tensors if rx.search(t.name)}
B = {t.name: t for t in gguf.GGUFReader(b).tensors if rx.search(t.name)}
eq = 0
for n in sorted(A):
    if n not in B:
        print(f"{n}: missing in {b}")
    elif A[n].tensor_type != B[n].tensor_type:
        print(f"{n}: type {A[n].tensor_type.name} vs {B[n].tensor_type.name}")
    elif np.array_equal(np.asarray(A[n].data).view(np.uint8), np.asarray(B[n].data).view(np.uint8)):
        eq += 1
    else:
        print(f"{n}: bytes differ")
print(f"equal {eq} of {len(A)} ({a} vs {b}, /{rx.pattern}/)")
