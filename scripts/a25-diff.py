"""Amendment 25, part 1: tensor-by-tensor comparison of two GGUFs (names, types, shapes, sha256 of the raw bytes),
grouped by tensor role (blk.N. stripped). Prints groups that differ and the byte totals of each side.

    python -I scripts/a25-diff.py A.gguf B.gguf
"""
import collections
import hashlib
import re
import sys

import numpy as np

import gguf

a, b = ({t.name: t for t in gguf.GGUFReader(p).tensors} for p in sys.argv[1:3])
groups = collections.defaultdict(lambda: [0, 0, 0, 0])  # differing tensors, same tensors, bytes A, bytes B
for n in sorted(set(a) | set(b)):
    g = re.sub(r"^blk\.\d+\.", "", n)
    ta, tb = a.get(n), b.get(n)
    h = lambda t: None if t is None else (t.tensor_type.name, tuple(t.shape), hashlib.sha256(np.asarray(t.data).view(np.uint8).tobytes()).hexdigest())  # noqa: E731
    same = h(ta) == h(tb)
    groups[g][0 if not same else 1] += 1
    groups[g][2] += 0 if ta is None else int(ta.n_bytes)
    groups[g][3] += 0 if tb is None else int(tb.n_bytes)
print("| group | differing | same | bytes A | bytes B | B - A |\n|---|---|---|---|---|---|")
for g, (d, s, x, y) in sorted(groups.items()):
    if d:
        print(f"| {g} | {d} | {s} | {x:,} | {y:,} | {y - x:+,} |")
tx, ty = sum(v[2] for v in groups.values()), sum(v[3] for v in groups.values())
print(f"\ntensor bytes: A {tx:,}, B {ty:,}, B - A {ty - tx:+,}; identical groups: {sum(1 for v in groups.values() if not v[0])}")
