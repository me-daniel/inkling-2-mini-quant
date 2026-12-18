"""XOR two equal-length byte streams in 64 MiB chunks to stdout (the a35-full delta, CHANGELOG 17 Dec).

    python -I scripts/pod/xorstream.py A B > OUT      (A may be "-" for stdin)
Stops if the inputs differ in length.
"""
import sys

import numpy as np

CH = 64 << 20
a = sys.stdin.buffer if sys.argv[1] == "-" else open(sys.argv[1], "rb")
b = open(sys.argv[2], "rb")
out = sys.stdout.buffer
while True:
    x = a.read(CH)
    y = b.read(len(x)) if x else b.read(1)
    if len(x) != len(y):
        sys.exit("STOP: inputs differ in length")
    if not x:
        break
    out.write((np.frombuffer(x, np.uint8) ^ np.frombuffer(y, np.uint8)).tobytes())
