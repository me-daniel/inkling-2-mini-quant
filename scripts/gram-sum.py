"""Adds one Gram capture directory into an accumulator directory, then deletes the source (amendment 35 full build).

    python -I scripts/gram-sum.py ACC SRC

refine-codes.py sums the Grams and token counts of the directories in --grams, so one directory holding the sums
gives the same refinement input (float64 sum per expert, stored as float32) at a third of the disk. A file missing
in ACC is moved there. SRC must carry its "done" marker; ACC gets "merged-<SRC name>" once SRC is merged.
"""

import shutil
import sys
from pathlib import Path

import numpy as np


def main(acc: Path, src: Path) -> None:
    if not (src / "done").exists():
        sys.exit(f"STOP: {src} has no done marker")
    acc.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("*.gram.f32")):
        c = f.with_name(f.name.removesuffix(".f32") + ".counts.i64")
        a, ac = acc / f.name, acc / c.name
        if not a.exists():
            f.rename(a)
            c.rename(ac)
            continue
        if a.stat().st_size != f.stat().st_size:
            sys.exit(f"STOP: {f.name} sizes differ")
        cnt = np.fromfile(c, dtype=np.int64)
        n = int(round((f.stat().st_size / 4 / cnt.size) ** 0.5))
        x = np.memmap(a, dtype=np.float32, mode="r+", shape=(cnt.size, n, n))
        y = np.memmap(f, dtype=np.float32, mode="r", shape=(cnt.size, n, n))
        for e in range(cnt.size):
            x[e] = (x[e].astype(np.float64) + y[e]).astype(np.float32)
        x.flush()
        del x, y
        (np.fromfile(ac, dtype=np.int64) + cnt).tofile(ac)
        f.unlink()  # shortcut: a crash between the add above and this unlink double-counts one tensor; rerun from scratch then
        c.unlink()
    shutil.rmtree(src)
    (acc / f"merged-{src.name}").touch()


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2])) if len(sys.argv) == 3 else sys.exit(__doc__)
