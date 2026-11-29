"""Check of the pending patch 0010 (KLD_CHUNK_SUMS): a rerun of a scored DV log with the patched llama-perplexity.

    python -I analysis/kld-precision-check.py OLD_LOG NEW_LOG

Passes if (1) every per-chunk row of the new log equals the old log's (the print is the only change), (2) every
exact chunk mean (sum / count) agrees with the telescoped 5-decimal value within its rounding bound, 1e-5 * k for
chunk k, and (3) the token-weighted mean of the exact chunk means equals the final Mean KLD within 1e-6. Reports the
largest telescoping error seen.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from maptable import CHUNK, parse  # noqa: E402

old, new = Path(sys.argv[1]), Path(sys.argv[2])
rows = lambda p: [line for line in p.read_text(errors="replace").splitlines() if CHUNK.match(line)]  # noqa: E731
same = rows(old) == rows(new)
ex = [(int(k), float(s), int(n)) for k, s, n in re.findall(r"^kld-chunk (\d+) (\S+) (\d+)$", new.read_text(errors="replace"), re.M)]
tel = parse(new)["per_chunk"]
errs = [abs(s / n - t) for (_, s, n), t in zip(ex, tel)]
bound_ok = len(ex) == len(tel) and all(e <= 1e-5 * k for e, (k, _, _) in zip(errs, ex))
mean = float(re.search(r"Mean\s+KLD:\s+([\d.]+)", new.read_text(errors="replace")).group(1))
wmean = sum(s for _, s, _ in ex) / sum(n for _, _, n in ex)
print(f"rows identical to the old log: {'yes' if same else 'NO'} ({len(rows(new))} rows)")
print(f"exact chunk values: {len(ex)}; largest telescoping error {max(errs):.2e}; within 1e-5 * k: {'yes' if bound_ok else 'NO'}")
print(f"mean of exact values {wmean:.7f} vs Mean KLD {mean:.6f}: {'yes' if abs(wmean - mean) <= 1e-6 else 'NO'}")
ok = same and bound_ok and abs(wmean - mean) <= 1e-6
print("precision check:", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
