"""Offline check (amendment 27 note 3): llama-quantize start vs error-feedback start, each followed by the production
refiner settings (sweeps 4, tol 1e-4, shrink 0.1, min tokens 2304, gain floor), on the two experts with the most
Gram tokens. python -I scripts/ldlq-pilot.py LAYER GRAMS_DIR [quant,ldlq]  (one JSON line per run on stdout)"""
import importlib.util, json, sys, time
import numpy as np
from pathlib import Path
ROOT = str(Path(__file__).resolve().parent.parent)
spec = importlib.util.spec_from_file_location("rc", f"{ROOT}/scripts/refine-codes.py")
rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
layer, grams = int(sys.argv[1]), sys.argv[2]
rc._worker_init(f"{ROOT}/models/tmp/a26-init.gguf", f"{ROOT}/models/Inkling-2-Mini-BF16.gguf", grams)
_, counts = rc.ge.load_gram(layer)
experts = [int(e) for e in np.argsort(-counts)[:2]]
for e in experts:
    for init in (sys.argv[3].split(",") if len(sys.argv) > 3 else ("quant", "ldlq")):
        t0 = time.time()
        _, _, _, rec = rc._one((layer, e, 4, 1e-4, 1e-6, 0.1, 2304, True, False, init))
        sw = rec["sweeps"]; den = rec["tr_WHWt"]
        out = {"layer": layer, "expert": e, "tokens": rec["count"], "init": init,
               "start_rel": sw[0]["J_before"] / den, "end_rel": sw[-1]["J_after"] / den, "sweeps": len(sw),
               "ogain_end": sw[-1]["ogain_after"], "seconds": round(time.time() - t0, 1)}
        if "ldlq" in rec:
            out.update(quant_rel=rec["ldlq"]["J_quant"] / den, kept_rows=rec["ldlq"]["kept_rows"])
        print(json.dumps(out), flush=True)
