"""Addendum H amendment 29: CPU refiner pilot with a held-out Gram (Sol review 30 Nov, point 3 and 8). Descriptive.

    python -I scripts/a29-pilot.py OUT.jsonl [--workers 4]

Layers 6 and 7, four experts each spanning routing frequency (most, 75th percentile, median and 10th percentile of the
calib-gen token counts). Refiner arms fit on the calib-gen Gram (models/grams/keep-6-7-8-12-gen) and are scored on the
calib-mixc Gram (models/grams/gu-6-7-8-12-mixc), which they never saw; two arms also fit on calib-mixc and are scored on
calib-gen. Every arm starts from a26's starting codes with v2c's settings (sweeps 4, tol 1e-4, min tokens 2304):
  base     llama-quantize start, shrink 0.1, gain floor
  s03      shrink 0.3
  nofloor  no gain floor
  L, Lu    error-feedback start, with and without the floor
References scored the same way: the llama-quantize start, UD (times its per-expert .scale) and v2c-A (fit on calib-mixc,
so in sample on that Gram). On each arm's codes, one scalar per expert fit on the fitting Gram: s_err minimises
tr((sQ - W) H (sQ - W)^T), s_g1 sets the output gain to 1 (H = G + 0.1 diag G). Reported per half: full error
tr(dW G dW^T) / tr(W G W^T) and output gain q H w^T / w H w^T under the evaluation Gram. One JSON line per expert and
arm. The soft gain penalty and the Gram mix from the review are not in this pilot (no code for the first; the second
needs a third Gram to evaluate).
"""
import importlib.util
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("rc", ROOT / "scripts/refine-codes.py")
rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
ge = rc.ge
GEN, MIXC = str(ROOT / "models/grams/keep-6-7-8-12-gen"), str(ROOT / "models/grams/gu-6-7-8-12-mixc")
INIT, BF = str(ROOT / "models/tmp/a26-init.gguf"), str(ROOT / "models/Inkling-2-Mini-BF16.gguf")
UDF, V2C = str(ROOT / "models/UD-IQ3_XXS.gguf"), str(ROOT / "models/v2c-A.gguf")
LAYERS, SHRINK = (6, 7), 0.1
ARMS = {"base": ("quant", 0.1, True), "s03": ("quant", 0.3, True), "nofloor": ("quant", 0.1, False),
        "L": ("ldlq", 0.1, True), "Lu": ("ldlq", 0.1, False)}
REVERSE = ("base", "Lu")  # also fit on calib-mixc, scored on calib-gen
_T: dict = {}


def gram(d: str, l: int, e: int) -> np.ndarray:
    ge.GRAMS = d
    u, _ = ge.load_gram(l)
    with np.errstate(all="ignore"):
        return ge.symmetrise(np.asarray(u[e], dtype=np.float32)).astype(np.float64)


def score(w: np.ndarray, q: np.ndarray, g: np.ndarray) -> dict:
    """{half: [full error, output gain]} of q against w under g (gain under G + 0.1 diag G)."""
    d = q - w
    h = g + SHRINK * np.diag(np.diag(g))
    out = {}
    with np.errstate(all="ignore"):  # Accelerate's matmul raises spurious flags; finiteness is checked below
        for k, s in ge.HALVES.items():
            ws, ds, qs = w[s], d[s], q[s]
            den = float(np.sum(ws * (ws @ g)))
            out[k] = [float(np.sum(ds * (ds @ g))) / den, float(np.sum(qs * (ws @ h))) / float(np.sum(ws * (ws @ h)))]
    if not np.all(np.isfinite(list(out.values()))):
        raise FloatingPointError(f"non-finite score {out}")
    return out


def scalars(w: np.ndarray, q: np.ndarray, g: np.ndarray) -> dict:
    h = g + SHRINK * np.diag(np.diag(g))
    with np.errstate(all="ignore"):
        qhw, qhq, whw = float(np.sum(q * (w @ h))), float(np.sum(q * (q @ h))), float(np.sum(w * (w @ h)))
    if not (np.isfinite([qhw, qhq, whw]).all() and qhq > 0 and qhw > 0):
        raise FloatingPointError(f"bad scalar terms {qhw} {qhq} {whw}")
    return {"s_err": qhw / qhq, "s_g1": whw / qhw}


def _init():
    import gguf
    rc._worker_init(INIT, BF, GEN)
    _T["ud"] = {t.name: t for t in gguf.GGUFReader(UDF).tensors}
    _T["v2c"] = {t.name: t for t in gguf.GGUFReader(V2C).tensors}


def job(a):
    l, e, arm, fit = a
    t0 = time.time()
    n = f"blk.{l}.ffn_gate_up_exps.weight"
    f = rc.FMTS[rc._W["q"][n].tensor_type]
    w = ge.deq(rc._W["b"][n], e).astype(np.float64)
    ev = MIXC if fit == GEN else GEN
    g_fit, g_ev = gram(fit, l, e), gram(ev, l, e)
    rec = {"layer": l, "expert": e, "arm": arm, "fit": Path(fit).name, "eval": Path(ev).name}
    if arm in ARMS:
        init, shrink, floor = ARMS[arm]
        ge.GRAMS = fit
        _, _, raw, r = rc._one((l, e, 4, 1e-4, 1e-6, shrink, 2304, floor, False, init))
        if r.get("skipped"):
            return {**rec, "skipped": r["skipped"]}
        q = rc.decode(f, raw).astype(np.float64)
        rec["count_fit"] = r["count"]
    elif arm == "start":
        q = ge.deq(rc._W["q"][n], e).astype(np.float64)
    elif arm == "v2cA":
        q = ge.deq(_T["v2c"][n], e).astype(np.float64)
    else:  # UD, times its per-expert scale where present
        q = ge.deq(_T["ud"][n], e).astype(np.float64)
        sc = _T["ud"].get(f"blk.{l}.ffn_gate_up_exps.scale")
        if sc is not None:
            q *= float(np.asarray(sc.data).reshape(-1)[e])
    rec["eval_scores"] = score(w, q, g_ev)
    rec["fit_scores"] = score(w, q, g_fit)
    if arm in ARMS:
        s = scalars(w, q, g_fit)
        rec["scalars"] = s
        rec["scaled_eval"] = {k: score(w, v * q, g_ev) for k, v in s.items()}
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def experts(l: int) -> list[int]:
    ge.GRAMS = GEN
    _, counts = ge.load_gram(l)
    order = np.argsort(-counts)
    return [int(order[int(round(p * (len(order) - 1)))]) for p in (0.0, 0.25, 0.5, 0.9)]


def main() -> None:
    out = sys.argv[1]
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
    for d in (GEN, MIXC):
        if not Path(d, "done").exists():
            sys.exit(f"STOP: {d} not captured")
    jobs = []
    for l in LAYERS:
        for e in experts(l):
            jobs += [(l, e, a, GEN) for a in ARMS] + [(l, e, a, MIXC) for a in REVERSE]
            jobs += [(l, e, a, GEN) for a in ("start", "UD", "v2cA")]
    done = set()
    if Path(out).exists():
        for line in open(out):
            r = json.loads(line); done.add((r["layer"], r["expert"], r["arm"], r["fit"]))
    jobs = [j for j in jobs if (j[0], j[1], j[2], Path(j[3]).name) not in done]
    with Pool(workers, initializer=_init) as p, open(out, "a") as fh:
        for r in p.imap_unordered(job, jobs):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            print(f"{r['layer']}/{r['expert']} {r['arm']} fit {r['fit']}: {r.get('seconds')} s", flush=True)


if __name__ == "__main__":
    main()
