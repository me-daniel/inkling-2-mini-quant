"""Amendment 45 (CHANGELOG 21 Dec 21:11): KL on multi-turn tool conversations written by Q8_0.

    .venv-inspect/bin/python -I analysis/a45.py render URL   # texts for scripts/a45.sh, through a llama-server at URL
    .venv/bin/python -I analysis/a45.py report > results/a45/a45.md

render: every case of results/bfcl-inspect/q8_0-a45 that finished (scored, no error) and lies in a finished round
(logs/a45/rounds) becomes one text: the last logged API request's messages plus its response, through the server's
chat template (/apply-template), with the request's tools and reasoning effort "none". The text is written twice in
a row: llama-perplexity needs at least 2 x n_ctx tokens, and with n_ctx = the case's token count, chunk 0 is BOS plus
the case less its last token. Only chunk 0 is read; chunk 1 is the same text and serves as a repeat check. Cases over
16,384 tokens are left out (by length, registered).

report: per case, mean KL to Q8_0 over the scored model-written tokens of chunk 0 (analysis/mt-tokens.py classes 3
and 4); equal weight per case; ratio = file's mean of case means / ora-2.6bpw's; 95% paired percentile bootstrap over
cases, stratified by category, 10,000 resamples, seed 0. "Clearly further": the whole CI above 1.05.
"""

import glob
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D, LG = ROOT / "data/a45", ROOT / "logs/a45"
FILES, BASE, CAP, BAND = ["a35-full", "c3-dn"], "ora-2.6bpw", 16384, 1.05


def cat(i: str) -> str:
    return i.rsplit("_", 1)[0]


def render(url: str) -> None:
    import urllib.request

    from inspect_ai.log import read_eval_log

    def post(path: str, body: dict) -> dict:
        req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req))

    order = json.load(open(ROOT / "configs/bfcl-inspect-mt-order.json"))
    hi = max(int(x) for x in (LG / "rounds").read_text().split())
    want = {i for c in order for i in order[c][24:hi]}
    cases, skipped, seen = [], [], set()
    for f in sorted(glob.glob(str(ROOT / "results/bfcl-inspect/q8_0-a45/*.eval"))):
        for s in read_eval_log(f).samples or []:
            if s.id not in want or s.id in seen or not s.scores or s.error:
                continue
            seen.add(s.id)
            call = [e for e in s.events if e.event == "model" and e.call][-1].call
            reply = {k: v for k, v in call.response["choices"][0]["message"].items() if v is not None}
            body = {"messages": call.request["messages"] + [reply],
                    "chat_template_kwargs": {"reasoning_effort": "none"}}
            if call.request.get("tools"):
                body["tools"] = call.request["tools"]
            text = post("/apply-template", body)["prompt"]
            n = len(post("/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"])
            if n > CAP:
                skipped.append({"id": s.id, "tokens": n})
                continue
            (D / f"{s.id}.txt").write_text(text + text)
            cases.append({"id": s.id, "n_ctx": n})
    missing = sorted(want - seen)
    (D / "manifest.json").write_text(json.dumps({"round": hi, "cases": cases, "skipped": skipped,
                                                 "unfinished": missing}, indent=1))


def report() -> None:
    import numpy as np

    sys.path.insert(0, str(ROOT / "analysis"))
    classes = importlib.import_module("mt-tokens").classes
    man = json.loads((D / "manifest.json").read_text())
    names = [BASE] + FILES
    ids, cats, mean, cnt, rep = [], [], {n: [] for n in names}, [], 0.0
    for c in man["cases"]:
        n = c["n_ctx"]
        b = (LG / f"tok-{c['id']}.bin").read_bytes()
        n_ctx, _, n_chunk = np.frombuffer(b[8:20], dtype=np.int32)
        assert (n_ctx, n_chunk) == (n, 2), c
        tok = np.frombuffer(b[20:], dtype=np.int32)[:n]
        w = np.isin(classes(tok)[0][n // 2 + 1:], (3, 4))  # class of each predicted token
        if not w.any():
            continue
        ids.append(c["id"]); cats.append(cat(c["id"])); cnt.append(int(w.sum()))
        for m in names:
            kl = np.fromfile(LG / f"kld-{m}-{c['id']}.f32", dtype=np.float32).reshape(2, -1).astype(np.float64)
            rep = max(rep, float(np.abs(kl[0] - kl[1]).max()))
            mean[m].append(kl[0][w].mean())
    mean = {m: np.array(v) for m, v in mean.items()}
    cats = np.array(cats)
    rng = np.random.default_rng(0)
    idx = np.concatenate([rng.choice(np.flatnonzero(cats == s), size=(10_000, (cats == s).sum()))
                          for s in np.unique(cats)], axis=1)
    out = ["# Amendment 45: KL on multi-turn tool conversations written by Q8_0", "",
           "Built by `analysis/a45.py` from the per-token dumps (`scripts/a45.sh`). Rule (CHANGELOG 21 Dec 21:11): "
           "a35-full is clearly further than Ora 2.6 if the whole 95% CI of the ratio lies above 1.05.", "",
           f"- Cases: {len(ids)} scored, from cases 25 to {man['round']} of each category; "
           f"{len(man['skipped'])} over {CAP:,} tokens left out; {len(man['unfinished'])} unfinished.",
           f"- Model-written tokens scored: {sum(cnt):,} (median {int(np.median(cnt))} a case).",
           f"- Repeat check (chunk 1 against chunk 0, largest per-token difference): {rep:.2e}.", "",
           "| file | mean of case means | file / ora-2.6bpw [95% CI] | reading |", "|---|---|---|---|",
           f"| {BASE} | {mean[BASE].mean():.4f} | | |"]
    for m in FILES:
        r = mean[m][idx].mean(1) / mean[BASE][idx].mean(1)
        lo, hi = np.quantile(r, [0.025, 0.975])
        read = "clearly further" if lo > BAND else "further" if lo > 1 else "closer" if hi < 1 else "level or unresolved"
        out.append(f"| {m} | {mean[m].mean():.4f} | {mean[m].mean() / mean[BASE].mean():.3f} [{lo:.3f}, {hi:.3f}] | {read} |")
    out += ["", "By category (point ratios, no CI; diagnostics only):", "",
            "| category | cases | " + " | ".join(f"{m} / {BASE}" for m in FILES) + " |", "|---|---|" + "---|" * len(FILES)]
    for s in np.unique(cats):
        k = cats == s
        out.append(f"| {s.removeprefix('multi_turn_')} | {k.sum()} | "
                   + " | ".join(f"{mean[m][k].mean() / mean[BASE][k].mean():.3f}" for m in FILES) + " |")
    print("\n".join(out))


if __name__ == "__main__":
    {"render": lambda: render(sys.argv[2]), "report": report}[sys.argv[1]]()
