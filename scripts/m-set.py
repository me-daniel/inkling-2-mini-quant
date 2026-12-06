"""Amendment 33: set M, replies written by the Q8_0 reference to mixed chat prompts (Ora's kind of test text).

    python -I scripts/m-set.py pick PARQUET   -> data/M-prompts.jsonl, results/a33/m-set.md (prompt part)
    python -I scripts/m-set.py gen            -> data/M-raw.jsonl, data/M.txt, results/a33/m-set.md (reply part)
    python -I scripts/m-set.py mt             -> data/Mt.txt, results/a33/m-set.md (Mt line)

pick: open-perfectblend (mlabonne, revision af60f3c, shard train-00005-of-00006), 12 single-turn prompts from each of
its 8 sources, 40-1,500 characters, seed 0; prompts sharing any 13-gram (lower-case words) with data/calib-mixc.txt or
data/calib-gen.txt are dropped and replaced. gen: llama-server with models/Inkling-2-Mini-Q8_0.gguf at P = 3,
reasoning_effort "none" (Ora's chat setting), temperature 0, seed 0, cap 1,024 tokens; M.txt holds each reply's
reasoning and answer text, as T2.txt does. Frozen once written.
mt (path check of 4 Dec, item 2): the same prompts and replies rendered with the model's own chat template
(models/Inkling-2-Mini, reasoning_effort "none", reasoning in the thinking slot), conversations back to back, so replies
are scored in context. Its reference needs llama-perplexity --parse-special (pending patch 0012).
"""

import hashlib
import json
import random
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "vendor/llama.cpp/build/bin"
MODEL = ROOT / "models/Inkling-2-Mini-Q8_0.gguf"
PROMPTS, RAW, TXT, MD = (ROOT / "data/M-prompts.jsonl", ROOT / "data/M-raw.jsonl", ROOT / "data/M.txt",
                         ROOT / "results/a33/m-set.md")
PORT, URL = 8093, "http://127.0.0.1:8093"
PER_SOURCE, SEED, N = 12, 0, 13


def grams(text: str) -> set:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(w[i:i + N]) for i in range(len(w) - N + 1)}


def pick(parquet: str) -> None:
    import pyarrow.parquet as pq
    if PROMPTS.exists():
        sys.exit(f"{PROMPTS} exists; M is frozen once picked")
    calib = set()
    for f in ("data/calib-mixc.txt", "data/calib-gen.txt"):
        calib |= grams((ROOT / f).read_text(encoding="utf-8", errors="replace"))
    t = pq.read_table(parquet).to_pylist()
    by: dict[str, list] = {}
    for i, r in enumerate(t):
        conv = r["conversations"]
        if len([c for c in conv if c["from"] == "human"]) != 1 or conv[0]["from"] != "human":
            continue
        p = conv[0]["value"].strip()
        if 40 <= len(p) <= 1500:
            by.setdefault(r["source"], []).append((i, p))
    rng = random.Random(SEED)
    out, dropped = [], 0
    for src in sorted(by):
        cand = by[src][:]
        rng.shuffle(cand)
        k = 0
        for i, p in cand:
            if grams(p) & calib:
                dropped += 1
                continue
            out.append({"id": len(out), "source": src, "row": i, "prompt": p})
            k += 1
            if k == PER_SOURCE:
                break
    PROMPTS.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
    h = hashlib.sha256(PROMPTS.read_bytes()).hexdigest()
    MD.parent.mkdir(parents=True, exist_ok=True)
    MD.write_text(f"# Set M (amendment 33)\n\nBuilt by `scripts/m-set.py`.\n\n- Prompts: {len(out)} ({PER_SOURCE} per source, "
                  f"{len(by)} sources), sha256 {h}\n- Dropped for a shared 13-gram with calib-mixc or calib-gen: {dropped}\n",
                  encoding="utf-8")
    print(f"{len(out)} prompts, {dropped} dropped, sha256 {h}")


def post(body: dict) -> dict:
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)


def gen() -> None:
    if TXT.exists():
        sys.exit(f"{TXT} exists; M is frozen once generated")
    prompts = [json.loads(x) for x in PROMPTS.read_text(encoding="utf-8").splitlines()]
    log = open(ROOT / "logs/m-set-server.log", "w")
    server = subprocess.Popen([str(BIN / "llama-server"), "-m", str(MODEL), "-ngl", "99", "-c", "8192", "-np", "1",
                               "--port", str(PORT), "--override-kv", "inkling2_loop.loop.count=int:3", "--seed", "0"],
                              stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(600):
            try:
                urllib.request.urlopen(URL + "/health", timeout=5)
                break
            except Exception:
                time.sleep(2)
        rows, texts, n_tok, cut = [], [], 0, 0
        for p in prompts:
            r = post({"messages": [{"role": "user", "content": p["prompt"]}], "max_tokens": 1024, "temperature": 0,
                      "seed": 0, "chat_template_kwargs": {"reasoning_effort": "none"}})
            ch = r["choices"][0]
            msg = ch["message"]
            text = ((msg.get("reasoning_content") or "") + "\n" + (msg.get("content") or "")).strip()
            rows.append({"id": p["id"], "source": p["source"], "reply": r})
            texts.append(text)
            n_tok += r.get("usage", {}).get("completion_tokens", 0)
            cut += ch.get("finish_reason") == "length"
            print(f"prompt {p['id']} ({p['source']}): {r.get('usage', {}).get('completion_tokens')} tokens, "
                  f"{ch.get('finish_reason')}", flush=True)
    finally:
        server.terminate()
        server.wait()
    RAW.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    TXT.write_text("\n\n".join(texts) + "\n", encoding="utf-8")
    h = hashlib.sha256(TXT.read_bytes()).hexdigest()
    with MD.open("a", encoding="utf-8") as f:
        f.write(f"- Replies: Q8_0 reference, P = 3, reasoning_effort none, temperature 0, cap 1,024; completion tokens "
                f"{n_tok:,}, hit the cap {cut}; data/M.txt sha256 {h}\n")
    print(f"{n_tok} tokens, {cut} truncated, sha256 {h}")


def mt() -> None:
    from transformers import AutoTokenizer
    out = ROOT / "data/Mt.txt"
    if out.exists():
        sys.exit(f"{out} exists; Mt is frozen once written")
    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/Inkling-2-Mini"))
    prompts = {x["id"]: x["prompt"] for x in map(json.loads, PROMPTS.read_text(encoding="utf-8").splitlines())}
    convs = []
    for r in map(json.loads, RAW.read_text(encoding="utf-8").splitlines()):
        m = r["reply"]["choices"][0]["message"]
        convs.append(tok.apply_chat_template(
            [{"role": "user", "content": prompts[r["id"]]},
             {"role": "assistant", "content": m.get("content") or "", "reasoning_content": m.get("reasoning_content")}],
            tokenize=False, reasoning_effort="none"))
    out.write_text("".join(convs), encoding="utf-8")
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    with MD.open("a", encoding="utf-8") as f:
        f.write(f"- Mt: the {len(convs)} prompts and replies in the chat template, back to back; data/Mt.txt sha256 {h}\n")
    print(f"{len(convs)} conversations, sha256 {h}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["pick"]:
        pick(sys.argv[2])
    elif sys.argv[1:2] == ["gen"]:
        gen()
    elif sys.argv[1:2] == ["mt"]:
        mt()
    else:
        sys.exit(__doc__)
