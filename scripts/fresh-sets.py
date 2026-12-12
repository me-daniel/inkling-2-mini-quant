"""Amendment 36: two new sets, the fresh chat set Fc (confirmation) and the tool traces (tools-A calibration, tools-B selection).

    python -I scripts/fresh-sets.py pick     -> data/Fc-prompts.jsonl, data/tools-prompts.jsonl
    python -I scripts/fresh-sets.py gen      -> data/Fc-raw.jsonl, data/tools-raw.jsonl (resumes; takes the GPU lock)
    python -I scripts/fresh-sets.py render-a -> data/tools-A.txt only (same text as render)
    python -I scripts/fresh-sets.py render   -> data/Fc-1.txt ... data/Fc-K.txt, data/tools-A.txt, data/tools-B.txt,
                                                results/a36/manifest.json, results/a36/sets.md

pick (seed 0): from open-perfectblend shard train-00004 (M used train-00005) 504 single-turn prompts (72 from each of the
7 sources with single-turn rows, 40-1,500 characters), 180 two-turn (90 ultrachat, 90 lmsys-arena; the only sources with
two-turn rows; both turns 40-1,500 characters) and 36 long first prompts (10-28K characters, a fixed short system
prompt and 3 tool schemas from hermes-function-calling-v1 singleturn, total first-prompt tokens 4,096-8,192). Tool traces:
200 conversations from hermes-function-calling-v1 func-calling (shape system, human, gpt, tool, gpt), schemas cut to the
called functions plus up to 2 others (at most 3). Every prompt (and for tools the schema text) sharing a 13-gram
(lower-case words) with calib-mixc, calib-gen, M, Mt, DV, A5, the battery B task pools (GSM8K test, BFCL live_simple,
MBPP+, JSONSchemaBench), the battery C texts or BFCL's data is dropped and replaced. Long-prompt tool schemas share no
function name with the tool traces.
gen: llama-server --jinja with the Q8_0 reference, P = 3, temperature 0, seed 0, cap 1,024 tokens per turn. Chat:
reasoning_effort "none" (as M). Tools: reasoning_effort "low" (as battery B2). Two-turn: the second user turn follows the
model's own first reply. Tool traces, "multi" items (id % 4 in 2, 3): if the model called tools, each call gets the
dataset's tool response of the same function name (else the first response) and the model writes its next turn.
render: the chat template (models/Inkling-2-Mini, the same effort), conversations back to back. Fc is cut at conversation
boundaries into parts of at most 65,536 tokens (64 chunks of 1,024), so each part's reference logits stay near 13 GB and
are built and deleted per part. tools-A = even ids, tools-B = odd ids in id order, cut after the last whole conversation
within 52,000 tokens (about 50 chunks, a reference the size of Mt's).
"""

import gzip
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
D = ROOT / "data"
PB = D / "raw/pb4/train-00004-of-00006.parquet"
HFC = D / "raw/hermes-fc"
FC_P, TL_P, FC_R, TL_R = D / "Fc-prompts.jsonl", D / "tools-prompts.jsonl", D / "Fc-raw.jsonl", D / "tools-raw.jsonl"
OUT = ROOT / "results/a36"
PORT, URL = 8094, "http://127.0.0.1:8094"
N, SEED = 13, 0
SYSTEM = "You are a helpful assistant. Use a tool only when the request needs it."
FC_PART, TB_MAX = 65536, 52000


def grams(text: str) -> set:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(w[i:i + N]) for i in range(len(w) - N + 1)}


def blocked() -> set:
    import pyarrow.parquet as pq
    texts = [(D / f).read_text(encoding="utf-8", errors="replace") for f in
             ("calib-mixc.txt", "calib-gen.txt", "M.txt", "M-prompts.jsonl", "Mt.txt")]
    texts += [p.read_text(encoding="utf-8", errors="replace") for p in sorted((D / "battery").glob("*.txt"))
              if p.name.startswith(("DV-", "A5-", "C-"))]
    tasks = D / "raw/battery/tasks"
    texts += [(tasks / "bfcl_live_simple.json").read_text(), gzip.open(tasks / "MbppPlus.jsonl.gz", "rt").read()]
    texts += [json.dumps(r) for r in pq.read_table(tasks / "jsb_github_medium.parquet").to_pylist()]
    texts += [json.dumps(r) for r in pq.read_table(D / "raw/gsm8k/main/test-00000-of-00001.parquet").to_pylist()]
    texts += [p.read_text() for p in (ROOT / "vendor/bfcl/bfcl_eval/data").rglob("*.json")]
    out = set()
    for t in texts:
        out |= grams(t)
    return out


def tool_names(tools: list) -> set:
    return {t["function"]["name"] for t in tools}


def called(conv: list) -> list[dict]:
    """The dataset's own calls in its first gpt turn (hermes <tool_call> blocks)."""
    out = []
    for m in re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", conv[2]["value"], re.S):
        try:
            out.append(json.loads(m))
        except json.JSONDecodeError:
            pass
    return out


def responses(conv: list) -> list[dict]:
    out = []
    for m in re.findall(r"<tool_response>\s*(\{.*?\})\s*</tool_response>", conv[3]["value"], re.S):
        try:
            out.append(json.loads(m))
        except json.JSONDecodeError:
            pass
    return out


def cut_tools(tools: list, names: set, rng: random.Random) -> list:
    keep = [t for t in tools if t["function"]["name"] in names][:3]
    rest = [t for t in tools if t["function"]["name"] not in names]
    rng.shuffle(rest)
    return keep + rest[:max(0, 3 - len(keep))]


def pick() -> None:
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    if FC_P.exists() or TL_P.exists():
        sys.exit("prompts exist; the sets are frozen once picked")
    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/Inkling-2-Mini"))
    bad = blocked()
    rng = random.Random(SEED)
    dropped = {"chat": 0, "tools": 0}

    # tool traces first, so the long chat prompts can avoid their function names
    hf = json.loads((HFC / "func-calling.json").read_text())
    cand = [it for it in hf if [x["from"] for x in it["conversations"]][:5] == ["system", "human", "gpt", "tool", "gpt"]]
    rng.shuffle(cand)
    tl = []
    for it in cand:
        conv, tools = it["conversations"], json.loads(it["tools"])
        calls, resp = called(conv), responses(conv)
        if not calls or not resp or not all(isinstance(t, dict) and "function" in t for t in tools):
            continue
        tools = cut_tools(tools, {c.get("name") for c in calls}, rng)
        if grams(conv[1]["value"] + json.dumps(tools)) & bad:
            dropped["tools"] += 1
            continue
        i = len(tl)
        tl.append({"id": i, "half": "AB"[i % 2], "mode": "multi" if i % 4 in (2, 3) else "single", "hermes_id": it["id"],
                   "tools": tools, "prompt": conv[1]["value"], "responses": resp})
        if len(tl) == 200:
            break
    used_names = set().union(*(tool_names(x["tools"]) for x in tl))

    rows = pq.read_table(PB).to_pylist()
    single, two, long_ = {}, {}, []
    for i, r in enumerate(rows):
        conv = r["conversations"]
        if not conv or conv[0]["from"] != "human":
            continue
        h = [c["value"].strip() for c in conv if c["from"] == "human"]
        if len(h) == 1 and 40 <= len(h[0]) <= 1500:
            single.setdefault(r["source"], []).append((i, h))
        elif len(h) >= 2 and all(40 <= len(x) <= 1500 for x in h[:2]):
            two.setdefault(r["source"], []).append((i, h[:2]))
        if 10000 <= len(h[0]) <= 28000:
            long_.append((i, r["source"], h[0]))
    fc = []

    def take(pool, k, kind, src):
        nonlocal fc
        pool = pool[:]
        rng.shuffle(pool)
        got = 0
        for i, h in pool:
            if any(grams(x) & bad for x in h):
                dropped["chat"] += 1
                continue
            fc.append({"id": len(fc), "kind": kind, "source": src, "row": i, "turns": h})
            got += 1
            if got == k:
                return
        sys.exit(f"STOP: {src} {kind}: only {got} of {k}")

    for src in sorted(single):
        take(single[src], 72, "single", src)
    for src in ("mlabonne/ultrachat_200k_sft", "mlabonne/lmsys-arena-human-preference-55k-sharegpt"):
        take(two[src], 90, "two", src)
    st = json.loads((HFC / "func-calling-singleturn.json").read_text())
    schemas = []
    for it in st:
        tools = [t for t in json.loads(it["tools"]) if isinstance(t, dict) and "function" in t]
        if len(tools) >= 3 and not tool_names(tools) & used_names and not grams(json.dumps(tools[:3])) & bad:
            schemas.append(tools[:3])
    rng.shuffle(schemas)
    rng.shuffle(long_)
    got = 0
    for i, src, p in long_:
        if grams(p) & bad:
            dropped["chat"] += 1
            continue
        tools = schemas[got]
        n = len(tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
                                        tools=tools, tokenize=True, reasoning_effort="none"))
        if not 4096 <= n <= 8192:
            continue
        fc.append({"id": len(fc), "kind": "long", "source": src, "row": i, "turns": [p], "system": SYSTEM,
                   "tools": tools, "first_prompt_tokens": n})
        got += 1
        if got == 36:
            break
    if got < 36:
        sys.exit(f"STOP: only {got} long prompts")
    FC_P.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in fc), encoding="utf-8")
    TL_P.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in tl), encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (FC_P, TL_P)}
    (OUT / "sets.md").write_text(
        "# Amendment 36: the fresh chat set Fc and the tool traces\n\nBuilt by `scripts/fresh-sets.py`.\n\n"
        f"- Fc prompts: {len(fc)} (single {sum(x['kind'] == 'single' for x in fc)}, two-turn "
        f"{sum(x['kind'] == 'two' for x in fc)}, long {got}); sha256 {sha[FC_P.name]}\n"
        f"- Tool prompts: {len(tl)} (A {sum(x['half'] == 'A' for x in tl)}, B {sum(x['half'] == 'B' for x in tl)}; multi "
        f"{sum(x['mode'] == 'multi' for x in tl)}); sha256 {sha[TL_P.name]}\n"
        f"- Dropped for a shared 13-gram: chat {dropped['chat']}, tools {dropped['tools']}\n", encoding="utf-8")
    print(len(fc), len(tl), dropped, sha)


def post(body: dict) -> dict:
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)


def assistant(msg: dict) -> dict:
    """The reply as a message for the next request and for rendering (arguments parsed, as the template requires)."""
    out = {"role": "assistant", "content": msg.get("content") or ""}
    if msg.get("reasoning_content"):
        out["reasoning_content"] = msg["reasoning_content"]
    if msg.get("tool_calls"):
        out["tool_calls"] = [{"id": tc.get("id") or f"call_{k}", "type": "function",
                              "function": {"name": tc["function"]["name"],
                                           "arguments": json.loads(tc["function"]["arguments"] or "{}")}}
                             for k, tc in enumerate(msg["tool_calls"])]
    return out


def wire(m: dict) -> dict:
    """A rendered message back into the OpenAI wire form (arguments as a JSON string)."""
    if "tool_calls" not in m:
        return m
    return {**m, "tool_calls": [{**tc, "function": {**tc["function"], "arguments": json.dumps(tc["function"]["arguments"])}}
                                for tc in m["tool_calls"]]}


def tool_reply(tc: dict, resp: list) -> str:
    hit = next((r for r in resp if r.get("name") == tc["function"]["name"]), resp[0])
    return json.dumps(hit.get("content", hit), ensure_ascii=False)


def turn(messages: list, effort: str, tools=None) -> tuple[dict, dict]:
    body = {"messages": [wire(m) for m in messages], "max_tokens": 1024, "temperature": 0, "seed": 0,
            "chat_template_kwargs": {"reasoning_effort": effort}}
    if tools:
        body["tools"] = tools
    r = post(body)
    return assistant(r["choices"][0]["message"]), {"finish": r["choices"][0].get("finish_reason"), "usage": r.get("usage")}


def one(it: dict, kind: str) -> dict:
    if kind == "tools":
        msgs, meta = [{"role": "user", "content": it["prompt"]}], []
        a, m = turn(msgs, "low", it["tools"])
        msgs.append(a)
        meta.append(m)
        if it["mode"] == "multi" and a.get("tool_calls"):
            for tc in a["tool_calls"]:
                msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": tool_reply(tc, it["responses"])})
            a, m = turn(msgs, "low", it["tools"])
            msgs.append(a)
            meta.append(m)
        return {"id": it["id"], "messages": msgs, "tools": it["tools"], "effort": "low", "meta": meta}
    msgs = ([{"role": "system", "content": it["system"]}] if it.get("system") else [])
    meta = []
    for u in it["turns"]:
        msgs.append({"role": "user", "content": u})
        a, m = turn(msgs, "none", it.get("tools"))
        msgs.append(a)
        meta.append(m)
    return {"id": it["id"], "messages": msgs, "tools": it.get("tools"), "effort": "none", "meta": meta}


def gen() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    jobs = []
    for kind, P, R in (("tools", TL_P, TL_R), ("chat", FC_P, FC_R)):
        done = {json.loads(x)["id"] for x in R.read_text().splitlines()} if R.exists() else set()
        jobs += [(kind, R, it) for it in map(json.loads, P.read_text(encoding="utf-8").splitlines()) if it["id"] not in done]
    if not jobs:
        return
    log = open(ROOT / "logs/fresh-sets-server.log", "a")
    server = subprocess.Popen([str(BIN / "llama-server"), "-m", str(MODEL), "-ngl", "99", "-c", "16384", "-np", "1",
                               "--jinja", "--port", str(PORT), "--override-kv", "inkling2_loop.loop.count=int:3",
                               "--seed", "0"], stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(900):
            try:
                with urllib.request.urlopen(URL + "/health", timeout=5) as r:
                    if json.load(r).get("status") == "ok":
                        break
            except Exception:
                pass
            time.sleep(1)
        else:
            sys.exit("server not ready")
        for k, (kind, R, it) in enumerate(jobs):
            rec = one(it, kind)
            with R.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{time.strftime('%H:%M:%S')}] {k + 1}/{len(jobs)} {kind} {it['id']} "
                  f"{[m['finish'] for m in rec['meta']]}", flush=True)
    finally:
        server.terminate()
        server.wait()


def pack(convs: list[tuple[int, str, int]], cap: int) -> list[list[tuple[int, str, int]]]:
    """Consecutive conversations into parts of at most cap tokens, cut only at conversation boundaries."""
    parts, cur, n = [], [], 0
    for c in convs:
        if c[2] > cap:
            raise ValueError(f"conversation {c[0]} has {c[2]} tokens > {cap}")
        if cur and n + c[2] > cap:
            parts.append(cur)
            cur, n = [], 0
        cur.append(c)
        n += c[2]
    if cur:
        parts.append(cur)
    return parts


def render() -> None:
    from transformers import AutoTokenizer
    if (D / "tools-B.txt").exists():
        sys.exit("rendered sets exist; frozen")
    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/Inkling-2-Mini"))
    prompts = {k: {x["id"]: x for x in map(json.loads, P.read_text(encoding="utf-8").splitlines())}
               for k, P in (("chat", FC_P), ("tools", TL_P))}
    man = {"Fc": [], "tools": []}
    conv = {}
    for k, R in (("chat", FC_R), ("tools", TL_R)):
        recs = sorted(map(json.loads, R.read_text(encoding="utf-8").splitlines()), key=lambda r: r["id"])
        if len(recs) != len(prompts[k]):
            sys.exit(f"STOP: {k}: {len(recs)} of {len(prompts[k])} generated")
        for r in recs:
            text = tok.apply_chat_template(r["messages"], tools=r["tools"], tokenize=False, reasoning_effort=r["effort"])
            n = len(tok(text, add_special_tokens=False)["input_ids"])
            conv[(k, r["id"])] = (r["id"], text, n)
            p = prompts[k][r["id"]]
            man["Fc" if k == "chat" else "tools"].append(
                {"id": r["id"], "tokens": n, "kind": p.get("kind") or p["mode"], "source": p.get("source", "hermes-fc"),
                 "half": p.get("half"), "finish": [m["finish"] for m in r["meta"]]})
    files = {}
    for j, part in enumerate(pack([conv[("chat", i)] for i in sorted(prompts["chat"])], FC_PART), 1):
        files[f"Fc-{j}.txt"] = part
    a = [conv[("tools", i)] for i in sorted(prompts["tools"]) if prompts["tools"][i]["half"] == "A"]
    b = [conv[("tools", i)] for i in sorted(prompts["tools"]) if prompts["tools"][i]["half"] == "B"]
    files["tools-A.txt"] = a
    files["tools-B.txt"] = pack(b, TB_MAX)[0]
    for name, part in files.items():
        (D / name).write_text("".join(c[1] for c in part), encoding="utf-8")
        for c in part:
            for row in man["Fc" if name.startswith("Fc") else "tools"]:
                if row["id"] == c[0]:
                    row["file"] = name
    sha = {n: hashlib.sha256((D / n).read_bytes()).hexdigest() for n in files}
    man["files"] = {n: {"sha256": sha[n], "conversations": len(files[n]), "tokens": sum(c[2] for c in files[n])}
                    for n in files}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    with (OUT / "sets.md").open("a", encoding="utf-8") as f:
        for n, v in man["files"].items():
            f.write(f"- data/{n}: {v['conversations']} conversations, {v['tokens']:,} tokens (HF tokenizer), sha256 {v['sha256']}\n")
        cut = sum(1 for r in man["Fc"] + man["tools"] for x in r["finish"] if x == "length")
        f.write(f"- Turns that hit the 1,024-token cap: {cut}\n")
    print(json.dumps(man["files"], indent=1))


def render_a() -> None:
    """tools-A.txt alone, before Fc is generated (8 Dec: the full Route A build's Grams). Same text as render() writes:
    half A in id order, the same template call."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/Inkling-2-Mini"))
    prompts = {x["id"]: x for x in map(json.loads, TL_P.read_text(encoding="utf-8").splitlines())}
    recs = sorted(map(json.loads, TL_R.read_text(encoding="utf-8").splitlines()), key=lambda r: r["id"])
    if len(recs) != len(prompts):
        sys.exit(f"STOP: tools: {len(recs)} of {len(prompts)} generated")
    text = "".join(tok.apply_chat_template(r["messages"], tools=r["tools"], tokenize=False, reasoning_effort=r["effort"])
                   for r in recs if prompts[r["id"]]["half"] == "A")
    (D / "tools-A.txt").write_text(text, encoding="utf-8")
    print(f"tools-A: {len(text):,} chars, sha256 {hashlib.sha256(text.encode()).hexdigest()}")


if __name__ == "__main__":
    {"pick": pick, "gen": gen, "render": render, "render-a": render_a}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
