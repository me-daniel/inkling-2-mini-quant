"""Addendum H amendment 26: model-generated calibration text for the refiner's Grams.

    python -I scripts/a26-gen.py prompts   writes data/calib-gen-prompts.jsonl (fixed prompt set, no model involved)
    python -I scripts/a26-gen.py           generates data/calib-gen.txt with the Q8_0 reference (GPU lock held by caller)

Prompts: 40 per DV domain (python, javascript, german, english, math). The four non-math lists are written here by
hand; math uses GSM8K train questions 200-239 (T2 used 0-19 and 50-69). Domains interleave, so the first chunks of
the text cover all five. Generation: the Q8_0 reference at P = 3 via llama-server, 4 slots, reasoning_effort low,
temperature 0.8, top-p 0.95, seed = round * 1000 + prompt id, at most 1,536 completion tokens. Rounds repeat the
prompts with a new seed until prompt plus completion tokens reach 215,000 (the Grams use 400 chunks of 512 =
204,800). Each conversation is rendered with the model's own chat template (scripts/calib-mix.py), reasoning
included, as the model sees its own replies in a chat. Report: results/a26/gen.md (token counts, truncations,
sha256, share of 13-token windows shared with DV).
"""

import concurrent.futures as cf
import hashlib
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
BIN = ROOT / "vendor/llama.cpp/build/bin"
MODEL = ROOT / "models/Inkling-2-Mini-Q8_0.gguf"
PROMPTS = ROOT / "data/calib-gen-prompts.jsonl"
OUT = ROOT / "data/calib-gen.txt"
PORT, SLOTS, CAP, TARGET = 8093, 4, 1536, 215_000
URL = f"http://127.0.0.1:{PORT}"

PY = ["Write a Python function that merges overlapping intervals and explain its complexity.",
      "Implement an LRU cache in Python without using functools, with tests.",
      "Write a Python script that reads a CSV of transactions and prints monthly totals per category.",
      "Explain Python generators and write one that yields prime numbers lazily.",
      "Write a Python class for a bank account with deposit, withdraw and an overdraft limit, plus pytest tests.",
      "Parse an ISO 8601 duration string like P3DT4H12M in Python and return the total seconds.",
      "Write a recursive descent parser in Python for arithmetic expressions with + - * / and parentheses.",
      "Show how to use asyncio in Python to download 20 URLs with at most 5 concurrent requests.",
      "Write a Python function that validates a Sudoku board and explain each check.",
      "Refactor this into idiomatic Python: a loop that builds a list of squares of even numbers from 0 to 99.",
      "Write a command-line tool in Python with argparse that renames files by a regex pattern, with a dry-run flag.",
      "Implement Dijkstra's algorithm in Python with heapq and explain why it fails on negative edges.",
      "Write a Python dataclass for a 2D vector with addition, dot product and a normalized() method.",
      "Explain the difference between deepcopy and copy in Python with an example that shows the bug.",
      "Write a Python function that tokenizes a sentence into words and punctuation without regex.",
      "Implement a trie in Python that supports insert, search and prefix counting.",
      "Write a Python decorator that retries a function up to 3 times with exponential backoff.",
      "Use pandas to group a DataFrame of sales by region and month and compute a rolling 3-month mean.",
      "Write a Python context manager that times a block of code and logs the result.",
      "Implement binary search in Python and list three off-by-one mistakes people make.",
      "Write a Python function to compute the Levenshtein distance between two strings with memory O(min(n, m)).",
      "Explain Python's GIL and when multiprocessing is better than threading, with a short example.",
      "Write a small Flask API in Python with endpoints to create, list and delete todo items in memory.",
      "Write a Python function that flattens an arbitrarily nested list without recursion.",
      "Implement matrix multiplication in pure Python and then with NumPy, and compare their speed.",
      "Write a Python generator that reads a large log file and yields only lines with ERROR, with line numbers.",
      "Implement a simple tokenizer and evaluator for Reverse Polish Notation in Python.",
      "Write Python type hints for a function that takes a mapping of str to list of int and returns their means.",
      "Write a Python function that detects a cycle in a linked list and returns the start node.",
      "Write a Python script that walks a directory tree and reports the 10 largest files.",
      "Implement k-means clustering from scratch in Python with NumPy for 2D points.",
      "Write a Python function that converts Roman numerals to integers and back, with edge cases.",
      "Explain list comprehensions versus map and filter in Python, with timing examples.",
      "Write a Python unittest suite for a function that slugifies titles for URLs.",
      "Implement a priority queue in Python with a binary heap from scratch.",
      "Write a Python function that pretty-prints a JSON-like dict as an indented tree.",
      "Implement a rate limiter class in Python using the token bucket algorithm.",
      "Write a Python script that compares two text files and prints a unified diff.",
      "Explain Python's descriptor protocol with a property-like example written by hand.",
      "Write a Python function that schedules meetings given busy intervals of several people."]
JS = ["Write a JavaScript debounce function and explain when to use it instead of throttle.",
      "Implement a promise-based retry helper in JavaScript with a configurable delay.",
      "Write a React component that fetches a list of users and shows a loading state and errors.",
      "Explain the JavaScript event loop with an example ordering setTimeout, promises and console.log.",
      "Write a Node.js script that reads a JSON file, filters records by date and writes a new file.",
      "Implement deep equality checking for objects and arrays in JavaScript.",
      "Write an Express.js middleware that logs request duration and status code.",
      "Write a JavaScript function that groups an array of objects by a key, without libraries.",
      "Explain closures in JavaScript and show a bug they cause in a for loop with var.",
      "Write a TypeScript interface and function that validates a user registration form.",
      "Implement a simple event emitter class in JavaScript with on, off and once.",
      "Write a JavaScript function that formats a number of bytes as a human-readable string.",
      "Build a vanilla JavaScript todo list with add, toggle and delete, storing items in localStorage.",
      "Write a JavaScript function that parses query strings into an object, handling repeated keys.",
      "Implement memoization in JavaScript for a function with multiple arguments.",
      "Write a Node.js HTTP server without frameworks that serves static files from a folder.",
      "Explain the difference between == and === in JavaScript with surprising examples.",
      "Write a JavaScript function that deep clones an object including Dates and Maps.",
      "Implement an infinite scroll in plain JavaScript using IntersectionObserver.",
      "Write a JavaScript async generator that paginates through an API until no pages remain.",
      "Write Jest tests for a function that calculates shopping cart totals with discounts.",
      "Implement a binary search tree in JavaScript with insert, find and in-order traversal.",
      "Write a JavaScript function that throttles calls to at most one per animation frame.",
      "Explain prototypal inheritance in JavaScript and compare it with class syntax.",
      "Write a small Vue or React hook that tracks the window size.",
      "Implement a LRU cache in JavaScript using Map.",
      "Write a JavaScript function that converts a CSV string into an array of objects, handling quotes.",
      "Write a WebSocket chat client in browser JavaScript with reconnect logic.",
      "Explain what this binding is in JavaScript in four different call situations.",
      "Write a JavaScript function that validates and formats IBAN numbers.",
      "Implement a simple state machine in JavaScript for a traffic light.",
      "Write a Node.js CLI that counts words in files given as arguments, using streams.",
      "Write a JavaScript function to shuffle an array uniformly and explain why sort with random is wrong.",
      "Implement drag and drop reordering of a list in plain JavaScript.",
      "Write a TypeScript generic function that picks a subset of keys from an object, with correct types.",
      "Explain how JavaScript modules differ between CommonJS and ES modules.",
      "Write a JavaScript function that computes the longest common subsequence of two strings.",
      "Implement a countdown timer in JavaScript that survives tab switching accurately.",
      "Write a JavaScript function that escapes HTML to prevent XSS, and explain its limits.",
      "Write a service worker in JavaScript that caches static assets for offline use."]
DE = ["Erkläre einem Schüler der neunten Klasse, wie Photosynthese funktioniert.",
      "Schreibe eine höfliche E-Mail an deinen Vermieter wegen einer defekten Heizung.",
      "Was sind die Vor- und Nachteile von Homeoffice? Schreibe eine ausgewogene Erörterung.",
      "Fasse die wichtigsten Ursachen des Ersten Weltkriegs zusammen.",
      "Erkläre den Unterschied zwischen Brutto- und Nettogehalt in Deutschland mit einem Rechenbeispiel.",
      "Schreibe eine kurze Geschichte über einen Leuchtturmwärter, der einen Brief findet.",
      "Wie funktioniert die Mülltrennung in Deutschland, und warum ist sie sinnvoll?",
      "Erkläre, was eine Inflation ist und wie die Europäische Zentralbank darauf reagiert.",
      "Gib mir Tipps, wie ich mich auf ein Vorstellungsgespräch als Krankenpfleger vorbereite.",
      "Beschreibe den Aufbau des deutschen Bundestags und wie ein Gesetz entsteht.",
      "Schreibe eine Rezension zu einem fiktiven Café in Leipzig.",
      "Erkläre die Relativitätstheorie so einfach wie möglich.",
      "Was sollte man bei einer Wanderung in den Alpen beachten?",
      "Schreibe ein Gedicht über den Herbst im Stil der Romantik.",
      "Erkläre die Regeln von Skat für einen Anfänger.",
      "Wie kann ich meinen Energieverbrauch im Haushalt senken? Nenne konkrete Maßnahmen.",
      "Erläutere die Bedeutung der Reformation für die deutsche Sprache.",
      "Schreibe eine Anleitung, wie man Sauerteigbrot backt.",
      "Was ist der Unterschied zwischen Wetter und Klima?",
      "Erkläre, wie ein Elektroauto funktioniert und wo seine Grenzen liegen.",
      "Formuliere eine Beschwerde an die Deutsche Bahn wegen einer großen Verspätung.",
      "Erkläre die Grundidee der sozialen Marktwirtschaft.",
      "Wie bereite ich mich auf die Führerscheinprüfung vor?",
      "Beschreibe das Leben in einer mittelalterlichen Stadt.",
      "Erkläre, was künstliche Intelligenz ist und welche Risiken sie hat.",
      "Schreibe einen Dialog zwischen zwei Freunden, die über einen Umzug nach Hamburg sprechen.",
      "Was sind die wichtigsten Regeln der deutschen Kommasetzung?",
      "Erkläre, wie das menschliche Immunsystem Viren bekämpft.",
      "Gib einen Überblick über die Geschichte der Berliner Mauer.",
      "Schreibe einen Werbetext für ein nachhaltiges Fahrrad.",
      "Wie funktioniert die gesetzliche Krankenversicherung in Deutschland?",
      "Erkläre die wichtigsten Unterschiede zwischen Kant und Hegel.",
      "Schreibe einen Brief an dein zukünftiges Ich in zehn Jahren.",
      "Was muss ich beachten, wenn ich einen Hund adoptieren möchte?",
      "Erkläre den Wasserkreislauf der Erde.",
      "Schreibe eine kurze Rede zur Hochzeit deiner Schwester.",
      "Wie entstehen Gewitter, und wie verhält man sich bei Blitzschlag richtig?",
      "Erkläre die Funktionsweise einer Demokratie im Vergleich zu einer Monarchie.",
      "Schreibe eine Zusammenfassung des Märchens Hänsel und Gretel aus Sicht der Hexe.",
      "Welche Rolle spielt die Industrie im Ruhrgebiet heute?"]
EN = ["Explain how vaccines train the immune system, for a curious teenager.",
      "Write a cover letter for a junior data analyst position at a logistics company.",
      "Summarize the causes and consequences of the 2008 financial crisis.",
      "Write a short story about a lighthouse keeper who receives a letter from the future.",
      "What are the pros and cons of nuclear power? Give a balanced view.",
      "Explain the difference between a virus and a bacterium.",
      "Give me a two-week study plan for learning basic statistics.",
      "Describe how a bill becomes law in the United States.",
      "Write a persuasive essay arguing that cities should invest in bike lanes.",
      "Explain how a car engine works, step by step.",
      "What should I consider when choosing a laptop for video editing?",
      "Write a product description for a waterproof hiking backpack.",
      "Explain the main ideas of stoicism and how to apply them today.",
      "Describe the water cycle and how climate change affects it.",
      "Write a polite email declining a job offer while keeping the door open.",
      "Explain what inflation is and why central banks raise interest rates.",
      "Write a poem about the sea in the style of a ballad.",
      "Compare the French and American revolutions.",
      "How do noise-cancelling headphones work?",
      "Give tips for a first-time manager who has to give negative feedback.",
      "Explain the plot of Hamlet and its main themes.",
      "What is the difference between machine learning and traditional programming?",
      "Write a speech for a high school graduation about failure.",
      "Explain how the stock market works to someone who has never invested.",
      "Describe a day in the life of a Roman legionary.",
      "How can I improve my sleep? Give evidence-based advice.",
      "Explain plate tectonics and how earthquakes happen.",
      "Write a review of a fictional sci-fi movie about time loops.",
      "What are the main arguments for and against a universal basic income?",
      "Explain how GPS determines your position.",
      "Write a dialogue between a customer and a support agent about a broken order.",
      "Describe the history of the printing press and its impact.",
      "How do I prepare for a marathon in six months?",
      "Explain the greenhouse effect with a simple analogy.",
      "Write a children's bedtime story about a brave little turtle.",
      "What makes a good scientific experiment? Explain with an example.",
      "Explain the difference between weather and climate.",
      "Write a blog post about minimalism and decluttering.",
      "How does the human memory work, and why do we forget?",
      "Explain how encryption protects online banking."]


def build_prompts() -> None:
    import pyarrow.parquet as pq
    math = pq.read_table(ROOT / "data/raw/gsm8k/main/train-00000-of-00001.parquet").column("question").to_pylist()[200:240]
    doms = {"python": PY, "javascript": JS, "german": DE, "english": EN, "math": math}
    assert all(len(v) == 40 for v in doms.values()), {k: len(v) for k, v in doms.items()}
    rows = [{"id": i * 5 + j, "domain": d, "prompt": doms[d][i]} for i in range(40) for j, d in enumerate(doms)]
    PROMPTS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{PROMPTS.relative_to(ROOT)}: {len(rows)} prompts, sha256 {hashlib.sha256(PROMPTS.read_bytes()).hexdigest()}")


def post(path: str, body: dict) -> dict:
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)


def windows(text: str, n: int = 13) -> set[tuple[str, ...]]:
    w = text.split()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def main() -> None:
    if sys.argv[1:] == ["prompts"]:
        build_prompts()
        return
    if OUT.exists():
        sys.exit(f"{OUT} exists; the calibration text is frozen once generated")
    from importlib import import_module
    cm = import_module("calib-mix")
    prompts = [json.loads(line) for line in PROMPTS.read_text(encoding="utf-8").splitlines()]
    log = open(ROOT / "logs/a26-server.log", "w")
    server = subprocess.Popen(
        [str(BIN / "llama-server"), "-m", str(MODEL), "-ngl", "99", "-c", str(SLOTS * 4096), "-np", str(SLOTS),
         "--port", str(PORT), "--override-kv", "inkling2_loop.loop.count=int:3", "--seed", "0"],
        stdout=log, stderr=subprocess.STDOUT)
    convs, n_tok, trunc, rnd = [], 0, 0, 0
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
            sys.exit("server did not become ready, see logs/a26-server.log")

        def one(p: dict, r: int) -> tuple[dict, dict]:
            return p, post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": p["prompt"]}], "max_tokens": CAP,
                "temperature": 0.8, "top_p": 0.95, "seed": r * 1000 + p["id"],
                "chat_template_kwargs": {"reasoning_effort": "low"}})

        while n_tok < TARGET:
            with cf.ThreadPoolExecutor(SLOTS) as ex:
                for p, reply in ex.map(lambda p: one(p, rnd), prompts):  # map keeps prompt order
                    ch = reply["choices"][0]
                    msg = ch["message"]
                    a = {"role": "assistant", "content": msg.get("content") or ""}
                    if msg.get("reasoning_content"):
                        a["reasoning_content"] = msg["reasoning_content"]
                    convs.append({"round": rnd, "id": p["id"], "domain": p["domain"], "messages": [{"role": "user", "content": p["prompt"]}, a]})
                    u = reply.get("usage", {})
                    n_tok += u.get("prompt_tokens", 0) + u.get("completion_tokens", 0)
                    trunc += ch.get("finish_reason") == "length"
            print(f"round {rnd}: {len(convs)} conversations, {n_tok:,} tokens, {trunc} truncated", flush=True)
            rnd += 1
    finally:
        server.terminate()
        server.wait(timeout=120)

    env = cm.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = cm.raise_exception
    env.filters["tojson"] = lambda x, indent=None, sort_keys=False, separators=None: json.dumps(
        x, indent=indent, sort_keys=sort_keys, separators=separators, ensure_ascii=False)
    tpl = env.from_string(cm.template())
    text = "".join(tpl.render(messages=c["messages"], tools=None, add_generation_prompt=False, reasoning_effort="low") + "\n" for c in convs)
    (ROOT / "data/calib-gen-raw.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in convs), encoding="utf-8")
    OUT.write_text(text, encoding="utf-8")
    h = hashlib.sha256(text.encode()).hexdigest()
    gw = windows(text)
    ov = {d: len(windows((ROOT / f"data/battery/DV-{d}.txt").read_text(encoding="utf-8")) & gw) for d in ("python", "javascript", "german", "english", "math")}
    per = {}
    for c in convs:
        per[c["domain"]] = per.get(c["domain"], 0) + 1
    rep = ["# Amendment 26: model-generated calibration text", "", "Written by `scripts/a26-gen.py`. Do not edit by hand.", "",
           f"- Q8_0 reference at P = 3, reasoning_effort low, temperature 0.8, top-p 0.95, cap {CAP} tokens, {rnd} round(s)",
           f"- {len(convs)} conversations ({', '.join(f'{k} {v}' for k, v in per.items())}); prompt plus completion tokens {n_tok:,}; hit the cap {trunc}",
           f"- `data/calib-gen.txt`: {len(text):,} characters, sha256 `{h}`",
           f"- prompts `data/calib-gen-prompts.jsonl` sha256 `{hashlib.sha256(PROMPTS.read_bytes()).hexdigest()}`",
           "- 13-word windows shared with DV: " + ", ".join(f"{d} {n}" for d, n in ov.items())]
    (ROOT / "results/a26").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/a26/gen.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
