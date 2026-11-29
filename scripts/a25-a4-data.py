"""Amendment 25 part 4: the held-out set A4, amendment 23's rules with the documents after DV's, built once and
hashed before any scoring. Building it waits for the owner's go.

    python -I scripts/a25-a4-data.py --plan   (offline: checks the repository lists, counts the candidates after DV's
                                               in the cached lists and prints the network calls a build would make)
    python -I scripts/a25-a4-data.py --german (later: German alone, extending the recent-changes list once; fifth note)
    python -I scripts/a25-a4-data.py          (network; python, javascript, english, math; reuses scripts/a23-dev-data.py, scripts/a18-data.py and their
                                               caches; writes data/battery/A4-*.txt, results/a25/A4-manifest.json and
                                               results/a25/A4-data.md; refuses to run if any A4 file exists)

- python, javascript: the 12 + 12 repositories below, used in no earlier set, calibration text, A3 or DV (asserted).
  Licences as reported by the GitHub API on 29 Nov 2026 (`gh api repos/OWNER/REPO --jq .license.spdx_id`; names are
  the API's full_name; repositories reporting NOASSERTION were left out). Same halves as A3 and DV: the first six at
  their last commit before 2023-01-01, the last six from files added since 2025. DV's build showed that small or
  stable libraries fail the recent half, so the recent six are large, active projects, and the fallbacks are too.
  Every fallback has history before 2023, so it can stand in for either half (a18's code_docs keeps the half of the
  slot it replaces).
- german, english: the qualifying articles after DV's (page id above DV's largest) in A3's cached recent-changes list
  (frozen 27 Nov, page-id order, same qualifying rule: at least 25,000 bytes at creation and 4,096 tokens of
  plain-text extract), at most 12. English must reach 12. German may be shorter (the owner, 29 Nov: "shorten the
  german test and give it less value"): it takes every qualifying article in the cached list, at least MIN_DE, and
  its weight in A4's G is its document count / 12 (CHANGELOG, amendment 25 fourth note). The list is never extended.
- math: the next 12 qualifying arXiv papers after DV's (id above DV's largest) in A3's cached OAI record set
  (arxiv-oai-2026-11-13-26.xml); a18's math_docs with 36 documents, A3's and DV's removed.
Overlap: the share of each domain's 13-token windows that also occur in the calibration texts (calib-mix,
calib-mixc, calib-code and, if it exists at build time, amendment 26's calib-gen), in A3 and in DV.
"""

import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("a23", ROOT / "scripts/a23-dev-data.py")
a23 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a23)
a18 = a23.a18
bd, a16 = a18.bd, a18.a16
REP = ROOT / "results/a25"
N = 12
MIN_DE = 4  # below this German is too thin to weigh; the build stops and the owner decides

A4 = {
    "python": [("scipy/scipy", "BSD-3-Clause"), ("giampaolo/psutil", "BSD-3-Clause"), ("yaml/pyyaml", "MIT"),
               ("pygments/pygments", "BSD-2-Clause"), ("coveragepy/coveragepy", "Apache-2.0"), ("statsmodels/statsmodels", "BSD-3-Clause"),
               ("huggingface/transformers", "Apache-2.0"), ("vllm-project/vllm", "Apache-2.0"), ("langchain-ai/langchain", "MIT"),
               ("apache/airflow", "Apache-2.0"), ("ray-project/ray", "Apache-2.0"), ("sgl-project/sglang", "Apache-2.0")],
    "javascript": [("angular/angular.js", "MIT"), ("twbs/bootstrap", "MIT"), ("atom/atom", "MIT"),
                   ("Semantic-Org/Semantic-UI", "MIT"), ("ramda/ramda", "MIT"), ("mozilla/nunjucks", "BSD-2-Clause"),
                   ("parse-community/parse-server", "Apache-2.0"), ("CesiumGS/cesium", "Apache-2.0"), ("GoogleChrome/lighthouse", "Apache-2.0"),
                   ("phaserjs/phaser", "MIT"), ("zloirock/core-js", "MIT"), ("node-red/node-red", "Apache-2.0")],
}
FALLBACK = {"python": [("huggingface/diffusers", "Apache-2.0"), ("PrefectHQ/prefect", "Apache-2.0"), ("jax-ml/jax", "Apache-2.0"),
                       ("huggingface/datasets", "Apache-2.0"), ("keras-team/keras", "Apache-2.0"), ("dask/dask", "BSD-3-Clause")],
            "javascript": [("freeCodeCamp/freeCodeCamp", "BSD-3-Clause"),
                           ("hakimel/reveal.js", "MIT"), ("aframevr/aframe", "MIT"), ("knex/knex", "MIT")]}

# Excluded before any A4 scoring (fifth note): both documents were the vendored flow-typed/environment/node.js
# that A3 already took from facebook/react (53% of 13-token windows shared with A3); parse-server, the next fallback,
# takes react-native's slot. Kept in the reuse check below.
EXCLUDED = [("react/react-native", "MIT"), ("react/metro", "MIT")]
MAX_SHARED = 0.05  # a document sharing more of its 13-token windows with earlier sets, calibration or another A4 document stops the build
RC = "&list=recentchanges&rctype=new&rcnamespace=0&rcshow=!redirect|!bot&rclimit=500&rcprop=title|ids|sizes|timestamp"
CALIB = ("calib-mix.txt", "calib-mixc.txt", "calib-code.txt", "calib-gen.txt")


def check_repos() -> None:
    earlier = {r for v in bd.REPOS.values() for r, _ in v} | {r for v in (a16.CALIB, a16.A2) for x in v.values() for r, _ in x}
    earlier |= {r for v in (a18.A3, a18.FALLBACK, a23.DV, a23.FALLBACK) for x in v.values() for r, _ in x}
    earlier = {r.lower() for r in earlier}
    names = [r.lower() for v in (A4, FALLBACK) for x in v.values() for r, _ in x] + [r.lower() for r, _ in EXCLUDED]
    assert len(set(names)) == len(names) and not earlier & set(names), "a repository is reused"
    assert all(len(v) == N for v in A4.values())


def last_page(*manifests: dict, domain: str) -> int:
    """The largest page id among the given sets' articles (A4 starts after it)."""
    return max(int(m["source"].rsplit("=", 1)[1]) for x in manifests for m in x[domain])


def extend_rc(lang: str, known: list, ext: dict, path: Path) -> None:
    """Appends recent changes newer than the known list (see the docstring); fetched once, kept with its time."""
    api = f"https://{lang}.wikipedia.org/w/api.php"
    tail = sorted(known, key=lambda i: (i["timestamp"], i["rcid"]))[-20:]
    start, got, cont = tail[0]["timestamp"], [], ""
    while True:
        j = json.loads(bd.get(f"{api}?action=query{RC}&rcdir=newer&rcstart={start}&format=json{cont}"))
        got += j["query"]["recentchanges"]
        if "continue" not in j:
            break
        cont = f"&rccontinue={j['continue']['rccontinue']}"
    if not {i["rcid"] for i in tail} & {i["rcid"] for i in got}:
        raise SystemExit(f"{lang}: recent changes no longer reach the cached list (gap after {tail[-1]['timestamp']})")
    top = max(i["pageid"] for i in known)
    new = [i for i in got if i["pageid"] > top]
    ext["items"] += new
    ext["fetches"].append({"rcstart": start, "fetched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                           "entries": len(got), "appended": len(new)})
    path.write_text(json.dumps(ext), encoding="utf-8")


def candidates(lang: str, after: int) -> list:
    """Qualifying-size new pages after `after`, page-id order: the frozen list plus any stored extension."""
    cache = bd.RAW / "wiki" / lang
    known = json.loads((cache / "recentchanges.json").read_text())
    path = cache / "recentchanges-a25.json"
    known += json.loads(path.read_text())["items"] if path.exists() else []
    return sorted({i["pageid"]: i for i in known if i.get("newlen", 0) >= 25000 and i["pageid"] > after}.values(),
                  key=lambda i: i["pageid"])


def wiki_after(lang: str, after: int, need: int) -> list[tuple[str, dict]]:
    """a18's wiki_docs rule on the pages after DV's: page-id order, same extract call, cache and metadata; up to N."""
    api = f"https://{lang}.wikipedia.org/w/api.php"
    cache = bd.RAW / "wiki" / lang
    out = []
    for it in candidates(lang, after):
        p = cache / f"{it['pageid']}.json"
        if not p.exists():
            p.write_bytes(bd.get(f"{api}?action=query&prop=extracts|revisions&explaintext=1&exsectionformat=plain"
                                 f"&rvprop=ids|timestamp&pageids={it['pageid']}&format=json"))
        page = json.loads(p.read_bytes())["query"]["pages"].get(str(it["pageid"]), {})
        text = bd.cut(page.get("extract") or "")
        if text:
            rev = (page.get("revisions") or [{}])[0]
            out.append((text, {"source": f"{lang}.wikipedia.org/?curid={it['pageid']}", "title": it["title"],
                               "created": it["timestamp"], "revid": rev.get("revid"), "license": "CC BY-SA 4.0"}))
        if len(out) == N:
            break
    if len(out) < need:
        raise SystemExit(f"{lang}: only {len(out)} qualifying articles after DV's in the cached list (need {need})")
    return out


def math_after(prior: list) -> list[tuple[str, dict]]:
    seen = {m["source"] for m in prior}
    top = max(m["source"].rsplit("/", 1)[1] for m in prior)
    a18.NDOC = 3 * N
    try:
        docs = a18.math_docs()
    finally:
        a18.NDOC = N
    out = [(t, m) for t, m in docs if m["source"] not in seen]
    if len(out) < N:
        raise SystemExit(f"math: only {len(out)} papers after DV's")
    assert all(m["source"].rsplit("/", 1)[1] > top for _, m in out[:N]), "math: a paper before DV's last"
    return out[:N]


def plan(a3m: dict, dvm: dict) -> None:
    print("Repositories (A4, then FALLBACK; first six of A4 before 2023, last six files added since 2025):")
    for d in A4:
        print(f"  {d}: " + ", ".join(f"{r} ({lic})" for r, lic in A4[d]))
        print(f"  {d} fallback: " + ", ".join(f"{r} ({lic})" for r, lic in FALLBACK[d]))
    cached_repos = {p.name for p in (bd.RAW / "git").iterdir()} if (bd.RAW / "git").exists() else set()
    for lang, d in (("de", "german"), ("en", "english")):
        after = last_page(a3m, dvm, domain=d)
        items = candidates(lang, after)
        have = sum((bd.RAW / "wiki" / lang / f"{i['pageid']}.json").exists() for i in items)
        print(f"{d}: {len(items)} candidates after page id {after} ({have} extracts cached); A3 + DV took 24 of the "
              f"first {len(candidates(lang, 0)) - len(items)} candidates")
    top = max(m["source"].rsplit("/", 1)[1] for m in a3m["math"] + dvm["math"])
    print(f"math: A3's and DV's last paper {top}; a18.math_docs walks the cached OAI candidates from the start")
    print("Clones not cached yet: " + ", ".join(r for v in (A4, FALLBACK) for x in v.values() for r, _ in x
                                               if r.replace("/", "__") not in cached_repos))


def main() -> None:
    check_repos()
    a3m = json.loads((ROOT / "results/a18/A3-manifest.json").read_text())
    dvm = json.loads((ROOT / "results/a23/DV-manifest.json").read_text())
    if "--plan" in sys.argv:
        plan(a3m, dvm)
        return
    german = "--german" in sys.argv  # the later part (fifth note): German alone, with the recent-changes extension
    part = ["german"] if german else ["python", "javascript", "english", "math"]
    if any((bd.OUT / f"A4-{d}.txt").exists() for d in part):
        raise SystemExit("this part of A4 exists; it is built once")
    docs, notes, fetch = {}, [], None
    if german:
        cache = bd.RAW / "wiki" / "de"
        path = cache / "recentchanges-a25.json"
        ext = json.loads(path.read_text()) if path.exists() else {"fetches": [], "items": []}
        known = json.loads((cache / "recentchanges.json").read_text()) + ext["items"]
        extend_rc("de", known, ext, path)
        fetch = ext["fetches"][-1]
        docs["german"] = wiki_after("de", last_page(a3m, dvm, domain="german"), MIN_DE)
    else:
        a18.A3, a18.FALLBACK = A4, FALLBACK
        for d in A4:
            docs[d], n = a18.code_docs(d)
            notes += n
        docs["english"] = wiki_after("en", last_page(a3m, dvm, domain="english"), N)
        docs["math"] = math_after(a3m["math"] + dvm["math"])
    names = [n for n in CALIB if (ROOT / "data" / n).exists()]
    calib = set()
    for name in names:
        calib |= a16.windows((ROOT / "data" / name).read_text(encoding="utf-8"))
    REP.mkdir(parents=True, exist_ok=True)
    lines = [f"# Amendment 25 part 4 data: held-out set A4{', German part' if german else ''}", "",
             f"Built by `scripts/a25-a4-data.py{' --german' if german else ''}`; up to {N} documents x 4,096 tokens per "
             f"domain (the model's tokenizer.json); German's weight in G is its document count / {N}.",
             f"Calibration texts in the overlap check: {', '.join(names)}.", ""]
    if notes:
        lines += ["Replacements by rule:", ""] + [f"- {n}" for n in notes] + [""]
    if fetch:
        lines += [f"Recent-changes extension (wiki/de/recentchanges-a25.json): {json.dumps(fetch)}", ""]
    mpath = REP / "A4-manifest.json"
    manifest, overlap = (json.loads(mpath.read_text()) if mpath.exists() else {}), {}
    for d, v in docs.items():  # per-document overlap guard before anything is written
        old = calib.copy()
        for s in ("A3", "DV"):
            if (bd.OUT / f"{s}-{d}.txt").exists():
                old |= a16.windows((bd.OUT / f"{s}-{d}.txt").read_text(encoding="utf-8"))
        ws = [a16.windows(t) for t, _ in v]
        for i, (w, (_, m)) in enumerate(zip(ws, v)):
            others = set().union(*(x for j, x in enumerate(ws) if j != i))
            share = len(w & (old | others)) / max(len(w), 1)
            if share > MAX_SHARED:
                raise SystemExit(f"STOP: {d} {m['source']} shares {share:.1%} of its windows with earlier sets, calibration or A4")
    for d, v in docs.items():
        src = {m["source"] for _, m in v}
        assert len(src) == len(v) and (len(v) == N or d == "german") and not src & {m["source"] for m in a3m[d] + dvm[d]}, \
            f"{d}: an A3 or DV document is reused"
        text, n, h = a16.write(bd.OUT / f"A4-{d}.txt", v)
        w = a16.windows(text)
        prev = [a16.windows((bd.OUT / f"{s}-{d}.txt").read_text(encoding="utf-8")) for s in ("A3", "DV")]
        overlap[d] = (len(w & calib) / len(w), len(w & prev[0]) / len(w), len(w & prev[1]) / len(w))
        manifest[d] = [m for _, m in v]
        lines += [f"## {d}", "", f"`data/battery/A4-{d}.txt`: {len(v)} documents, {n:,} tokens, sha256 {h}", ""]
        lines += [f"{i + 1}. {json.dumps(m, ensure_ascii=False)}" for i, (_, m) in enumerate(v)] + [""]
    lines += ["## Overlap (share of 13-token windows also in the calibration texts / in A3 / in DV)", "",
              "| domain | calibration | A3 | DV |", "|---|---|---|---|"]
    lines += [f"| {d} | {c:.3%} | {a:.3%} | {v:.3%} |" for d, (c, a, v) in overlap.items()]
    (REP / ("A4-german-data.md" if german else "A4-data.md")).write_text("\n".join(lines) + "\n", encoding="utf-8")
    mpath.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
