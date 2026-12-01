"""Amendment 31 (note 3): the confirmatory set A5, built once and hashed before any file is scored on it.

    python -I scripts/a31-a5-data.py --plan   (network for the snapshots only: saves the GitHub search snapshots and the
                                               Wikipedia page lists once, prints each domain's candidates in order)
    python -I scripts/a31-a5-data.py          (network; writes data/battery/A5-*.txt, results/a31/A5-manifest.json and
                                               results/a31/A5-data.md; refuses to run if any A5 file exists)

Five domains as on DV, 12 documents x 4,096 tokens each (the model's tokenizer.json):
- python, javascript: GitHub's most-starred repositories of the language (search API, sort=stars, top 100,
  one saved snapshot per language), in star order, skipping forks, archived repositories, mirrors (mirror_url set or
  "mirror" in the description), licences outside OSI_LICENSES and any repository used in an earlier set or
  calibration text. The first 12 eligible take the slots (first six at their last commit before 2023, last six from
  files added since 2025, file choice as a18's code_docs); the rest, in order, are the fallbacks. A repository that
  fails (no commit before 2023, too few tokens) gives way to the next one, keeping its slot's half.
- english: the qualifying new articles after A4's (A3's rule), from the frozen recent-changes list extended once at
  build time (data/raw/battery/wiki/en/recentchanges-a31.json).
- german: established articles. One saved list of all main-namespace, non-redirect pages of at least
  50,000 bytes (list=allpages, apminsize=50000), ordered by sha256("31:<page id>"); the first 12 whose current
  revision gives 4,096 tokens of plain-text extract. Revision ids are frozen in the manifest.
- math: the next 12 qualifying arXiv papers after A4's in the cached OAI record set (a18's math_docs).
Guard: a document sharing more than 5% of its 13-token windows with the calibration texts, any earlier set of its
domain or another A5 document of its domain stops the build (as A4).
Weights in G (registered in CHANGELOG, amendment 31 note 3): german 0.5, every other domain 1.
"""

import hashlib
import importlib.util
import json
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


a25 = load("a25a4", "scripts/a25-a4-data.py")
a23, a18 = a25.a23, a25.a18
bd, a16 = a18.bd, a18.a16
REP = ROOT / "results/a31"
SNAP = bd.RAW / "a31"
N = 12
SEED = 31
WEIGHT = {"python": 1, "javascript": 1, "german": 0.5, "english": 1, "math": 1}
LANG = {"python": "Python", "javascript": "JavaScript"}
OSI_LICENSES = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "MPL-2.0", "GPL-2.0", "GPL-3.0", "LGPL-2.1",
                "LGPL-3.0", "AGPL-3.0", "Unlicense", "Zlib", "BSL-1.0", "EPL-2.0", "0BSD", "Artistic-2.0"}
CALIB = ("calib-mix.txt", "calib-mixc.txt", "calib-code.txt", "calib-gen.txt", "calib-wt.txt", "calib-wt1200.txt")
MAX_SHARED = 0.05
# Documents a build stopped on (more than MAX_SHARED of their windows shared), skipped by rule; the next in order takes
# the place (amendment 31 note 3). Source -> what the stopped build printed.
SKIP = {"en.wikipedia.org/?curid=84809217": "shares 5.7% of its windows with earlier sets, calibration or A5 (build 2)",
        "en.wikipedia.org/?curid=84809207": "shares 5.7% of its windows with earlier sets, calibration or A5 (build 1)"}


def save_once(path: Path, fetch) -> dict:
    """Snapshots are fetched once and never refreshed: the build reads what --plan saved."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"fetched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "items": fetch()}),
                        encoding="utf-8")
    return json.loads(path.read_text())


def search(domain: str) -> dict:
    def fetch():
        q = f"search/repositories?q=language:{LANG[domain].replace('+', '%2B')}&sort=stars&order=desc&per_page=100"
        r = subprocess.run(["gh", "api", q], capture_output=True, text=True, check=True)
        return [{k: x.get(k) for k in ("full_name", "stargazers_count", "fork", "archived", "mirror_url", "description")}
                | {"license": (x.get("license") or {}).get("spdx_id")} for x in json.loads(r.stdout)["items"]]
    return save_once(SNAP / f"search-{domain}.json", fetch)


# Every repository of an earlier set or calibration text, read once here: code() later overwrites a18.A3/FALLBACK.
USED = sorted({r for v in bd.REPOS.values() for r, _ in v} | {r for v in (a16.CALIB, a16.A2) for x in v.values() for r, _ in x}
              | {r for v in (a18.A3, a18.FALLBACK, a23.DV, a23.FALLBACK, a25.A4, a25.FALLBACK) for x in v.values() for r, _ in x}
              | {r for r, _ in a25.EXCLUDED})


def repo_ids(names: list[str]) -> dict[str, int | None]:
    """GitHub repository ids (the API follows renames, so react/react and facebook/react share one); cached in
    data/raw/battery/a31/repo-ids.json. None: the repository is gone."""
    path = SNAP / "repo-ids.json"
    ids = json.loads(path.read_text()) if path.exists() else {}
    for n in names:
        if n not in ids:
            r = subprocess.run(["gh", "api", f"repos/{n}", "--jq", ".id"], capture_output=True, text=True)
            ids[n] = int(r.stdout) if r.returncode == 0 and r.stdout.strip() else None
            path.write_text(json.dumps(ids, indent=0), encoding="utf-8")
    return {n: ids[n] for n in names}


def eligible(domain: str) -> list[tuple[str, str]]:
    used = {r.lower() for r in USED} | {str(i) for i in repo_ids(USED).values() if i}
    cand = [x for x in search(domain)["items"]
            if not x["fork"] and not x["archived"] and not x["mirror_url"] and "mirror" not in (x["description"] or "").lower()
            and x["license"] in OSI_LICENSES and x["full_name"].lower() not in used]
    ids = repo_ids([x["full_name"] for x in cand])
    return [(x["full_name"], x["license"]) for x in cand if str(ids[x["full_name"]]) not in used
            and f"github.com/{x['full_name']}" not in SKIP]


def allpages(lang: str) -> dict:
    api = f"https://{lang}.wikipedia.org/w/api.php"

    def fetch():
        out, cont = [], ""
        while True:
            j = json.loads(bd.get(f"{api}?action=query&list=allpages&apnamespace=0&apfilterredir=nonredirects"
                                  f"&apminsize=50000&aplimit=500&format=json{cont}"))
            out += [[p["pageid"], p["title"]] for p in j["query"]["allpages"]]
            if "continue" not in j:
                return out
            cont = "&apcontinue=" + urllib.parse.quote(j["continue"]["apcontinue"])
    return save_once(SNAP / f"allpages-{lang}.json", fetch)


def hash_order(pages: list) -> list:
    return sorted(pages, key=lambda p: hashlib.sha256(f"{SEED}:{p[0]}".encode()).hexdigest())


def established(lang: str) -> list[tuple[str, dict]]:
    api = f"https://{lang}.wikipedia.org/w/api.php"
    cache = bd.RAW / "wiki" / lang
    cache.mkdir(parents=True, exist_ok=True)
    out = []
    for pid, title in hash_order(allpages(lang)["items"]):
        if f"{lang}.wikipedia.org/?curid={pid}" in SKIP:
            continue
        p = cache / f"{pid}.json"
        if not p.exists():
            p.write_bytes(bd.get(f"{api}?action=query&prop=extracts|revisions&explaintext=1&exsectionformat=plain"
                                 f"&rvprop=ids|timestamp&pageids={pid}&format=json"))
        page = json.loads(p.read_bytes())["query"]["pages"].get(str(pid), {})
        text = bd.cut(page.get("extract") or "")
        if text:
            rev = (page.get("revisions") or [{}])[0]
            out.append((text, {"source": f"{lang}.wikipedia.org/?curid={pid}", "title": title, "revid": rev.get("revid"),
                               "rev_time": rev.get("timestamp"), "license": "CC BY-SA 4.0"}))
        if len(out) == N:
            return out
    raise SystemExit(f"{lang}: only {len(out)} established articles")


def english(after: int) -> list[tuple[str, dict]]:
    cache = bd.RAW / "wiki" / "en"
    path = cache / "recentchanges-a31.json"
    ext = json.loads(path.read_text()) if path.exists() else {"fetches": [], "items": []}
    known = json.loads((cache / "recentchanges.json").read_text()) + ext["items"]
    if not ext["fetches"]:  # extended once, at build time
        a25.extend_rc("en", known, ext, path)
    real = a25.candidates
    a25.candidates = lambda lang, a: sorted({i["pageid"]: i for i in known + ext["items"]
                                            if i.get("newlen", 0) >= 25000 and i["pageid"] > a
                                            and f"en.wikipedia.org/?curid={i['pageid']}" not in SKIP}.values(), key=lambda i: i["pageid"])
    try:
        return a25.wiki_after("en", after, N)
    finally:
        a25.candidates = real


def math(prior: list) -> list[tuple[str, dict]]:
    """a25's math_after with one more set before A5: a18's math_docs walks 4 x 12 documents."""
    seen, top = {m["source"] for m in prior}, max(m["source"].rsplit("/", 1)[1] for m in prior)
    a18.NDOC = 4 * N
    try:
        out = [(t, m) for t, m in a18.math_docs() if m["source"] not in seen | SKIP.keys()]
    finally:
        a18.NDOC = N
    assert len(out) >= N and all(m["source"].rsplit("/", 1)[1] > top for _, m in out[:N]), "math: too few papers after A4's"
    return out[:N]


def code(domain: str) -> tuple[list, list]:
    el = eligible(domain)
    a18.A3, a18.FALLBACK = {domain: el[:N]}, {domain: el[N:]}
    real = bd.code_doc

    def guarded(d, repo, recent):  # a repository without a commit before 2023 has no tarball: a failure, not a crash
        try:
            return real(d, repo, recent)
        except subprocess.CalledProcessError as e:
            raise SystemExit(f"{repo}: fetch failed ({e.returncode})")
    bd.code_doc = guarded
    try:
        return a18.code_docs(domain)
    finally:
        bd.code_doc = real


def plan() -> None:
    for d in LANG:
        s = search(d)
        el = eligible(d)
        print(f"{d}: snapshot {s['fetched']}, {len(s['items'])} results, {len(el)} eligible; slots: "
              + ", ".join(r for r, _ in el[:N]) + "; next: " + ", ".join(r for r, _ in el[N:N + 6]))
    for lang in ("de",):
        a = allpages(lang)
        print(f"{lang}: {len(a['items'])} pages >= 50,000 bytes (saved {a['fetched']}); first in hash order: "
              + ", ".join(t for _, t in hash_order(a["items"])[:5]))
    a4m = json.loads((ROOT / "results/a25/A4-manifest.json").read_text())
    print(f"english: A4's last page id {a25.last_page(a4m, domain='english')}; {len(a25.candidates('en', a25.last_page(a4m, domain='english')))}"
          " candidates in the frozen list before the extension")


def main() -> None:
    if "--plan" in sys.argv:
        plan()
        return
    if any(bd.OUT.glob("A5-*.txt")):
        raise SystemExit("A5 exists; it is built once")
    a3m = json.loads((ROOT / "results/a18/A3-manifest.json").read_text())
    dvm = json.loads((ROOT / "results/a23/DV-manifest.json").read_text())
    a4m = json.loads((ROOT / "results/a25/A4-manifest.json").read_text())
    docs, notes = {}, []
    for d in LANG:
        docs[d], n = code(d)
        notes += n
    docs["english"] = english(a25.last_page(a3m, dvm, a4m, domain="english"))
    docs["math"] = math(a3m["math"] + dvm["math"] + a4m["math"])
    docs["german"] = established("de")
    names = [n for n in CALIB if (ROOT / "data" / n).exists()]
    calib = set()
    for name in names:
        calib |= a16.windows((ROOT / "data" / name).read_text(encoding="utf-8"))
    earlier = {d: [p for p in sorted(bd.OUT.glob(f"*-{d}.txt")) if not p.name.startswith("A5-")] for d in docs}
    for d, v in docs.items():  # per-document guard before anything is written
        old = calib.copy()
        for p in earlier[d]:
            old |= a16.windows(p.read_text(encoding="utf-8"))
        ws = [a16.windows(t) for t, _ in v]
        for i, (w, (_, m)) in enumerate(zip(ws, v)):
            others = set().union(*(x for j, x in enumerate(ws) if j != i))
            share = len(w & (old | others)) / max(len(w), 1)
            if share > MAX_SHARED:
                raise SystemExit(f"STOP: {d} {m['source']} shares {share:.1%} of its windows with earlier sets, calibration or A5")
    REP.mkdir(parents=True, exist_ok=True)
    snaps = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SNAP.glob("*.json"))}
    lines = ["# Amendment 31 data: the confirmatory set A5", "",
             f"Built by `scripts/a31-a5-data.py`; {N} documents x 4,096 tokens per domain (the model's tokenizer.json). "
             "Weights in G: " + ", ".join(f"{d} {w}" for d, w in WEIGHT.items()) + ".",
             f"Calibration texts in the overlap check: {', '.join(names)}.", "", "Snapshots (data/raw/battery/a31):", ""]
    lines += [f"- {k}: sha256 {v}" for k, v in snaps.items()] + [""]
    if SKIP:
        lines += ["Skipped by the duplicate rule:", ""] + [f"- {k}: {v}" for k, v in SKIP.items()] + [""]
    if notes:
        lines += ["Replacements by rule:", ""] + [f"- {n}" for n in notes] + [""]
    manifest, overlap = {}, {}
    for d, v in docs.items():
        assert len(v) == N and len({m["source"] for _, m in v}) == N
        text, n, h = a16.write(bd.OUT / f"A5-{d}.txt", v)
        w = a16.windows(text)
        prev = set().union(*(a16.windows(p.read_text(encoding="utf-8")) for p in earlier[d])) if earlier[d] else set()
        overlap[d] = (len(w & calib) / len(w), len(w & prev) / len(w))
        manifest[d] = [m for _, m in v]
        lines += [f"## {d}", "", f"`data/battery/A5-{d}.txt`: {len(v)} documents, {n:,} tokens, sha256 {h}", ""]
        lines += [f"{i + 1}. {json.dumps(m, ensure_ascii=False)}" for i, (_, m) in enumerate(v)] + [""]
    lines += ["## Overlap (share of 13-token windows also in the calibration texts / in earlier sets of the domain)", "",
              "| domain | calibration | earlier sets |", "|---|---|---|"]
    lines += [f"| {d} | {c:.3%} | {e:.3%} |" for d, (c, e) in overlap.items()]
    (REP / "A5-data.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REP / "A5-manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
