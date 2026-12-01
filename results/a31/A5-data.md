# Amendment 31 data: the confirmatory set A5

Built by `scripts/a31-a5-data.py`; 12 documents x 4,096 tokens per domain (the model's tokenizer.json). Weights in G: python 1, javascript 1, german 0.5, english 1, math 1.
Calibration texts in the overlap check: calib-mix.txt, calib-mixc.txt, calib-code.txt, calib-gen.txt, calib-wt.txt, calib-wt1200.txt.

Snapshots (data/raw/battery/a31):

- allpages-de.json: sha256 e892b3df1b52b1de2282a3062b7a39578df1d4d615684cae7adb9d74e6c0ca35
- repo-ids.json: sha256 d41a6808e450d686f28caa31d7b2b9a92a5b9201d088c7dda64dee73c919d4f5
- search-javascript.json: sha256 bb9fe51d84d73450b794f6792494e56ac781230966f8f3223745cdc50d8b9901
- search-python.json: sha256 b3ceca612fd79d13bfb1179257ca7d2746370995d966988e3db1f465ee5b65b9

Skipped by the duplicate rule:

- en.wikipedia.org/?curid=84809217: shares 5.7% of its windows with earlier sets, calibration or A5 (build 2)
- en.wikipedia.org/?curid=84809207: shares 5.7% of its windows with earlier sets, calibration or A5 (build 1)

Replacements by rule:

- python: public-apis/public-apis replaced by harry0703/MoneyPrinterTurbo (public-apis/public-apis: fewer than 4096 tokens in eligible files)
- python: harry0703/MoneyPrinterTurbo replaced by Shubhamsaboo/awesome-llm-apps (harry0703/MoneyPrinterTurbo: fetch failed (56))
- python: Shubhamsaboo/awesome-llm-apps replaced by ytdl-org/youtube-dl (Shubhamsaboo/awesome-llm-apps: fetch failed (56))
- python: practical-tutorials/project-based-learning replaced by browser-use/browser-use (practical-tutorials/project-based-learning: fewer than 4096 tokens in eligible files)
- python: browser-use/browser-use replaced by debpalash/VoiceStudio (browser-use/browser-use: fetch failed (56))
- python: debpalash/VoiceStudio replaced by sherlock-project/sherlock (debpalash/VoiceStudio: fetch failed (56))
- python: NousResearch/hermes-agent replaced by Panniantong/Agent-Reach (NousResearch/hermes-agent: fetch failed (56))
- python: Panniantong/Agent-Reach replaced by openai/whisper (Panniantong/Agent-Reach: fetch failed (56))
- python: microsoft/markitdown replaced by D4Vinci/Scrapling (microsoft/markitdown: fetch failed (56))
- python: D4Vinci/Scrapling replaced by deepseek-ai/DeepSeek-V3 (D4Vinci/Scrapling: fetch failed (56))
- python: deepseek-ai/DeepSeek-V3 replaced by hacksider/Deep-Live-Cam (deepseek-ai/DeepSeek-V3: fetch failed (56))
- python: hacksider/Deep-Live-Cam replaced by nvbn/thefuck (hacksider/Deep-Live-Cam: fetch failed (56))
- python: AUTOMATIC1111/stable-diffusion-webui replaced by 3b1b/manim (AUTOMATIC1111/stable-diffusion-webui: fewer than 4096 tokens in eligible files)
- python: nextlevelbuilder/ui-ux-pro-max-skill replaced by odysseus-dev/odysseus (nextlevelbuilder/ui-ux-pro-max-skill: fewer than 4096 tokens in eligible files)
- javascript: affaan-m/ECC replaced by louislam/uptime-kuma (affaan-m/ECC: fetch failed (56))
- javascript: DietrichGebert/ponytail replaced by ryanmcdermott/clean-code-javascript (DietrichGebert/ponytail: fetch failed (56))
- javascript: ryanmcdermott/clean-code-javascript replaced by career-ops-hq/career-ops (ryanmcdermott/clean-code-javascript: fewer than 4096 tokens in eligible files)
- javascript: career-ops-hq/career-ops replaced by cloudflare/security-audit-skill (career-ops-hq/career-ops: fetch failed (56))
- javascript: cloudflare/security-audit-skill replaced by anuraghazra/github-readme-stats (cloudflare/security-audit-skill: fetch failed (56))
- javascript: Snailclimb/JavaGuide replaced by typicode/json-server (Snailclimb/JavaGuide: fewer than 4096 tokens in eligible files)
- javascript: addyosmani/agent-skills replaced by juliangarnier/anime (addyosmani/agent-skills: fewer than 4096 tokens in eligible files)
- javascript: react/create-react-app replaced by gorhill/uBlock (react/create-react-app: fewer than 4096 tokens in eligible files)
- javascript: microsoft/Web-Dev-For-Beginners replaced by Mintplex-Labs/anything-llm (microsoft/Web-Dev-For-Beginners: fewer than 4096 tokens in eligible files)

## python

`data/battery/A5-python.txt`: 12 documents, 49,160 tokens, sha256 4334ce60b33f20d703eb8873d0516e0ccbfd07a894e05e07e1cc8a91a510ea73

1. {"source": "github.com/ytdl-org/youtube-dl", "commit": "195f22f67933", "files": ["youtube_dl/utils.py"], "license": "Unlicense"}
2. {"source": "github.com/sherlock-project/sherlock", "commit": "9ea08b2c7357", "files": ["sherlock/sherlock.py"], "license": "MIT"}
3. {"source": "github.com/openai/whisper", "commit": "28769fcfe507", "files": ["whisper/decoding.py"], "license": "MIT"}
4. {"source": "github.com/TheAlgorithms/Python", "commit": "c6223c71d82c", "files": ["data_structures/binary_tree/red_black_tree.py"], "license": "MIT"}
5. {"source": "github.com/yt-dlp/yt-dlp", "commit": "2fb0f858686c", "files": ["yt_dlp/extractor/youtube.py"], "license": "Unlicense"}
6. {"source": "github.com/nvbn/thefuck", "commit": "ceeaeab94b5d", "files": ["thefuck/utils.py", "thefuck/types.py"], "license": "MIT"}
7. {"source": "github.com/3b1b/manim", "commit": "fafa083a4fb2", "files": ["manimlib/renderer/drawing.py"], "license": "MIT"}
8. {"source": "github.com/langflow-ai/langflow", "commit": "11a933756e08", "files": ["src/backend/base/langflow/agentic/helpers/code_security.py"], "license": "MIT"}
9. {"source": "github.com/odysseus-dev/odysseus", "commit": "d88c0a52234b", "files": ["src/agent_loop.py"], "license": "AGPL-3.0"}
10. {"source": "github.com/Graphify-Labs/graphify", "commit": "d249de367088", "files": ["graphify/extractors/engine.py"], "license": "Apache-2.0"}
11. {"source": "github.com/github/spec-kit", "commit": "5ee5bb425d44", "files": ["src/specify_cli/integrations/base.py"], "license": "MIT"}
12. {"source": "github.com/Comfy-Org/ComfyUI", "commit": "de95f0946742", "files": ["comfy_api_nodes/apis/__init__.py"], "license": "GPL-3.0"}

## javascript

`data/battery/A5-javascript.txt`: 12 documents, 49,162 tokens, sha256 c4695c79f85aebcb7e60ca9dec42eea495df547dfc470b0f4ab1c6d33c0d7130

1. {"source": "github.com/louislam/uptime-kuma", "commit": "cd7a6e4019d3", "files": ["server/server.js"], "license": "MIT"}
2. {"source": "github.com/anuraghazra/github-readme-stats", "commit": "9eb0c3cbb40d", "files": ["src/translations.js"], "license": "MIT"}
3. {"source": "github.com/trekhleb/javascript-algorithms", "commit": "a123b9017d53", "files": ["src/data-structures/tree/red-black-tree/RedBlackTree.js", "src/algorithms/math/matrix/__tests__/Matrix.test.js"], "license": "MIT"}
4. {"source": "github.com/typicode/json-server", "commit": "524c9cc94ced", "files": ["__tests__/server/plural.js"], "license": "MIT"}
5. {"source": "github.com/airbnb/javascript", "commit": "ce3f8e9a090d", "files": ["packages/eslint-config-airbnb/rules/react.js"], "license": "MIT"}
6. {"source": "github.com/vercel/next.js", "commit": "f7b654e875f4", "files": ["packages/next/compiled/webpack/bundle5.js"], "license": "MIT"}
7. {"source": "github.com/Leonxlnx/taste-skill", "commit": "952435f63ace", "files": ["skills/taste-skill/assets/objects/_print-core/print3d.js"], "license": "MIT"}
8. {"source": "github.com/juliangarnier/anime", "commit": "01b81be1df68", "files": ["src/layout/layout.js"], "license": "MIT"}
9. {"source": "github.com/gorhill/uBlock", "commit": "44e9c60956c3", "files": ["src/js/resources/json-edit.js"], "license": "GPL-3.0"}
10. {"source": "github.com/tt-a1i/archify", "commit": "f52dc31789b8", "files": ["experiments/atlas-3d/data-archify.js"], "license": "Apache-2.0"}
11. {"source": "github.com/mui/material-ui", "commit": "5855b60ccd5c", "files": ["packages/mui-material/src/TablePaginationActions/TablePaginationActions.test.js"], "license": "MIT"}
12. {"source": "github.com/Mintplex-Labs/anything-llm", "commit": "b01447009150", "files": ["frontend/src/locales/hi/common.js"], "license": "MIT"}

## english

`data/battery/A5-english.txt`: 12 documents, 49,163 tokens, sha256 0c03bfdf50a58954fcad1df78161ac2ff9e0702236522d9e849344e4595b7f2b

1. {"source": "en.wikipedia.org/?curid=84795854", "title": "Orun Oba Ado", "created": "2026-11-14T12:48:30Z", "revid": 1386482094, "license": "CC BY-SA 4.0"}
2. {"source": "en.wikipedia.org/?curid=84796661", "title": "National Spiritual Assembly of the Baháʼís of Iran", "created": "2026-11-14T15:49:34Z", "revid": 1386040905, "license": "CC BY-SA 4.0"}
3. {"source": "en.wikipedia.org/?curid=84800165", "title": "Belarusians in Poznań", "created": "2026-11-14T20:17:36Z", "revid": 1387290785, "license": "CC BY-SA 4.0"}
4. {"source": "en.wikipedia.org/?curid=84805992", "title": "2027 Nigerian presidential election", "created": "2026-11-15T12:35:38Z", "revid": 1388871701, "license": "CC BY-SA 4.0"}
5. {"source": "en.wikipedia.org/?curid=84808452", "title": "God of Waters (Sre folktale)", "created": "2026-11-15T19:22:01Z", "revid": 1388862219, "license": "CC BY-SA 4.0"}
6. {"source": "en.wikipedia.org/?curid=84809224", "title": "List of Hong Kong national security cases in 2022", "created": "2026-11-15T20:50:46Z", "revid": 1386219557, "license": "CC BY-SA 4.0"}
7. {"source": "en.wikipedia.org/?curid=84810490", "title": "Ukrainian jazz", "created": "2026-11-15T23:37:15Z", "revid": 1386159035, "license": "CC BY-SA 4.0"}
8. {"source": "en.wikipedia.org/?curid=84810621", "title": "List of Constitutional Crises", "created": "2026-11-16T00:03:59Z", "revid": 1387913424, "license": "CC BY-SA 4.0"}
9. {"source": "en.wikipedia.org/?curid=84818285", "title": "Norton Utilities version history", "created": "2026-11-16T07:16:02Z", "revid": 1386229286, "license": "CC BY-SA 4.0"}
10. {"source": "en.wikipedia.org/?curid=84824576", "title": "England–Spain football rivalry", "created": "2026-11-16T22:04:45Z", "revid": 1388647322, "license": "CC BY-SA 4.0"}
11. {"source": "en.wikipedia.org/?curid=84827653", "title": "List of compositions by Florence Price", "created": "2026-11-17T04:32:14Z", "revid": 1386619432, "license": "CC BY-SA 4.0"}
12. {"source": "en.wikipedia.org/?curid=84828230", "title": "Electoral threshold by country", "created": "2026-11-17T06:51:52Z", "revid": 1386287079, "license": "CC BY-SA 4.0"}

## math

`data/battery/A5-math.txt`: 12 documents, 49,164 tokens, sha256 aab715332cd5b4da393f7a78451e3c8545a101d2928b299f33775df00906af21

1. {"source": "arxiv.org/abs/2611.14914", "category": "math.PR", "license": "CC BY 4.0"}
2. {"source": "arxiv.org/abs/2611.14951", "category": "math.AP", "license": "CC BY 4.0"}
3. {"source": "arxiv.org/abs/2611.14966", "category": "math.OC", "license": "CC BY 4.0"}
4. {"source": "arxiv.org/abs/2611.14973", "category": "math.CV", "license": "CC BY 4.0"}
5. {"source": "arxiv.org/abs/2611.15034", "category": "math.AG", "license": "CC BY 4.0"}
6. {"source": "arxiv.org/abs/2611.15068", "category": "math.GR", "license": "CC BY 4.0"}
7. {"source": "arxiv.org/abs/2611.15075", "category": "math.CA", "license": "CC BY 4.0"}
8. {"source": "arxiv.org/abs/2611.15085", "category": "math.PR", "license": "CC BY 4.0"}
9. {"source": "arxiv.org/abs/2611.15132", "category": "math.NA", "license": "CC BY 4.0"}
10. {"source": "arxiv.org/abs/2611.15175", "category": "math.NA", "license": "CC BY 4.0"}
11. {"source": "arxiv.org/abs/2611.15196", "category": "math.AP", "license": "CC BY 4.0"}
12. {"source": "arxiv.org/abs/2611.15209", "category": "math.PR", "license": "CC BY 4.0"}

## german

`data/battery/A5-german.txt`: 12 documents, 49,163 tokens, sha256 5c04da0d2ccb22a2550bfcd530a36b835b13f115a725c92c136024eb2f9bd5e8

1. {"source": "de.wikipedia.org/?curid=5066366", "title": "Wellerode", "revid": 272133040, "rev_time": "2026-11-13T17:28:25Z", "license": "CC BY-SA 4.0"}
2. {"source": "de.wikipedia.org/?curid=1681718", "title": "Kastell Obernburg", "revid": 271192847, "rev_time": "2026-10-09T21:23:45Z", "license": "CC BY-SA 4.0"}
3. {"source": "de.wikipedia.org/?curid=6182296", "title": "Central London Railway", "revid": 257819557, "rev_time": "2025-07-12T03:25:19Z", "license": "CC BY-SA 4.0"}
4. {"source": "de.wikipedia.org/?curid=1672464", "title": "Mesut Özil", "revid": 272437500, "rev_time": "2026-11-24T16:04:09Z", "license": "CC BY-SA 4.0"}
5. {"source": "de.wikipedia.org/?curid=179", "title": "Augustus", "revid": 272305568, "rev_time": "2026-11-19T20:00:46Z", "license": "CC BY-SA 4.0"}
6. {"source": "de.wikipedia.org/?curid=9566", "title": "Franz Marc", "revid": 272528674, "rev_time": "2026-11-27T08:18:37Z", "license": "CC BY-SA 4.0"}
7. {"source": "de.wikipedia.org/?curid=758425", "title": "Liste von Persönlichkeiten der Stadt Augsburg", "revid": 272271820, "rev_time": "2026-11-18T15:59:01Z", "license": "CC BY-SA 4.0"}
8. {"source": "de.wikipedia.org/?curid=47922", "title": "Künstliche Befruchtung", "revid": 272161164, "rev_time": "2026-11-14T18:02:55Z", "license": "CC BY-SA 4.0"}
9. {"source": "de.wikipedia.org/?curid=5234951", "title": "Liste der Biografien/Pie", "revid": 272616321, "rev_time": "2026-11-30T05:06:47Z", "license": "CC BY-SA 4.0"}
10. {"source": "de.wikipedia.org/?curid=3880204", "title": "Otto Bräutigam", "revid": 272395888, "rev_time": "2026-11-23T03:03:59Z", "license": "CC BY-SA 4.0"}
11. {"source": "de.wikipedia.org/?curid=70542", "title": "Stalking", "revid": 272441194, "rev_time": "2026-11-24T18:20:20Z", "license": "CC BY-SA 4.0"}
12. {"source": "de.wikipedia.org/?curid=2678715", "title": "Unser Frauen (Memmingen)", "revid": 269069151, "rev_time": "2026-07-24T19:21:50Z", "license": "CC BY-SA 4.0"}

## Overlap (share of 13-token windows also in the calibration texts / in earlier sets of the domain)

| domain | calibration | earlier sets |
|---|---|---|
| python | 0.039% | 0.138% |
| javascript | 0.019% | 0.051% |
| english | 0.000% | 0.000% |
| math | 0.000% | 0.211% |
| german | 0.000% | 0.004% |
