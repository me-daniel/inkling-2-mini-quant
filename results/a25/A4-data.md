# Amendment 25 part 4 data: held-out set A4

Built by `scripts/a25-a4-data.py`; up to 12 documents x 4,096 tokens per domain (the model's tokenizer.json); German's weight in G is its document count / 12.
Calibration texts in the overlap check: calib-mix.txt, calib-mixc.txt, calib-code.txt.

Replacements by rule:

- javascript: node-red/node-red replaced by freeCodeCamp/freeCodeCamp (node-red/node-red: fewer than 4096 tokens in eligible files)

## python

`data/battery/A4-python.txt`: 12 documents, 49,161 tokens, sha256 89c70180273b7a765aec55c9c8f6d78e7eb23112716318d594e0f23ca4e0142b

1. {"source": "github.com/scipy/scipy", "commit": "231163756a18", "files": ["scipy/special/_add_newdocs.py"], "license": "BSD-3-Clause"}
2. {"source": "github.com/giampaolo/psutil", "commit": "c6b714536536", "files": ["psutil/__init__.py"], "license": "BSD-3-Clause"}
3. {"source": "github.com/yaml/pyyaml", "commit": "957ae4d495cf", "files": ["lib/yaml/scanner.py"], "license": "MIT"}
4. {"source": "github.com/pygments/pygments", "commit": "fd0c3e9e0bc6", "files": ["pygments/lexers/lisp.py"], "license": "BSD-2-Clause"}
5. {"source": "github.com/coveragepy/coveragepy", "commit": "8f4d404c8f90", "files": ["coverage/parser.py"], "license": "Apache-2.0"}
6. {"source": "github.com/statsmodels/statsmodels", "commit": "e2dc74a64b24", "files": ["statsmodels/tsa/statespace/mlemodel.py"], "license": "BSD-3-Clause"}
7. {"source": "github.com/huggingface/transformers", "commit": "539b6c4e16c3", "files": ["src/transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py"], "license": "Apache-2.0"}
8. {"source": "github.com/vllm-project/vllm", "commit": "6d779a4ff1f8", "files": ["vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/kernel.py"], "license": "Apache-2.0"}
9. {"source": "github.com/langchain-ai/langchain", "commit": "fbe26955936c", "files": ["libs/partners/openrouter/langchain_openrouter/data/_profiles.py"], "license": "MIT"}
10. {"source": "github.com/apache/airflow", "commit": "d900cf21c2ca", "files": ["providers/common/ai/src/airflow/providers/common/ai/operators/agent.py"], "license": "Apache-2.0"}
11. {"source": "github.com/ray-project/ray", "commit": "e4462656e827", "files": ["python/ray/experimental/sandbox/backend/gvisor.py"], "license": "Apache-2.0"}
12. {"source": "github.com/sgl-project/sglang", "commit": "7716b0dece68", "files": ["python/sglang/api/v1/api_types.py"], "license": "Apache-2.0"}

## javascript

`data/battery/A4-javascript.txt`: 12 documents, 49,163 tokens, sha256 ffbc6d7c7ca6a85e6139deeab4431cddbd5dd8c224c0a771b07bb5a612102d3f

1. {"source": "github.com/angular/angular.js", "commit": "47bf11ee9466", "files": ["i18n/closure/datetimeSymbolsExt.js"], "license": "MIT"}
2. {"source": "github.com/twbs/bootstrap", "commit": "1b39d1275bf5", "files": ["js/src/tooltip.js"], "license": "MIT"}
3. {"source": "github.com/atom/atom", "commit": "1c3bd35ce238", "files": ["spec/helpers/words.js"], "license": "MIT"}
4. {"source": "github.com/Semantic-Org/Semantic-UI", "commit": "f84dc09c6a9d", "files": ["src/definitions/modules/dropdown.js"], "license": "MIT"}
5. {"source": "github.com/ramda/ramda", "commit": "171b34e9d3b3", "files": ["source/index.js"], "license": "MIT"}
6. {"source": "github.com/mozilla/nunjucks", "commit": "fd500902d7c8", "files": ["nunjucks/src/parser.js"], "license": "BSD-2-Clause"}
7. {"source": "github.com/parse-community/parse-server", "commit": "38016b8fc8c6", "files": ["spec/RequestComplexity.spec.js"], "license": "Apache-2.0"}
8. {"source": "github.com/CesiumGS/cesium", "commit": "49f9cfe7c2c0", "files": ["packages/engine/Specs/Scene/Model/ModelReaderSpec.js"], "license": "Apache-2.0"}
9. {"source": "github.com/GoogleChrome/lighthouse", "commit": "ed5eb559f5bb", "files": ["third-party/ard/schema-validator.js"], "license": "Apache-2.0"}
10. {"source": "github.com/phaserjs/phaser", "commit": "02d8931b626d", "files": ["src/gameobjects/spritegpulayer/SpriteGPULayer.js"], "license": "MIT"}
11. {"source": "github.com/zloirock/core-js", "commit": "e30a60077716", "files": ["packages/core-js/internals/url-domain-to-ascii.js"], "license": "MIT"}
12. {"source": "github.com/freeCodeCamp/freeCodeCamp", "commit": "0ecad898e64b", "files": ["curriculum/src/filter.test.js", "tools/challenge-parser/parser/plugins/utils/i18n-stringify.test.js"], "license": "BSD-3-Clause"}

## english

`data/battery/A4-english.txt`: 12 documents, 49,163 tokens, sha256 65adbd22a7eb82c49423d95abcbe373b1e552c6ae213ee252a7f238d13986101

1. {"source": "en.wikipedia.org/?curid=84746339", "title": "Timeline of human impacts on the environment", "created": "2026-11-10T02:14:07Z", "revid": 1387474083, "license": "CC BY-SA 4.0"}
2. {"source": "en.wikipedia.org/?curid=84746896", "title": "History of LGBTQ rights under U.S. presidents", "created": "2026-11-10T04:03:41Z", "revid": 1388645411, "license": "CC BY-SA 4.0"}
3. {"source": "en.wikipedia.org/?curid=84750815", "title": "Murder of Anders Gustafsson", "created": "2026-11-10T13:17:08Z", "revid": 1386250211, "license": "CC BY-SA 4.0"}
4. {"source": "en.wikipedia.org/?curid=84754147", "title": "James R. Waters", "created": "2026-11-10T21:17:20Z", "revid": 1384986945, "license": "CC BY-SA 4.0"}
5. {"source": "en.wikipedia.org/?curid=84755516", "title": "Secret History (Procopius)", "created": "2026-11-11T01:23:03Z", "revid": 1387601704, "license": "CC BY-SA 4.0"}
6. {"source": "en.wikipedia.org/?curid=84756474", "title": "Rebellion of Yeshaq", "created": "2026-11-11T03:57:11Z", "revid": 1384975140, "license": "CC BY-SA 4.0"}
7. {"source": "en.wikipedia.org/?curid=84767949", "title": "2026 Delhi Republic Day parade", "created": "2026-11-12T10:37:09Z", "revid": 1388662339, "license": "CC BY-SA 4.0"}
8. {"source": "en.wikipedia.org/?curid=84770669", "title": "Manuel Costa de los Ríos", "created": "2026-11-12T17:38:10Z", "revid": 1387524489, "license": "CC BY-SA 4.0"}
9. {"source": "en.wikipedia.org/?curid=84772572", "title": "Northern IRA offensive (1922)", "created": "2026-11-12T21:52:47Z", "revid": 1385632971, "license": "CC BY-SA 4.0"}
10. {"source": "en.wikipedia.org/?curid=84780631", "title": "Nul Points (book)", "created": "2026-11-13T08:19:48Z", "revid": 1385721671, "license": "CC BY-SA 4.0"}
11. {"source": "en.wikipedia.org/?curid=84782166", "title": "Haplogroup R-S1194", "created": "2026-11-13T10:22:36Z", "revid": 1385822570, "license": "CC BY-SA 4.0"}
12. {"source": "en.wikipedia.org/?curid=84788847", "title": "Barcelonnette department stores of Mexico", "created": "2026-11-14T01:00:32Z", "revid": 1387836677, "license": "CC BY-SA 4.0"}

## math

`data/battery/A4-math.txt`: 12 documents, 49,163 tokens, sha256 5fb9bce024d2a2caeddf0528a205a80d46065ff91372a70d763c812866ef6485

1. {"source": "arxiv.org/abs/2611.14692", "category": "math.PR", "license": "CC BY 4.0"}
2. {"source": "arxiv.org/abs/2611.14737", "category": "math.ST", "license": "CC BY 4.0"}
3. {"source": "arxiv.org/abs/2611.14754", "category": "math.CO", "license": "CC BY 4.0"}
4. {"source": "arxiv.org/abs/2611.14771", "category": "math.GT", "license": "CC BY 4.0"}
5. {"source": "arxiv.org/abs/2611.14790", "category": "math.OC", "license": "CC BY 4.0"}
6. {"source": "arxiv.org/abs/2611.14803", "category": "math.NT", "license": "CC BY 4.0"}
7. {"source": "arxiv.org/abs/2611.14819", "category": "math.CO", "license": "CC BY 4.0"}
8. {"source": "arxiv.org/abs/2611.14831", "category": "math.NA", "license": "CC BY 4.0"}
9. {"source": "arxiv.org/abs/2611.14845", "category": "math.NT", "license": "CC BY 4.0"}
10. {"source": "arxiv.org/abs/2611.14847", "category": "math.DG", "license": "CC BY 4.0"}
11. {"source": "arxiv.org/abs/2611.14859", "category": "math.AP", "license": "CC BY 4.0"}
12. {"source": "arxiv.org/abs/2611.14906", "category": "math.CO", "license": "CC BY 4.0"}

## Overlap (share of 13-token windows also in the calibration texts / in A3 / in DV)

| domain | calibration | A3 | DV |
|---|---|---|---|
| python | 0.021% | 0.346% | 0.035% |
| javascript | 0.002% | 0.025% | 0.060% |
| english | 0.000% | 0.000% | 0.000% |
| math | 0.000% | 0.056% | 0.081% |
