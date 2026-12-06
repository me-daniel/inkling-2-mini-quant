You are the third reviewer (Gemini; the others are Claude and Codex models) on the Inkling 2 Mini quantization project. Two other reviews running now cover the size target and the overall trajectory; you bring NEW IDEAS. Read reviews/2026-12-04-target-prompt.md (the evidence brief), results/a33/mt-tokens.md, results/a33/a33.md, docs/plan-9gb-v2.md, and CHANGELOG.md from "### Amendment 33, set Mt split by token class" to the end.

The core problem: at about 8.5-8.7 GB, our base m0rk-A (UD-IQ2_XXS's exact type map, our encodings) is 1.40x further from the original than UD on the tokens the model writes in chat (thinking and reply), while Ora 2.6bpw is level with UD there. Our code refiner on 4 of 24 gate_up layers gained 3.9% on documents. Ora's card says: per-layer allocation by measured sensitivity, then PTQ with scales tuned to match the original's outputs on about 7M tokens of mixed conversations; its token embedding is Unsloth's. UD's imatrix comes from conversations.

Answer in at most 900 words, as numbered points. Label every claim measured (with file:line or URL), inferred or guess.

1. Up to three ideas that could close most of the 1.40x gap on model-written tokens at this size, ranked by expected gain per CPU/GPU hour on one shared 48 GB Mac. For each: mechanism, the cheapest falsifying test (one run, under 2 GPU-hours or 4 CPU-hours), and a guessed effect.
2. Ora's method: what part of it most plausibly explains its chat parity with UD, and what is the cheapest way for us to test that part (e.g. output-matching scale tuning on chat text for a few layers, or Ora's own tensors spliced into our base as a diagnostic)?
3. Is there a cheap read of WHICH layers or tensors carry the model-written-token gap (per-layer splice of UD tensors, routing statistics on chat text, per-layer output error on chat Grams), so the expensive rebuild goes where it pays?
4. One thing you think the other reviewers will miss.
