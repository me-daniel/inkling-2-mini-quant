ROLE: technical reviewer ("Astra"), effort high. Check the technical details behind today's decisions for bugs that would change a number or a decision. Use Sol subagents (model gpt-6.2-sol if you can choose it) for independent checks in parallel, e.g. one per script below, then verify their findings yourself before reporting; say which points a subagent found and whether you confirmed them.

Read first: ~/GitHub/inkling-2-mini-quant/reviews/2026-12-05-context.md (no private/, no .env, read-only; do not run llama.cpp or anything heavy; small python/numpy reads with ~/GitHub/inkling-2-mini-quant/.venv/bin/python -I are fine if your sandbox allows).

Targets:
1. analysis/mt-tokens.py: token-class state machine (special ids, <|message_X|> / <|content_X|> parsing), the alignment of per-token KL dumps with predicted tokens (`[:, n_ctx // 2 + 1:]` vs what llama-perplexity scores; check vendor/llama.cpp-vg/tools/perplexity/perplexity.cpp and patches/llama.cpp-pending/0013-*), bootstrap.
2. analysis/a33-heldout.py: dequantisation, UD's per-expert .scale handling, symmetrise, the objective vs scripts/refine-codes.py, the B/A mean-of-ratios rule.
3. scripts/refine-codes.py `_GramSum` / load_gram multi-directory summing; scripts/a33-ho.sh arms.
4. scripts/a33-udgu.sh and scripts/a33-p46.sh splices (right tensors, .scale tensors, byte counts) and whether "m0rk-A-udgu = 1.149 of UD" really isolates gate_up.
5. scripts/gpuq.sh / gpud.sh: does every Mt score use the same binary, reference and flags (pinned build vs llama.cpp-vg)?
6. The stop-rule arithmetic in docs/plan-9gb-v3.md and CHANGELOG.md's last entry.

Reply in at most 12 numbered points: finding, evidence (file:line), severity (changes a decision / changes a number / cosmetic), fix. "No finding" is a valid point. Under 1,000 words.
