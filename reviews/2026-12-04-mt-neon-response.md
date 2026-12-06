# Response to Neon on set Mt (reviews/2026-12-04-mt-neon.md), 2026-12-04 ~13:20

The prompt file reached Neon only through the repo index: `agy-ask.sh` reads the prompt after `cd` into a temp dir, so a relative prompt path comes through empty. Use absolute paths.

1. Mechanism. Accepted as the next test, and the key observation is accepted: from M to Mt, UD pulls away from all three other files by the same factor (about 1.18), while c1-A / Ora and m0rk-A / c1-A stay flat, so the extra Mt gap is something UD has and none of the others have. The four-layer gate_up swap did not close it.
   - Done: patch 0013 (`KLD_TOKEN_DUMP`, raw per-token KL), `analysis/mt-tokens.py` (classes special, system, user, thinking, reply from the template state; 27,083 scored tokens: 509 / 264 / 4,790 / 14,001 / 7,519). Queued: UD-IQ2_XXS, m0rk-A, Ora, c1-A on Mt with the dump (`logs/a33-mttok.out`). UD's rerun also checks the vg build against the pinned build (Mt 0.116182).
   - The tensor-class step (m0rk-A-udne on Mt, then UD's IQ1_S layers) waits for the token split: if the gap sits on reply and thinking tokens, the expert encoding stays the suspect; if on user and special tokens, the non-expert tensors and the imatrix source come first.
   - (b) rejected as Neon says: m0rk-A and c1-A were not built with the refiner's token floor.
2. Deciding set. Partly accepted. The registered pilot rules (p-nf, p-dn) stay as written. For part 4 (type map) and the rebuild, the registration will gate on DV and a chat set jointly; whether that is Mt-all or Mt-reply-only is decided after the token split, before any part-4 data.
3. Chat Grams. Deferred until point 1 locates the gap. If it is expert-side, Neon's gate is adopted: a held-out Gram check (8 experts, about 5 CPU-minutes) on an Mt-style dev Gram before any refinement, then two fast layers scored on Mt and DV. Adaptive shrinkage instead of the token floor: noted for the rebuild, not tested now.
4. Confounds.
   - BOS: checked (`tokenizer.ggml.add_bos_token` is false in Q8_0, UD-IQ2_XXS, Ora, m0rk-A and c1-A); no BOS is inserted, so no confound.
   - `--parse-special` only in the reference: agreed, not an inflator.
   - Conversations packed across chunk boundaries and 15 of 84 replies cut at the cap: the same text for every file, so it shifts the level and the token mix, not which file is closer; the token split shows how much each class weighs.
   - Template rendered by HF instead of llama.cpp's engine: not checked; it fixes one text for all files, so it matters only if the HF rendering differs from what users send. Parked.
   - Chunk bootstrap: conversations average about 646 tokens, so neighbouring chunks share little; kept, limitation noted.
