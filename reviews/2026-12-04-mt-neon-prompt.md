You are the third reviewer (Gemini; the others are Claude and Codex models) on a quantization project: a GGUF of the looped MoE model Inkling 2 Mini, about 8.5 GB, that must be closer to the original than Unsloth's UD-IQ2_XXS and Ora Computing's 2.6bpw file on documents and on model-written chat. You reviewed amendment 33 earlier today (`reviews/2026-12-04-a33-neon.md`, answered in `reviews/2026-12-04-a33-neon-response.md`). Read:

- `CHANGELOG.md` from "### Amendment 33, descriptive scores from the idle-time queue" to the end (new results: set M, the donor split on M, set Mt)
- `results/a33/a33.md` (all scores), `scripts/m-set.py` (how M and Mt are built), `patches/llama.cpp-pending/0012-*.patch`
- `CHANGELOG.md` lines 160-200 (earlier evidence that calibration text and imatrix source barely move KL) and line 349 (calib-mix holds chat-template conversations)

The new fact: m0rk-A's distance to UD-IQ2_XXS (geometric mean of chunk KL ratios) grows from 1.193 on documents (DV) to 1.326 on chat replies as plain text (M) to 1.566 on the same replies in the chat template (Mt). c1-A: 1.023, 1.131, 1.348. Ora: 1.221, 1.031, 1.221. Swapping in UD's non-expert tensors closes about 9% of the M gap and UD's Q2_0 downs about 6%; UD's gate_up in 4 of 24 layers about 15%. UD's imatrix comes from a conversation file (`imx_s0.conv.jsonl`). v1.3 (a30-r, 3-bit) is level with UD-IQ3_XXS on M; its Mt is being scored.

Answer in at most 800 words, numbered. Label every claim measured (file:line or URL), inferred or guess.

1. Mechanism. What most plausibly makes our expert encodings lose most in the chat template? Candidates we see: (a) the KL sits on the template tokens themselves (role markers, turn starts), where routing or attention differs; (b) chat text routes to experts that our Grams/imatrix under-weight (rare experts get less refinement: `--min-tokens 2304` skips them); (c) UD's codes are better everywhere and Mt only amplifies it because KL is larger there. Give the cheapest test on this Mac that separates them (llama-perplexity prints per-chunk KL only; we can patch it; we have per-expert Gram captures with token counts).
2. Should Mt (or M) replace DV as the deciding set for the 9 GB line's next registered steps, or stay a second reading? Argue from the owner's goal (users chat with the model).
3. Is there a cheap calibration change that would target the Mt gap directly (e.g. Grams captured on chat-template text, routing-weighted expert coverage), given that earlier imatrix-source changes moved KL by at most 0.0005 on S? What would falsify it in one run?
4. Anything in the Mt construction that could inflate the gap artificially (template rendering, BOS, special-token parsing only in the reference run, chunk boundaries cutting turns)?
