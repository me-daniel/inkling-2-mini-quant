You are a careful technical reviewer of quantization experiments (statistics, GGUF formats, llama.cpp). Check the plan below for technical flaws: wrong arithmetic, invalid inferences, confounds, selection on the evaluation set, and measurements that cannot answer the question asked. Do not praise.

Answer as a numbered list of at most 10 points. Each point: a label [measured] / [inference] / [needs source], one claim, and a concrete fix if any. Under 800 words.

## Setup (measured)

- Model: a looped MoE, 24 layers, width 2304, 128 experts top-8, fused gate_up 2304→2×1152 and down 1152→2304 per expert. Layers 6-17 run three times per token on the same weights (P = 3). The release stores layer 0-19 experts in NVFP4 and layers 20-23 in MXFP8.
- Metric: KL(Q8_0 ‖ file) per token at P = 3. DV = development set, 5 domains (python, javascript, german, english, math) × 12 documents × 4 chunks of 1024 tokens (second half scored). G(a/b) = exp(mean over domains of the per-domain mean log chunk-KL ratio), 95% CI by resampling documents within domains (10,000 resamples). DV selects; a fresh set A4 is built once at freeze and scored once.
- Base v2c-A (11,566,715,008 bytes): gate_up IQ2_XXS (layer 0), IQ2_XS (4), IQ2_S (1-3, 5-8, 12, 18), IQ3_XXS (9-11, 13-17, 19-23), refined by a full-input-Gram code search with an output-gain floor; downs = the release's own NVFP4 codes repacked losslessly (0-19), IQ4_NL (20-23); all attention Q6_K; output Q5_K; token_embd Q4_K (kept on the CPU by llama.cpp).
- Competitor UD (11,663,310,784 bytes, 96.6 MB more): same gate_up type map and byte-identical downs, its own gate_up codes (with per-expert F32 scales); attention mostly Q8_0 (by count: gate 18 Q8_0 / 1 Q6_K / 5 Q5_K; output 19 Q8_0 / 5 Q6_K; q 12 Q8_0 / 6 Q6_K / 3 Q5_K / 3 Q4_K; k, v, rel mostly Q8_0); attention bytes ≈ 628 MB vs our 529 MB; output Q5_K, token_embd Q4_K like ours.
- DV baselines: G(v2c-A / UD) = 1.068 [1.051, 1.086]; UD closer in 4 of 5 domains (python 0.973).
- Earlier, on a different set S (16 × 4096 tokens), with stock codes: attn_v of layers 6-17 Q6_K→Q8_0 (+7 MB) changed KL by −0.8% (CI below 0). Token_embd Q8_0 (+232 MB, CPU only) −3.0%. Combinations of single edits came out about 0.0004 KL (≈2%) worse than the additive prediction.

## Experiment B (registered before data; running, interim DV numbers)

Each step = one gate_up tensor moved 0.5 bpw = 42,467,328 bytes. All moved tensors refined with the same encoder and settings as the base.
- U: loop layers 6, 7, 8, 12 IQ2_S→IQ3_XXS (+170 MB): G vs v2c-A 0.941 [0.928, 0.955].
- Uc: once-run layers 1, 2, 3, 5 IQ2_S→IQ3_XXS (+170 MB): 0.973 [0.958, 0.988]. G(U/Uc) 0.968 [0.949, 0.986].
- d19: once-run layer 19 IQ3_XXS→IQ2_S (−42.5 MB): 1.037 [1.031, 1.043]. d20 partial, similar. d21-d23 pending.
- X = U + the four cheapest of d19-d23 (same bytes as v2c-A) is scored next; adopted only if its upper bound < 1. Interim reading: X will lose (about four demotions at ~+3.7% each against U's −6%).
- Release margin (registered): any own advance must reach G ≤ 0.97 with upper bound < 1 against v2c-A on DV before A4.

## Proposed next steps (not yet registered)

1. Diagnostic, donor tensors (never shipped): (a) v2c-A with UD's attention tensors (all attn_*, +~100 MB); (b) v2c-A with UD's 24 gate_up tensors and their scales. Purpose: split the 7% gap to UD between attention and gate_up encoding, to decide whether more encoder work is worth it.
2. Price list on v2c-A, own tensors, DV: (a) attention q, gate, output Q6_K→Q8_0 (from our own Q8_0 file; Q8_0 has no imatrix, so these are round-to-nearest); (b) attention k, v, rel → Q8_0; (c) output head Q5_K→Q4_K (−58 MB); (d) U split into pairs {6, 7} and {8, 12} (splices of the already refined tensors).
3. Candidate: under UD's byte limit, the best predicted combination of 2(a)-(d) (prices summed in log G), at most two assembled builds scored intact on DV; the 3% rule decides; then A4 once.
4. Thesis side test: single promotions of layers 5 (once-run, refined), 6 (loop, refined) and 18 (once-run, needs refining), to compare neighbours across the loop boundaries at similar depth.

Questions: Is step 1 informative given that donor gains need not add? Is selecting the candidate on DV and confirming on A4 sound with this many looks at DV (about 15 files)? Is the "price, then assemble, then measure intact" logic sound given the 2% non-additivity? Does step 4 actually separate depth from visit count? Anything mis-stated above?
