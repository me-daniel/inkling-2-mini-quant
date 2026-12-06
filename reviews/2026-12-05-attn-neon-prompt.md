# Step back: UD's Q8_0 attention cuts our chat KL by 4.7% (Neon high)

Read first: CHANGELOG.md from "### Amendment 33, closing review and its gate" to the end, results/a33/mt-tokens.md,
reviews/2026-12-05-close-neon.md, scripts/refine-codes.py (head), patches/llama.cpp-pending/0008-*.patch. Do not open private/.

Facts (measured; Mt written tokens = chat, KL against our Q8_0 reference at P = 3; c1-b2 is our 8.93 GB file):
- UD-IQ2_XXS's attention tensors spliced into c1-b2: 0.941 [0.928, 0.952]. Output.weight is already UD's (identical),
  token_embd 1.000. Split: UD's 85 Q8_0 attention tensors 0.953 [0.941, 0.965]; UD's 59 Q6_K/Q5_K/Q4_K/IQ3_XXS 0.982.
  Q8_0 gain grows with position: first 64 written tokens 0.972, beyond 256 0.947.
- Weight space, layers 7/10/15 (attn_output, attn_k, attn_v, Q8_0 in both): relative error to BF16 UD 0.0058-0.0060, ours
  0.0055-0.0057 (ours = plain Q8_0 rounding of our BF16, identical to the reference's tensors); UD - ours 0.0016-0.0019
  of ||W||; least-squares gain 1.0000. So UD's Q8_0 attention is NOT closer to BF16 and still helps a lot.
- UD's other files: UD's expert codes are output-aware (worse plain error, better output error), per-expert F32 .scale.
- A role split is running: q+k (23 tensors), v+output (37), gate+rel (25), UD's Q8_0 into c1-b2.
- Our tools: refine-codes.py refines IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/Q2_0 expert codes under per-expert input Grams
  (LDLQ start + sweeps); Gram capture patch 0008 handles MUL_MAT_ID only (no dense MUL_MAT yet).

Questions:
1. What most likely explains it? Candidates: (a) error compensation (attention tuned against the quantized experts'
   output, GPTQ-sequential or GPTAQ-style asymmetric target); (b) a different source tensor (other decode of the
   checkpoint, e.g. MXFP8 upcast) that happens to sit closer to the true weights than our BF16; (c) something in the
   attention math (sinks, rel, gates) where tiny weight shifts change softmax temperature; (d) other. For each, a cheap
   discriminating test with a pass line (we can splice, score Mt in 13 GPU-min, and compute weight statistics on CPU).
2. If (a): the cheapest refiner for Q8_0 attention that captures it. Objective, which activations (quantized model vs
   reference), Gram sizes, code changes (dense Gram hook, Q8_0 encoder), CPU/GPU cost, expected gain, and a pass line.
3. Should we instead (or first) apply the same idea to the 2-bit expert refinement (Grams from the quantized file,
   asymmetric target)? Rank by expected chat gain per hour.
Numbered points, each with evidence and a label (measured, inferred, guess), under 800 words.
