# Step back: closing the last few percent to Ora on chat (Neon high)

Read first: CHANGELOG.md from "### Amendment 33, scale-up on c1-A" to the end, results/a33/mt-tokens.md, results/a33/a33.md,
reviews/2026-12-05-scale-neon.md (your earlier review), scripts/a33-scale.sh, scripts/refine-codes.py (head and argparse),
scripts/gram-gu.sh. Do not open private/.

State (measured, Mt written tokens = chat; DV = documents; all files 8,932,126,432 B):
- c1-A -> c1-b0 -> c1-b1 -> c1-b2 against Ora on chat: 1.191 -> 1.101 -> 1.048 -> 1.020; on DV c1-b1 / Ora 0.776.
- c1-b2 / Ora by class: thinking 1.023, reply 1.014, first 64 written tokens 1.003, beyond 256 1.030.
- Batch gains on chat shrink: b0 0.924 (4 looped layers + 4 downs), b1 0.952 (5 looped + 2 downs), b2 0.973 (3 looped,
  2 single-pass + 2 downs; thinking 1.000, reply 0.919).
- Remaining: batch 3 (layers 0 1 2 3 18, IQ1_S x4 + IQ2_S, 4 Q2_0 downs) and batch 4 (19-23). Projection: c1-b4 / Ora
  0.99-1.00 on chat. The release rule for chat: "level" = both CIs inside [1/1.05, 1.05], "closer" = CI below 1.
- Settings used everywhere: gate_up --sweeps 0 --init ldlq (92.3% of the 4-sweep J drop), downs --sweeps 1; Grams from
  cand.gguf (an older 11.5 GB file) at P = 3, calib-mixc 400 chunks + calib-gen 400 chunks summed; non-experts and
  output/token_embd untouched (UD's types, ggml-org imatrix). UD's non-experts on our base gave 0.969 earlier (m0rk-A-udne).

Question: after batch 4, what is the cheapest route from about level to clearly closer than Ora on chat (target c1 / Ora
<= 0.95 on Mt written tokens) without losing documents, inside 8-9 GB? Rank 3-5 candidates by expected gain per compute
hour, e.g. one more gate_up sweep on the looped layers, Grams captured from the current file (c1-b2 activations instead
of cand.gguf, i.e. sequential error propagation), non-expert refinement (attention, output head) on mixed Grams, UD's
non-experts, a small type promotion within the 9 GB cap (c1-A is 8.93 GB; 68 MB headroom), refining downs in NVFP4 layers.
For each: evidence with labels (measured, inferred, guess), cost, and a one-line test with a pass line. Under 800 words.
