# Step back: best trajectory for the 8-9 GB Inkling 2 Mini file (Neon high)

Read first: CHANGELOG.md from "### Amendment 33, calibration-domain test" to the end, results/a33/mt-tokens.md,
reviews/2026-12-05-theory-neon.md, reviews/2026-12-05-theory-fable.md, scripts/refine-codes.py (head), scripts/gram-gu.sh,
analysis/gu-outerr.py. Do not open private/.

Goal (owner): one GGUF between 8 and 9 GB that beats Ora 2.6bpw and DASLab's GSQ-RCO IQ2_S on documents (DV) and on chat
(model-written tokens of Mt now; the frozen release statistic on a fresh conversation set later).

Facts (measured, Mt written tokens unless said):
- c1-A (8.93 GB) / Ora 1.191 on chat, 0.838 on DV. c1-A / ISTA IQ2_S 0.936 [0.877, 1.008] on chat, M mean 0.0746 vs 0.0855.
- UD's gate_up in all 24 layers on our base: udgu / UD 1.149 vs m0rk-A 1.420; udgu / stock gate_up (fa-ggml) 0.770.
- Calibration data explains little: stock gate_up from Unsloth's imatrix / ggml-org's 0.983, from model-written chat 0.981
  (Fable's R 0.067 and 0.075, kill line fired). Chat-calibrated non-experts 0.999.
- Our refiner on gen Grams: 4 down layers 0.968 vs the same on mixc Grams; 4 gate_up layers start-only (p-gen0) 0.972 vs
  p-nf (mixc, full sweeps) on chat, DV-python 1.011 (other domains pending).
- Output-weighted error tr(E G E^T)/tr(W G W^T), layers 10/15, top-4 experts, mixc | gen Gram: UD 0.067|0.065, 0.060|0.060;
  stock 0.074|0.072, 0.067|0.068; m0rk-A 0.071|0.070, 0.064|0.066; p-gen0 0.072|0.060, 0.064|0.058. UD's plain weight
  error is higher than stock (0.316 vs 0.307). UD stores gate_up with a per-expert F32 .scale.
- Running: p-mix0 = p-gen0's flags on mixc+gen Grams summed, rule: p-mix0 / p-gen0 <= 1.010 on chat and <= 0.990 on DV.

Owner's go (5 Dec): CPU and GPU for the scale-up. Plan if p-mix0 passes: refine gate_up in all 24 layers on mixed Grams.
Costs: a gate_up Gram is 2.7 GB per layer per capture (128 x 2304^2 f32); 101 GB disk free, so 20 more layers x 2 captures
(108 GB) do not fit at once; rolling batches of about 5 layers (capture mixc+gen text in one llama-imatrix run, refine,
splice, delete Grams). About 1 h GPU per batch, about 33 min CPU per layer at sweeps 0 (13 h for 24).

Questions, from one step back:
1. Is all-24-layer gate_up refinement on mixed Grams the best next move toward beating Ora on chat at 8-9 GB? Name a better
   or cheaper one if you see it (e.g. order layers by expected gain, sweeps, the downs too, a per-expert scale like UD's,
   size reallocation).
2. Which layers first, and what stop rule per batch, so a failing route stops early?
3. Any trap in summing Grams from two texts (token weighting, 400 + 400 chunks), in start-only vs full sweeps, or in
   reading p-mix0 against p-gen0?
4. Anything that makes the DASLab claim fully safe sooner?
Answer in numbered points, each with its evidence and a label (measured, inferred, guess), under 900 words.
