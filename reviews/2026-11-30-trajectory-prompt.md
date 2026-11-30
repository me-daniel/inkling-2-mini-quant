ROLE: you review the TRAJECTORY of a quantization project. Judge whether the queued work can reach the goal, what to change in the queue tonight, and what to drop. Reply in at most 10 numbered points, each labelled measured, inference or guess, most decision-relevant first. Be concrete (which run, which layers, how many CPU or GPU hours). Saying "no" to an option is fine.

## Goal and rule
A GGUF of a looped MoE model (24 layers, 128 routed experts, fused gate_up expert tensor plus a separate down tensor; layers 6-17 run three times per token) at or below 11,663,310,784 bytes that is closer to the BF16 model than Unsloth's UD-IQ3_XXS file (called UD). Metric: G = exp(mean over domains of the mean log ratio of chunk KL to BF16), paired document bootstrap within domains. Registered win rule: G <= 0.97 against UD with the 95% upper bound < 1, on fresh documents (the test set DV was used for selection many times; the fresh set A4 was scored once). Project preference: our own methods; files built with UD's tensors are diagnostics only, never shipped.

## Where we are (measured)
- Current best file c1: 11,658,506,368 bytes (4.8 MB headroom). Same tensor types as UD everywhere except gate_up of layers 8 and 12 (promoted). Attention types already match UD's (Q6_K/Q8_0).
- c1 vs UD: DV 1.014 [0.995, 1.034]; A4 (48 fresh documents, 4 of 5 domains, German pending) 1.022 [0.998, 1.047]. A4 per domain c1/UD: python 0.982, english 1.001, javascript 1.031, math 1.077. c1 vs our previous release v2c-A: A4 0.943 [0.927, 0.958].
- Donor diagnostic: c1 with UD's gate_up codes (and UD's per-expert scales) in the 22 layers of equal type: 0.974 [0.964, 0.986] vs UD; 0.961 [0.944, 0.979] vs c1. The same swap on v2c-A gave 0.955; 88% of it survives on c1. Earlier split of v2c-A -> UD: UD's attention 0.975, UD's gate_up 0.955, output/embedding/late downs 0.998.
- So matching UD's gate_up codes alone does NOT reach the 0.97 rule; we need gate_up codes better than UD's, or gains elsewhere.

## How our gate_up codes are made
llama-quantize with an imatrix gives starting codes (IQ2_S / IQ3_XXS). A refiner then runs coordinate descent over grid indices and signs per expert, block scales fixed, minimising J = tr(E H E^T), E = dequantized - BF16, H = G + 0.1 diag G, G the uncentred input Gram of that expert from 400 chunks of calibration text (about 2.6 CPU hours per 4 layers on 4 workers). A floor forbids any row's output gain (q H w^T / w H w^T) from dropping below llama-quantize's (added earlier after gain losses hurt KL). UD's file also carries a per-expert scale tensor on these gate_up tensors; ours does not.

## New code audit (measured, just finished)
On the Gram from NEW calibration text (the model's own answers, see a26 below), which neither v2c-A nor UD saw, full error tr(dW G dW^T)/tr(W G W^T), trace-weighted, both halves:

| layer | llama-quantize start | UD | v2c-A (refined on old text) | a26 (refined on THIS Gram, in-sample) |
|---|---|---|---|---|
| 6 | 0.0355 | 0.0214 | 0.0237 | 0.0179 |
| 7 | 0.0372 | 0.0239 | 0.0255 | 0.0186 |
| 8 | 0.0381 | 0.0259 | 0.0276 | 0.0194 |
| 12 | 0.0382 | 0.0253 | 0.0281 | 0.0191 |

Output gain (1 = no attenuation): start 0.995-0.998, UD 0.998-0.999, v2c-A 1.002-1.009, a26 1.008-1.012. Energy ratio <q,q>/<w,w>: UD about 1.064-1.069, v2c-A 1.064-1.081, a26 1.066-1.083.
Reading so far (inference): out of sample, UD's codes beat our refined ones by 7-10% on this error; in sample ours look 25% better, so the refiner overfits its calibration Gram, and the gain floor pushes our output gain above 1 where UD sits at about 1.

## Queue (all registered)
1. a26, calibration text: Grams from 400 model-generated answers (python, javascript, german, english, math, 80 each) instead of mixed web text, refine gate_up 6, 7, 8, 12, 15, 16, 20, 21, splice into v2c-A, score on DV against v2c-A. Refining ends 03:30, score about 05:00.
2. a28, optimizer: same Grams and settings for layers 6, 7, 8, 12, but start from a GPTQ/LDLQ-style error-feedback pass (H = U U^T, each group targets w - f U_b^-1) instead of llama-quantize's codes. Arm L keeps the floor per row (only rows where J and gain are not worse); arm Lu drops the floor. Offline on 4 experts, final J relative to today's refiner: L 0.94-0.96, Lu about 0.80 (unfloored output gain 0.995 vs 1.008-1.014). Arms run in sequence, about 2.7 CPU h refine plus 1.5 GPU h DV score each; results about 09:30 and 14:00.
3. a27, visit coupling: for looped layers, Gram M = sum_p G_p + 2 sum_{p<q} C_pq (cross-visit terms, the Gram of summed inputs per token and expert), against a pooled-Gram control. Capture on GPU this morning, refine and score Monday night. Per-visit splice on layer 6 earlier: visit 1 only 0.992, visit 2 0.996, visit 3 0.998, all three 0.985 against v2c-A (roughly additive, all single-visit intervals include 1).
4. Then one full rebuild of all gate_up layers with the winners (about 16 CPU h), scored on DV and the fresh set; a second fresh set may be needed for the final claim.
Machine: one Mac, 48 GB, one GPU job and one heavy CPU job at a time; they can overlap.

## Questions
A. Is this trajectory likely to reach G <= 0.97 vs UD? Given the audit, is the order right, and is anything queued not worth its hours?
B. Should we queue tonight (i) an attention fallback (attention types already equal UD's; what would remain there: codes within Q6_K tensors, rotations, something else?) and/or (ii) a math fallback (more math in the calibration text, since math is where UD leads most)? If yes, what exactly and where in the queue.
C. Is it worth making codes extremely similar to UD's (e.g. start the refiner from UD's codes, regularise toward them, or copy their per-expert scale trick) and spend the effort on gains elsewhere instead? Weigh the measured audit and donor numbers, how much "elsewhere" could plausibly give, and the project preference for own methods.
D. What does the audit say the refiner should change (regularisation strength, gain target of 1 instead of a floor, Gram mixing, per-expert scale, more calibration text), and is any of it a cheap CPU-only pilot that should run before a28 or beside it?
