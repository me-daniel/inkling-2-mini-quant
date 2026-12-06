# Benchmark review (Fable, direction, 5 Dec 2026)

Short answer: the chat gap is real, nothing leaks, the stop rule holds. But the remaining 40% was never split, and G3 failed on an unfair guard.

1. Where the remaining gap sits: unknown, cheap to find. Measured (byte compare of every tensor, `m0rk-A-udgu` against UD): the files differ only in the 17 Q2_0 down tensors (1.6 GB), the attention tensors (0.6 GB, 0.2 GB of it below 8 bits) and token embedding plus output (0.5 GB). All else is byte-identical; metadata differs only cosmetically. Two splices finish the split: udgu + UD's Q2_0 downs, and udgu + UD's non-expert tensors, each on Mt and M. About 12 min GPU per run (log times).

2. The parts do not add up. Measured on M (run logs): UD's gate_up moves log KL by 0.182, UD's non-expert tensors by 0.024, its downs by 0.018. Sum 0.224; the three together are UD's file, total 0.284. So 0.06, a fifth of the gap, is interaction. Single swaps from the m0rk-A base understate: this touches the G5 prices and the "downs recover 6%" reading that parked the down arm. Inference: UD's gate_up and down gains (0.98, 0.92) are matched to each other; our downs sit at 1.0.

3. G3 failed on an in-sample guard. Measured (`analysis/a33-heldout.py:7-8`, `results/a33/heldout.md`): the document Gram used as the guard is the one arm A was fitted on, so 1.035 compares A in-sample with B out-of-sample. A scores 0.039 on its own Gram, 0.047 on unseen chat; unfitted codes score 0.068 on both. The proxy is weak anyway: in layer 7 A beats UD's codes by 28% and 9% in Gram error, yet the four-layer pilot beat them by 1.5% on documents and 0 on chat. Fair version: a held-out document Gram (calib-mixc chunks after 400, ~20 min GPU), or score p-mix on DV directly. Inference: expected gain about 1% on chat for four layers.

4. Not an artefact. Measured (per-token dumps): udgu / UD on written tokens 1.149; conversation bootstrap [1.114, 1.187], equal to the chunk bootstrap; geometric mean of chunk ratios 1.138 [1.099, 1.178]; without the top 1% of tokens 1.122; each of the 7 prompt sources 1.10 to 1.23. Times the 0.93 (inference) this is 1.06 to 1.07, above 1.05 either way.

5. The statistic is not fixed, and Ora depends on it. Measured: Ora / UD on written tokens is 0.996 [0.951, 1.040] as a ratio of sums, 0.948 [0.901, 0.996] as the geometric mean of chunk ratios (the statistic DV and M use). udgu / Ora: 1.153 or 1.200.

6. The gap is a tail, and front-loaded. Measured: udgu is closer than UD on 52% of written tokens, further on 40%; 86% of its excess sits in the top tenth of tokens. First 64 tokens the model writes: 1.24 [1.14, 1.35]; beyond 256: 1.10 [1.07, 1.14]. Mt is 65% thinking tokens from long traces, so short answers carry a larger gap than the headline. Top-token agreement on M: UD 90.6%, udgu 90.2%.

7. Leakage: none found. Measured: 0 shared 13-word runs between M replies, M prompts or any DV domain and calib-mixc, calib-gen, calib-code or the WikiText calibration; M prompts against calib-gen prompts 0 even at 8 words; the calib-gen halves split by prompt id; calib-gen is in no scored file. Guess: UD or Ora may calibrate on similar public prompts; but the gap is even across sources.

8. Reference: favours us if anything. Measured on 9 of the 85 shared Q8_0 attention tensors: ours decode identical to the reference's, UD's differ by 0.15 to 0.28%. Q8_0 sits 0.002 to 0.003 KL from the exact weights on documents (CL:1250), about 5% of a 2-bit file's KL; never checked on chat. Inference: too small to make 15%.

9. Selection bias is small; distance from the calibration text is not. Measured: v1.3 scored 0.937 on DV, 0.939 on A4, 0.931 on A5 (CL:1206, 1249), and 0.961 was a single registered arm. But p-nf against UD's codes goes 0.985 (DV), 0.997 (M), 1.010 (Mt written). M and Mt have now driven three decisions and are no longer fresh.

10. Not shown yet. Measured: udgu on DV is unscored, so "closer on documents" has no forecast; only 49% of written tokens and 70 of 84 conversations are scored; context is at most 1,024 tokens, the claim is for 16K. Missing by design: sampling, default effort, multi-turn, tools, free-running output. "Written tokens only" was chosen after Mt-all looked worse (udgu 1.30 overall, 1.4 to 2.1 on prompt and template tokens); the card should say so.

Fast route, by value per hour:
- the two splices of point 1 (about 1 h);
- a gain sweep (0.92, 0.96) on our Q2_0 downs with UD's gate_up in place (about 1 h; so far tested on documents only);
- a fair G3 or p-mix scored directly (3 to 4 h);
- only if the splices point at non-expert tensors: requantize them with a chat-template imatrix (minutes; file metadata: ours used the v6 text, UD conversations).

Owner questions:
1. Which statistic and margin decide "level on chat": ratio of token sums or geometric mean of chunk ratios, and against UD only or Ora too?
2. May G3 be rerun with a held-out document guard, although the rule already fired?

Check scripts (session scratchpad, may be cleared): `<scratchpad>`, `<scratchpad>`, `<scratchpad>`, `<scratchpad>`, `<scratchpad>`.
