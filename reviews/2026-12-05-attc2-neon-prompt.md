# Step back after the failed compensation arm (Neon high)

Read: CHANGELOG.md from "### Amendment 33, compensating attention" to the end, reviews/2026-12-05-attn-neon.md (your design),
reviews/2026-12-05-attc-sol.md, models/refined/a33-attc.json (per-tensor held-out errors, chosen alpha/lam, shifts),
scripts/attn-comp.py. Do not open private/.

Measured: your GPTAQ-style target, per tensor (37 Q8_0 attn_v/attn_output, layers 0-18), fitted on 25+25 chunks with
held-out choice of alpha in {0.125..1} and lam in {0.1, 1, 10}: held-out output error -1 to -2% per tensor (layer 0
attn_v -39%), weight shifts 1.4-10.6% of ||W||. End to end on Mt written tokens vs c1-b3p: full 1.281, half 1.087.
UD's attention moves only 0.0016-0.0019 of ||W|| and gives 0.956 (v+output, on c1-b2). Current best: c1-b3p
(8.97 GB), 0.997 of Ora on chat, ~0.78 on documents; batch 4 (layers 19-23) still to run; projected flat on chat.

Questions:
1. Why does the local objective fail so badly end to end (double compensation through 3 passes and 19 layers, fitting
   noise in X_q - X_r, the relative-error scale of looped layers 0.27-0.39, anything else)? Evidence-labelled.
2. Is there a cheap variant worth one more test (< 2 compute-h, no new C++): e.g. shifts capped to UD's size (alpha
   chosen so ||dW|| <= 0.002 ||W||), only layer 0-5 (non-looped, highest cosine), only attn_v, sequential refit of
   one layer at a time? Give the single best one, its expected result and a pass line, or say none.
3. Otherwise, what is the best way to finish the 9 GB file today: run batch 4 and ship c1-b3p(+b4) as "beats DASLab,
   beats Ora on documents, level with Ora on chat", or something else? Under 500 words, numbered.
