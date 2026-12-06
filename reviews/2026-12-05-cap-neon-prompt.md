# Best route under the new size cap (Neon high)

Read: CHANGELOG.md from "### Amendment 33, scale-up on c1-A" to the end (incl. "Owner decisions and the size cut"),
results/a33/mt-tokens.md, results/a33/a33.md, results/a25/prices.md, results/ora/weights.tsv, reviews/2026-12-05-attc2-neon.md.
Do not open private/.

New constraint (owner): the file must be under 8,900,000,000 B (hard cap 8.94e9). Fallback allowed only if nothing
promising appears in a few hours: c1-b3p at 8,974,593,760 B (under DASLab's 8,975,863,424 B).
State (measured; chat = Mt written tokens; docs = DV G):
- c1-b3 (8,932,126,432 B, c1-A types, batches 0-3 refined): chat 1.020 of Ora; c1-b3p (+ layer 7/12 gate_up IQ2_XS,
  +42.5 MB) chat 0.997 of Ora, 0.976 of c1-b3; docs c1-b3p / Ora 0.743, / UD 0.907, / DASLab 0.663.
- Batch 3 (layers 0-3 IQ1_S + 18 IQ2_S, single-visit) gave 1.000 on written tokens but 0.93 on user/system tokens.
- One gate_up step is 42,467,328 B. Running now on c1-b3, all 8,889,659,104 B: d20 (layer 20 IQ3_XXS -> IQ2_S),
  d23 (layer 23), swap (d20 + d23 + layer 7/12 promotion). Batch 4 (19-23) refining at c1-A types, Grams kept.
- Failed today: local GPTAQ attention compensation (1.281 / 1.087). Ruled out: calibration data alone, LS gain on downs.
- UD's 8-bit attention v/output gives 0.956 on chat (end-to-end tuned, not reproducible locally so far).

Questions (numbered answers, evidence-labelled, under 700 words):
1. Within 8.9e9 B, which reallocation of c1-A's map is best for chat without losing documents? List c1-A's promotions
   over m0rk-A with their byte cost and your best price estimate; which to demote (single-visit late layers, the
   layer 13/21 downs in NVFP4/IQ4_NL, layer 4/6/18 gate_up) and which looped layers to promote instead.
2. Is "Grams from the current file + one more sweep on the 12 looped gate_up layers" (your earlier rank 3, ~8-9
   compute-h overnight) still the best use of tonight's CPU, or something else? Expected gain and a pass line.
3. Any cheap end-to-end tuning that we can do without backprop (e.g. per-expert or per-layer scalar gains of
   attn_v/attn_output or gate_up chosen by measured KL on a small set, coordinate search with ~20 evaluations of
   13 GPU-min each)? Would it plausibly capture part of UD's 0.956 attention effect? Design + pass line, or "no".
