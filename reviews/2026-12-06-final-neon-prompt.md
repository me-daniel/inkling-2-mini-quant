# Final pick for the 9 GB tier: neither candidate passed the document guard (Neon high)

Read: CHANGELOG.md from "### Amendment 33, final candidates under the cap (2026-12-06" to the end; reviews/2026-12-05-cap-neon.md (your map from last night).

Goal (owner): a GGUF of Inkling 2 Mini that beats Ora (2.6bpw, 8.45 GB) and DASLab's ISTA-IQ2_S (8,975,863,424 B) on chat (Mt, KL on model-written tokens, the tight race) and documents (DV, geometric mean over 5 domains, we lead by 23-34%). Size: "get under 8.9GB, 8.94 hard cap".

Measured (ratios, chunk bootstrap 95%):
- c1-b4 (8,932,126,432 B, over 8.9e9, under 8.94e9): Mt written vs Ora 1.003; DV vs Ora 0.743, vs ISTA 0.663.
- c1-F1 (c1-b4, layer 21 down IQ4_NL -> refined Q2_0, layers 7/12 gate_up IQ2_XXS -> IQ2_XS; 8,879,042,272 B): Mt vs c1-b4 1.003 [0.986, 1.019]; DV vs c1-b4 1.040 [1.031, 1.051].
- c1-F2 (F1 + layer 20 gate_up IQ3_XXS -> refined IQ2_S + layers 6/8 IQ2_XXS -> IQ2_XS; same bytes): Mt vs c1-b4 0.985 [0.966, 1.002], vs Ora 0.986 [0.942, 1.034]; DV vs c1-b4 1.035 [1.022, 1.048], vs Ora 0.769, vs ISTA 0.686.
- Registered rule: lowest Mt among candidates with DV vs c1-b4 <= 1.010. Both fail it.
- Running now (no data yet): c1-F3 = c1-b4 + refined layer 20 IQ2_S only (8,889,659,104 B).

Questions:
1. Which file should be the release candidate, and what rule should pick between F2, F3 (once scored) and c1-b4? Fix the rule now, before F3's data. Is the DV guard against c1-b4 still the right guard, given our DV lead over the rivals is 23-31% and chat is the tight race?
2. Is there a better map within 8.9e9 B from parts already on disk (refined tensors: layer 21 down Q2_0, layer 20 IQ2_S, layers 6/7/8/12 IQ2_XS; m0rk-A's types for every layer; c1-A's) that keeps layer 21's down at IQ4_NL? Example: c1-b4 - layer 20 IQ2_S - layer 23 IQ2_S (or layer 4 IQ1_S) + layers 6/8 IQ2_XS. Price each with the measured numbers.
3. One line each: anything that would make you stop and go back to the 8.975 GB fallback?
Answer in under 500 words, label each number measured / inferred / guess.
