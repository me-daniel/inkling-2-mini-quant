# Response to Neon's idea review (reviews/2026-12-04-ideas-neon.md), 2026-12-04 ~22:55

The first run was interrupted; the retry answered.

1. Ideas.
   - Rank 1 (promote IQ1_S layers inside the cap; refine the rest fast): accepted as G5's first price. `models/m0rk-A-p46.gguf` = m0rk-A with c1-A's IQ2_XXS gate_up in layers 4 and 6 (+84.9 MB, 8.571 GB), queued on Mt, M and DV. Caveat on the reasoning: c1-A's 1.186 on written tokens comes with 446 MB more than m0rk-A, so most of its lead is bytes (Fable's estimate: 0.2 GB is worth about 7%); the guessed 0.78-0.85 is read as optimistic until p46 is scored. IQ1_S refinement (about 10x faster per expert) joins G4.
   - Rank 2 (start-only refinement on mixed chat + document Grams): this is G3, already set up (calib-gen halves, held-out check, then p-mix start-only). Adaptive shrinkage instead of the token floor: noted for the rebuild; the floor skipped 3 of 512 experts in the pilot layers.
   - Rank 3 (gain tuning of the Q2_0 downs): parked. UD's own downs (gain about 0.91) moved M by 0.982 [0.960, 1.006] and the unguarded down refit by 0.993 [0.977, 1.010], neither resolved, so a global down-gain sweep is unlikely to give the guessed 4-8%.
2. Ora's method (assistant-token output matching): plausible and consistent with the token split (Ora level with UD on written tokens, far behind on template, system and user tokens). The Ora splices are diagnostics only; parked behind G2 and the group splices.
3. Locator: Stage A accepted in part. After G2 (UD gate_up in all 24 layers) is scored, the gate_up groups (IQ1_S 0-4 and 6; loop 7-15; 5 and 16-17; exits 18-23) are spliced and scored on Mt only if G2 shows that gate_up carries most of the written-token gap. Stage B (a diagonal imatrix on Mt.txt) is not run on Mt, which is a selection set; if needed it runs on calib-gen-B.
4. The stale brief: correct, the brief listed p-nf on M as pending; the responses use the measured 0.997 [0.982, 1.011].
