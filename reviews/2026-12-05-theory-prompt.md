ROLE: you turn a hypothesis into one decisive, cheap theory test for a quantization project. Read first ~/GitHub/inkling-2-mini-quant/reviews/2026-12-05-context.md (no private/, no .env, read-only), then the CHANGELOG.md entries from "### Amendment 33, residual split" to the end (written 5 Dec), results/a33/mt-tokens.md, results/a33/heldout.md, results/a33/a33.md, reviews/2026-12-05-bench-fable.md.

New since the context file (measured, 5 Dec ~02:45):
- Residual split on Mt written tokens, ratio to UD-IQ2_XXS: base m0rk-A 1.420; UD's gate_up in all layers 1.149; + UD's non-expert tensors 1.096; + UD's Q2_0 downs instead 1.070. Log shares of the base's gap: gate_up ~60%, downs ~20%, non-experts ~13%, interaction ~6%. On our base alone UD's non-experts give only 0.969.
- Our refiner equals UD's codes on chat in the gate_up layers it touches (1.010) and beats them on documents (0.985).
- Least-squares row gain on our Q2_0 downs (ours sit at gain 1.000, UD's at 0.86-0.91): worse on chat (1.019 on our base, 1.168 vs 1.149 on udgu). Not a gain mismatch.
- Size: ~3.5-4% chat gain per 100 MB; c1-A (8.93 GB) is 1.19 of Ora on written tokens but 0.84 of Ora on documents. Ora (KL/distillation-style, per its card) is worse than UD on documents (1.22) but level on chat (1.00). UD calibrates on conversations (inference from its docs). v1.3 at ~3 bits has no chat gap.
- Held-out Gram check: adding model-written chat Grams cut held-out chat Gram error 11% at +3.5% document Gram error (the document guard was in-sample for the documents-only arm).

Hypothesis (owner agreed to pursue it as theory): the 2-bit chat gap is mainly a calibration-domain effect across all three tensor groups (our imatrix and Grams come from document text; UD's from conversations; Ora optimises output KL), not an encoding-method deficit; at ~3 bits the noise is small enough that it does not show.

Owner goal: an 8-9 GB file that beats Ora and ISTA-DASLab at least (documents and chat).

Deliver:
1. The sharpest falsifiable form of the hypothesis and its competitors (e.g. method deficit, interaction/error accumulation through the 3 loop passes, template-token conditioning), each with the prediction that tells them apart.
2. One decisive test that costs hours, not days, on a 48 GB Mac (idle GPU, CPU fine), built from existing tools (llama-quantize with --imatrix, scripts/refine-codes.py, scripts/splice.py, gram capture scripts/gram-gu.sh, KL scoring on Mt written tokens and DV). Name the arms, the reading and a kill line fixed before data.
3. If the hypothesis holds: the cheapest route to "level with Ora on chat and closer on documents" at 8-9 GB, and the expected trade-off on documents (theory: what does a mixed objective cost?).
4. What would make you drop the line instead.

At most 8 numbered points, under 800 words, mark measured (file:line) / inference / guess. No flattery.
