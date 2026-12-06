# Response to the 5 Dec reviews (Fable high on benchmarks, Astra high on technical details, Neon high on angles), 2026-12-05 ~00:10

Context: `reviews/2026-12-05-context.md`. Reviews: `-bench-fable.md`, `-tech-astra.md`, `-angle-neon.md`.

## Accepted and done

- Split the remaining chat gap (Fable 1, Neon 1, agreeing): `scripts/a33-udne.sh` built m0rk-A-udgune (udgu + UD's non-expert tensors), m0rk-A-udgudn (udgu + UD's 17 Q2_0 downs and 13 .scale) and m0rk-A-udne (base + UD's non-experts), all verified; queued first on Mt, then udgune and udgudn on M. Kill line for the non-expert angle (Neon): udgune above 1.07 of UD on written tokens. udgu on DV is queued (Fable 10: "closer on documents" has no forecast yet).
- Queue completion (Astra 10): `scripts/kld-done.sh`, shared by gpuq and gpud, now also requires a per-token dump of the expected size (tested on a full, a truncated and a missing dump); Mt references always use the vg build with `--parse-special`.
- n_refined (Astra 8): counts non-skipped experts, not experts with sweeps (`scripts/refine-codes.py:1036`); tests 71 passed.
- Wording (Astra 1, 7): G3 "failed its prerequisite, so p-mix was never scored on M"; its Grams are routed-token-weighted (gen-A 34.85% of observations), arms use the p-nf initializer only.

## Accepted as open, for the owner

- The statistic for "level on chat" is not fixed (Fable 5, Astra 4). On written tokens udgu / UD is 1.149 as a ratio of token sums, 1.138 as a geometric mean of chunk ratios (the DV and M statistic), 1.125 with equal conversation weight; Ora / UD is 0.996 or 0.948. Times the cap-bytes factor the forecast lands 1.047 to 1.068 (Astra 2: 1.054 with the measured c1-A slope), so the stop rule fires under the registered statistic but sits within a few percent of the line under the others. Recommendation: keep the registered reading for today; for the release claim, fix a conversation-level statistic on the fresh chat set against both UD and Ora before it is opened.
- Fair G3 (Fable 3, Neon 2): the mixc guard was in-sample for arm A. Accepted as a flaw. Not rerun now: the Gram proxy is weak end to end (A beats UD's codes by 9-28% in Gram error, the pilot beats them by 1.5% on documents and 0 on chat), Fable expects about 1% on chat for four layers. Revisit only if the splices put most of the residual in gate_up.

## Noted

- No leakage (Fable 7); Q8_0 reference favours us if anything (Fable 8); the gap is a tail and front-loaded (Fable 6: first 64 written tokens 1.24); Mt covers 70 of 84 conversations and 51 of 53 contexts cross conversation boundaries (Astra 4): the fresh chat set scores conversations separately.
- Interaction (Fable 2): single swaps understate; the udgu-based splices measure it directly.
- Down gain sweep with UD's gate_up in place (Fable fast route 2) and Neon 3-5 (asymmetric targets, scale refinement, KL distillation): parked until the splits are in.
- Astra reports Sol subagents; its event log shows only shell commands, so their use is not confirmed. Its numbered findings were checked against the code where they changed anything above.
