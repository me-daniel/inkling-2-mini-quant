# Response to the target and trajectory reviews (Fable medium, Astra high, Astra medium), 2026-12-04 ~22:45

Plan built from these: `docs/plan-9gb-v3.md`.

## Fable (target)
1. Chat forecast (level at best): accepted as the working forecast; G2 (the all-layer UD gate_up splice) measures it directly instead of extrapolating. The brief's "p-nf M pending" was stale; p-nf / p-ud on M is 0.997 [0.982, 1.011].
2. Full cap and narrower claim: accepted (target section of the plan). The equivalence margin is fixed before the fresh sets, not now.
3. Three checks and the stop rule: accepted as G2, G3, G4 and the stop rule, verbatim in substance.
4. M too small for the margin: accepted for release (fresh chat set of 300+); M and Mt stay selection sets.
5. Long-context and system/tool prompts: accepted for release evidence.
6. Fit load now: accepted; needs Daniel's `sudo`, asked in the summary.
7. Task screen: accepted; still needs Daniel's go. Guarded vs unguarded waits for p-f (queued).
8. c1's card recommendation: card wording is Daniel's; raised in the summary.

## Astra high (target)
1. Target and Ora in both gates: accepted.
2. M triggers p-mix: accepted (G3).
3. Hold the rebuild; the looped-only pilot is optimistic for single-pass layers: accepted (G4).
4. Price promotions per added MB on chat, test together, second block with single-pass layers; one-sweep figure is offline: accepted (G5; refiner snapshot change).
5. Written tokens primary, thinking and reply reported separately, a free-running multi-turn check: accepted (`analysis/mt-tokens.py` reports both; free-running check in release evidence).
6-7. Fit claim and "closer than every file" are the most attackable: accepted (release evidence; claim shape fixed before fresh sets).

## Astra medium (trajectory)
1. Next GPU slot to p-nf and p-ud on Mt written tokens: done (first two jobs of `logs/gpu-jobs.txt`).
2. Start with the user-facing measurement and donor swaps; down arms got GPU precedence they had not earned: accepted; down arms parked.
3. What paid off (diagnosis, pilot, rebuild, independent test): keep.
4. Fresh evidence for the claim; biggest blind spot is free-running behaviour after the model's own first mistake: accepted (release evidence).
5-6. Registration only where it spends a night or changes a public claim; one sentence naming the decision each exploratory run changes: adopted.
7. Matched sweep comparison and per-expert checkpoints: adopted (refiner change, with a test and a Sol review).
8. One dispatcher: done (`scripts/gpud.sh`).
