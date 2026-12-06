# Plan: a 9 GB tier v2 (draft 2, 3 Dec 2026)

Status: draft, revised after Fable's direction review (point by point below) and a Hub search. Nothing here is registered. The registration goes into `CHANGELOG.md` as a new amendment once step 0 has a result.

## Goal

A file for 16 GB Macs that is closer to the original than every public file that also fits 16K context in the strict GPU budget (11,453 MB) with 0.5 GB to spare. It would replace `Inkling-2-Mini-Metal-8.9G.gguf` (c1, 24 Nov).

## What changed since 24 Nov (measured unless marked)

- c1 is dominated. On DV, c1 / UD-IQ2_XXS = 1.035 [1.015, 1.053] (c1-A, with native downs: 1.023 [1.004, 1.043]), and UD is 446 MB smaller.
- The speed edge is gone in the apps too. Ollama 0.40.19 (26 Nov) ships llama.cpp b12734, which includes the Metal NVFP4 kernels (first release b12674). LM Studio's runtimes 2.83/2.84 map to b12720/b12877 by a user report (inferred to include them; no official note).
- A new, stronger rival. Ora Computing's `Inkling-2-Mini-Ora-2.6bpw.gguf` (8,449,059,776 bytes, 1 Dec) has 19,010 downloads and 184 likes in two days, and at least four repos re-host it. Its card claims KL 0.0585 against 0.0635 for UD-IQ2_XXS (−7.9%) on 64 out-of-domain replies with a BF16 reference, plus task gains (BFCL multi-turn 33.0 vs 27.2). Method: per-layer allocation by measured sensitivity, then PTQ with scales tuned to match the original's outputs on about 7M tokens of mixed conversations. Token embedding is Unsloth's, and the output layer starts from it. Not yet checked on our sets.
- Other new files in range (Hub scan, `scratchpad/inrange.txt`): Mungert 8.38-8.79 GB, eaddario DKL Q2_K 8.30 GB (3 Dec), Xylolabs and QUASAR/KarLexAI files at Unsloth's exact sizes, ISTA's IQ2_S unchanged (same bytes as our local copy, which c1 beats).
- c1's 16K fit misses the 0.5 GB rule: about 303 MB spare, projected. The fit cap for a new file is about 8.7 GB (inferred from c1's Metal bytes; a real load at an emulated 11,453 MB limit decides).

## The bar, and what we can probably reach (guess, to be replaced by step 0)

- If Ora's claim holds on DV, the bar is about 0.92 of UD at 8.45 GB.
- Our best path from c1-A (1.023 of UD): the gate_up refiner at 18-20 of 24 layers plus allocation. At 11.6 GB the refiner gave 0.919 on 22 layers (A4). Guess for 9 GB: 0.93-0.96, so about 0.95-0.98 of UD. That is better than UD but behind Ora.
- So the plan as drafted on 3 Dec morning would most likely produce a file that beats UD and loses to Ora. That is not "the best file at this size".

## Steps

0. **Bar check (GPU about 35 min).** Score Ora 2.6bpw on DV beside the existing UD-IQ2_XXS, c1 and c1-A logs (same Q8_0 reference, P = 3). First check that our build loads it and read its tensor types (CPU). Decision, fixed before the score:
   - G(Ora / UD) upper bound below 0.97: Ora's lead replicates. Steps 1-6 do not start. The choices go to Daniel (below).
   - G(Ora / UD) lower bound above 0.97: the lead does not replicate on our set. Steps 1-6 run, with Ora in the comparator set.
   - Otherwise: steps 1-3 only (one day), then a path check.
1. **Refiner support for IQ2_XXS and IQ2_XS (CPU).** Format layer done (below). Picker: the 16 best grids from a parity-projected pass, each with all 128 legal sign patterns (2,048 candidates per group, like IQ3_XXS), then sign-pair polish. On synthetic Grams this reached the brute-force optimum in 96-97% of rows (mean J 0.8% above), against 78-84% (5-7% above) for IQ2_S's three-pattern rule. Per-row output gain is logged. Sol reviews the diff.
2. **Base (GPU about 35 min).** UD's type map with this tier's own encoding wins kept (Fable 5): gain-1 Q2_0 downs (M0u, −0.0070 on S) and the reference-gain gate_up refit (M0rk, −0.0038), plus native NVFP4 at UD's 7 down slots. That is M0rk with the native downs spliced in. Scored on DV.
3. **Pilot with a kill check (GPU about 2 h, CPU about 3 h).** Grams (calib-mixc, 400 chunks, cand forward) for gate_up and down of layers 7 and 12 (IQ2_XXS) and 10 and 15 (IQ2_XS). Builds on DV, each against the base:
   - refined codes, no floor (v1.3's setting);
   - refined codes with the gain floor (attenuation guard: at this tier an unconstrained refit drove gain to 0.79-0.89, under10 CL:71-76);
   - UD's own codes in the same four tensors (diagnostic, never shipped).
   Kill rule: refined minus UD-codes not below 0 (CI) → stop the line. The offline Gram error is reported but decides nothing (R2).
4. **Prices before the full rebuild.** Price c1's promotions (layers 4 and 6 IQ1_S to IQ2_XXS, 13 and 18 to IQ2_S, 20 and 23 to IQ3_XXS) and the down-slot swaps on the pilot-refined base, and fix the type map at the fit cap first, so the long refinement runs at final types.
5. **Full rebuild (GPU about 3 h of captures, CPU about 10-12 h).** Groups of four or five layers, Grams deleted after each group. The down arm (GPTQ Q2_0 with the error-feedback start) runs only if step 3's down Grams show a held-out gain and a KL splice confirms it.
6. **Confirmation and release.** A fresh set (not yet chosen; A5 or A6 decided once a candidate exists), against UD-IQ2_XXS, Ora 2.6bpw and the best other file under the cap; stability battery; a real 16K load at an emulated 11,453 MB limit (Daniel's `sudo`); upstream and Hub re-checked before any card text (R10). Release by Daniel.

## Choices for Daniel if Ora's lead replicates

- (i) A real new lever: end-to-end scale tuning on top of the code refiner (backlog TQ T10). It is the one thing Ora does that we do not, and code search is the thing we do that Ora's card does not describe. Multi-day, uncertain.
- (ii) Retire the 8.9G file from the card's recommendation, and keep the 11.6 GB file (where v1.3 wins and Ora has no file) as the focus.
- (iii) Both: (ii) now, (i) as the next project.

## Fable's review (3 Dec), and what was taken

1. Only steps 1-3 before a path check: taken, and step 0 now comes first.
2. Size by fit (about 8.7 GB), with the UD-bytes build as a checkpoint: taken.
3. Kill check against UD's own codes in the pilot layers: taken (step 3).
4. Base before pilot, prices before the full rebuild, down arm into the pilot's capture: taken. IQ1_S stays out (not refinable yet; priced only as a type move).
5. Attenuation arm, offline error not deciding, the non-gate_up share, this tier's own encoding wins, R10: taken.
Fable's point that maths at 11.6 GB polishes a tie (1.013 [0.972, 1.048]) also stands. Fable did not know about Ora.

## Repo

The work runs here (refiner, scoring, DV and A5 sets, the a30 pipeline). `inkling-2-mini-under10` gets a pointer entry and keeps c1's record.

## Done so far (CPU)

- IQ2_XXS and IQ2_XS field access (scratch `iq2x_fmt.py`): on 11 experts in c1 layers 7 and 10 and UD layer 13, decode equals gguf-py bit for bit, writing every group back is byte-identical, 50 random legal edits per expert decode exactly, and d and scale bits stay untouched.
- Picker simulation (scratch `picker_sim.py`), numbers above.
