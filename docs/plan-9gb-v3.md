# Plan: the 9 GB tier, v3 (4 Dec 2026, ~22:45)

Replaces the steps of `docs/plan-9gb-v2.md` from step 4 on. Built from today's results and four reviews: Neon on new ideas (`reviews/2026-12-04-ideas-neon.md`), Fable on the target (`reviews/2026-12-04-target-fable.md`), Astra high on the target (`reviews/2026-12-04-target-astra.md`), Astra medium on the trajectory (`reviews/2026-12-04-trajectory-astra.md`); answers in `reviews/2026-12-04-target-trajectory-response.md`.

## Where we are (measured)

- Base m0rk-A (UD-IQ2_XXS's type map, our encodings, UD's bytes): 1.19 of UD on documents, 1.33 on chat replies, 1.42 on the tokens the model writes in the chat template. Ora is level with UD on written tokens. abenzerps is 1.26 of UD on chat replies.
- Pilot, 4 looped layers of gate_up: documents 0.961 of the base and 0.985 of UD's codes in the same layers; chat replies 0.956 of the base, level with UD's codes (0.997 [0.982, 1.011]).
- The refiner's first step gives 92% of its objective reduction, one sweep 97%.
- v1.3 (11.6 GB) holds against UD-IQ3_XXS on documents and chat. Only the 2-bit line has the chat gap.

## Target

A file for 16 GB Macs at 16K context with 0.5 GB spare, sized up to the measured fit cap (about 8.7 GB, to be measured), with a UD-bytes checkpoint for a same-bytes row. Claim shape, fixed before the fresh sets: closer than UD and Ora on documents (resolved), and on chat written tokens either resolved closer or inside an equivalence margin fixed beforehand; the card says which. A forecast (Fable, inference): documents reachable, chat about level with UD, not a resolved win.

## Gates before the full rebuild (50-100 CPU-hours held until they pass)

1. **G1, pilot on written tokens.** p-nf against p-ud and m0rk-A on Mt written tokens (GPU queue, first).
2. **G2, splice forecast.** m0rk-A with UD's gate_up in all 24 layers (`models/m0rk-A-udgu.gguf`, built) on Mt, M and DV. Since p-nf equals UD's codes on chat, this is the chat forecast of a full gate_up rebuild at UD's bytes.
3. **G3, p-mix** (registered, its trigger fired on M): routed-token-weighted Grams, start-only, after the held-out Gram check. Needs a chat-template Gram capture of the 4 pilot layers.
4. **G4, linearity.** Two non-looped layers (one IQ1_S, which refines about 10x faster), start-only, against UD's codes there.
5. **G5, prices at the cap.** Promotions priced by written-token gain per Metal MB with DV alongside, the best ones tested together. First price (Neon): layers 4 and 6 IQ1_S to IQ2_XXS (`m0rk-A-p46`, +85 MB). If G2 shows gate_up carries most of the gap, grouped UD gate_up splices (IQ1_S 0-4 and 6; 7-15; 5 and 16-17; 18-23) locate it first.

Stop rule (fixed now): if G2 times the cap-bytes gain stays above 1.05 of UD on written tokens and G3 does not beat UD's codes on M, the rebuild does not start; the choice (pause the line, or move the compute to v1.3's successor) goes to Daniel with the numbers.

## Release evidence (after a candidate exists)

- A real 16K load at an emulated 11,453 MB limit, measured early on a file near the cap (needs Daniel's `sudo`).
- Fresh documents and a fresh chat set of 300+ conversations, including multi-turn and 4-8K prompts with a system prompt and tool schema, opened only after the candidate and rule are frozen.
- A free-running screen (multi-turn instruction retention, tool call and use of its result; BFCL multi-turn and IFEval) against UD and Ora. Needs Daniel's go.

## Process changes (from the trajectory review)

- One GPU dispatcher (`scripts/gpud.sh`, ordered `logs/gpu-jobs.txt`) instead of competing queues.
- Registration only for runs that spend a night or change a public claim; descriptive runs batched in one dated entry. Every exploratory run names the decision it can change.
- Down-projection arms parked (UD's own downs recover about 6% of the chat gap, not resolved).
- Refiner: resume from finished experts and save the one-sweep state inside a multi-sweep run, so the sweep count is chosen on matched end-to-end KL.

## Status (4 Dec, ~23:55)

- Owner: "closer on documents, level on chat" is enough to release.
- G1: the refiner equals UD's codes on written tokens (1.010 [0.990, 1.029]). G2: UD's gate_up everywhere still leaves 1.149 [1.115, 1.187] of UD on written tokens. G3 failed its document guard (1.035 > 1.02).
- Stop rule fired. The rebuild is on hold pending Daniel's choice. Descriptive queue runs continue.
- 5 Dec reviews (`reviews/2026-12-05-reviews-response.md`): no leakage, no number-changing bug. Next: split the residual with UD's non-expert tensors and Q2_0 downs on top of udgu (queued first). Open for the owner: the statistic for "level on chat" (token sums 1.149, chunk geometric mean 1.138, equal conversation weight 1.125 for udgu / UD).
- Release chat statistic frozen (CHANGELOG 5 Dec): equal weight per conversation, written tokens, paired 90% bootstrap against UD and Ora separately, "level" = both CIs inside [1/1.05, 1.05]; fresh set of about 720 fully scored conversations, built only once a candidate exists.
