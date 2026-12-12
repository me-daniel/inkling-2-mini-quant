# Plan: the next cycle after the 8.9G release (6 Dec 2026)

The 9 GB tier ships as c1-F2 (8,879,042,272 B; CHANGELOG 6 Dec, "Neon step-back and the pick rule"). This plan collects what that release leaves open, in the order it should run.

## Where the release stands (measured)

- Documents (DV): 0.769 of Ora, 0.686 of ISTA-IQ2_S, 0.939 of UD-IQ2_XXS.
- Chat (Mt, model-written tokens): 0.986 of Ora [0.942, 1.034], 0.982 of UD [0.947, 1.017], 0.775 of ISTA-IQ2_S. Level with Ora and UD, not a resolved win.
- Battery B: B1 78 / B3 47 / B4 55, level with Ora and Q8_0. B2 (simple tool calls) 70 against Ora 74 and Q8_0 78.
- BFCL multi-turn base (100 cases): F2 60%, Ora 54%, UD 54%, ISTA 63%. No tool-call gap (multi-turn or B2) is resolved at 100 items (paired tests in `results/a33/release.md`).

## 0. Confirm the 8.9G card's claims (first after the owner's GPU go, 7 Dec)

The quant guide's claim gate (7 Dec): a public claim rests on a set that did not pick the file. The card's document and chat lines rest on DV and Mt written, the pick rule's sets. GPU on hold until Daniel's go.

- Documents: A5 (built 1 Dec for v1.3, never used in the 9 GB work) on c1-F2, Ora 2.6bpw, UD-IQ2_XXS, ISTA-IQ2_S at the registered weights, Q8_0 reference, P = 3. Decides: the card's document line stays (c1-F2 closer than each rival, upper 95% bound below 1) or is reworded to what A5 shows.
- Chat: section 2's fresh chat set, moved up to here. Decides as stated there.

## 0b. Route A pilot first (owner, 7 Dec; amendment 35)

UD-IQ2_XXS as the base, our refinement on its codes (`scripts/a35-udr.sh`, 4 layers). If it passes amendment 35's rule, a full Route A build replaces section 1 as the next 9 GB file. If not, section 1b (whole-block matching on our base) is next. Tool traces (half A) join the Grams of whichever full build follows; half B is its tool guard (`docs/overfit-audit.md`).

## 1. Combined pilot: tool-call calibration and whole-block output matching (owner, 6 Dec)

One 4-layer pilot on the looped layers, both parts on the same conversation data (Q8_0's own replies, chat template, tool use included). It decides two things: whether the announce-and-stop mode goes away (B2 announce-and-stop count, B2), and whether whole-block output matching, the part of Ora's method we have not taken (Ora tunes scales end to end on about 7M conversation tokens; our refinement is per tensor), gains clearly more on Mt written than the per-tensor refinement did (c1-A to c1-b4: 1.191 to 1.002 of Ora). If it does, a file at or under Ora's 8.45 GB that matches Ora on chat becomes plausible, and both a v1.4 and the next 9 GB file use it. If it does not, stop; the current files stand.

Decides: tool-call fix yes/no; whole-block matching yes/no; a file at Ora's size yes/no.

### 1a. Tool-call calibration

Finding: amendment 33's refinement added an announce-and-stop mode ("I'll book that flight now." and no call) on 8-9 of 100 B2 items; c1-A, the same types before refinement, has none (B2 69 either way). The Grams hold few tool calls: about 43 in the 400 chunks of calib-mixc used, none in calib-gen, which carries half of the summed Gram.

Plan:
1. Build a tool-use calibration set: the model's own replies (Q8_0, chat template, `--parse-special`) on tool prompts disjoint from BFCL and battery B, including the step from reasoning into the call and multi-turn use of the result.
2. Capture it as a third Gram source next to mixc and gen; check the summed Gram's share of tool tokens.
3. Pilot on the 4 looped layers first (as amendment 33 did), scored on B2 announce-and-stop count, B2, Mt written and DV; scale only if B2 rises without losing Mt or DV.

Cost: about a day of CPU for the full re-refinement (guess from amendment 33's batches).

### 1b. Whole-block output matching

Tune the scales of one block (attention, gate_up, down) so the block's output matches Q8_0's on the conversation data, inputs from the quantized model's own earlier blocks. Pilot on the same 4 layers; scored on Mt written, M and DV against the per-tensor refinement of the same layers. Method and cost are not yet worked out (Astra structure review before code).

## 2. One check of the card's chat claim

- The fresh chat set (about 720 conversations) on the release file against Ora and UD, at GPU idle time, once. Decides: the card's "matches Ora and Unsloth on chat" stays, or the wording changes (trailing Ora by more than 1%).
- Dropped by the decision rule (owner, 6 Dec): the 16K re-measurement, more runs against the old 8.9G file, UD-Q2_K_XL (9.14 GB).

## 3. v1.3 (11.6 GB) follow-up

- The chat side check: a30-r against UD-IQ3_XXS on model-written tokens (queued), then the v1.4 decision (same-type non-expert splices and a 3-bit gate_up mixed-Gram refinement estimate if a30-r is not clearly closer).
- Battery B on a30-r and UD-IQ3_XXS (queued after the 9 GB task check).
- A v1.4 would carry both fixes: the mixed Grams and the tool-call source from step 1.

## 4. Ideas parked

- UD's attention gain (Q8_0 v/output, 0.956 on chat at c1-b2) is real, but local GPTAQ did not reproduce it (1.281, 1.087). An end-to-end attention compensation would need a different method.
- Neon's cut maps with layer 4 or 23 demotions priced behind F2 (0.990-1.001 of c1-b4 on chat, inferred); not built.
