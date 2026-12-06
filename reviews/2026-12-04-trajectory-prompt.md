ROLE: you review the OVERALL TRAJECTORY of a quantization project as an outside engineer: where effort went, what paid off, what was wasted, and what the process should change. Not a code review. Reply in at most 10 numbered points, each labelled measured (with file:line), inference or guess, most decision-relevant first. Say plainly what to stop, start or keep. At most 3 short questions for the owner at the end, only if a decision truly needs them.

Read under ~/GitHub/inkling-2-mini-quant (never any private/ folder, never .env files):
- CHANGELOG.md: skim the "### " headings for the whole history (21 Nov to 4 Dec 2026), then read in full from "### Addendum H amendment 33" (line ~1259) to the end.
- docs/plan-9gb-v2.md, results/a33/a33.md, results/a33/mt-tokens.md, results/a33/pnf.md.
- reviews/ (file names and dates show which outside reviews ran and when; read 2026-12-04-*).

Context: one owner, one shared 48 GB Mac (GPU time is shared with other projects and yields to them), Claude as the main agent working autonomously with outside reviewers. Releases so far: v1 (21 Nov), v1.1 (23 Nov), v1.2 (24 Nov), the 8.9 GB file c1 (24 Nov, sibling repo inkling-2-mini-under10), v1.3 at 11.6 GB (3 Dec; beats Unsloth's UD-IQ3_XXS on documents and is level on chat). Now: amendment 33, a ~8.5-8.7 GB file that must beat UD-IQ2_XXS, Ora 2.6bpw and the other files that fit 16K context on 16 GB Macs, on documents and on model-written chat. A separate review of the size target itself is running; do not repeat it, judge the trajectory.

Questions:
1. Over the whole history, which lines of work produced the released gains, and which consumed time without changing a decision? Name concrete amendments.
2. Is the registration discipline (every change logged before its data, kill rules, second readings) paying for itself here, or has it become overhead that slows a one-owner release project? What would you keep and what would you cut?
3. Today's amendment 33 work: was the order of experiments right (pilot refinement of 4 layers, down arms, donor splits, sets M and Mt, per-token split)? What should have come first?
4. Measurement: DV has been used for dozens of selections; M and Mt were added late. Is the evaluation setup now adequate for a release claim at this tier, and what is the single biggest remaining blind spot?
5. Compute use: CPU refinement runs of 7-15 h, GPU in idle time behind other projects, a queue that starved itself for two hours today. What would make the next week faster without new hardware?
