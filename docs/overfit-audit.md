# Overfitting audit and eval-set roles (7 Dec 2026)

Daniel asked whether we overfit to our own benchmarks and should diversify. Sources for every number are named; nothing new was measured for this note.

## Findings

1. Documents: no sign of overfitting from reuse. The 11.6G file's edge over UD-IQ3_XXS was the same on the selection set and on two sets it never saw: DV 0.937 [0.919, 0.956] (`results/a30/a30.md`), A4 0.939 [0.914, 0.964] (`results/a30/a4.md`), A5 0.931 [0.909, 0.952] (`results/a31/a31.md`). The same check for the 8.9G file runs now (amendment 34, A5).
2. Chat: the 8.9G file's chat standing depends on the set. Against UD-IQ2_XXS it is 0.982 [0.947, 1.017] on Mt written tokens, the set the pick used, but 1.047 [1.002, 1.094] on M, the same answers as plain text. Against Ora it is 0.986 on Mt and 0.857 on M (`results/a33/release.md`). The pick took the lowest Mt among arms within about 1% of each other, below Mt's interval width, so some winner's curse is likely (inferred). The card's "about the same on chat" needs the fresh chat set.
3. Mt is worn out as evidence. 57 files were scored on it (`logs/ppl-final-*-Mt-P3.log`), and every guard in the 9 GB cycle read it. It has 84 conversations in 53 chunks. It stays a selection set and carries no claim.
4. Blind spot, the real overfit: we fit what we calibrate and measure. The refinement added an announce-and-stop failure on 8-9 of 100 simple tool calls that no KL set saw. The Grams hold about 43 tool calls in calib-mixc's 400 chunks and none in calib-gen (`docs/plan-next-cycle.md` 1a). Documents and plain chat improved, and tool use, which was not in the data, got worse.
5. Checked and fine: M's prompts share no prompt and no source dataset with calib-gen (0 identical prompts, disjoint sources; `scripts/m-set.py` also drops 13-gram overlaps). The Q8_0 reference ranks files as the exact reference does (a32: 0.921 against 0.931).

## Set roles from now on

| Role | Sets | Use |
|---|---|---|
| Calibration | calib-mixc, calib-gen, tool traces half A (new) | Grams only; never scored |
| Selection | DV, Mt, M, tool traces half B (new) | picks and guards, reused freely; never quoted on a card |
| Confirmation | A5 (documents), fresh chat set (to build) | scored once per candidate after its hash is frozen; claims rest here |
| Task screen | battery B, BFCL multi-turn | per release, against the unrefined parent and the rivals |

- A pick must not trade one selection set for another: Mt written and M both within 2% of the parent, tool traces too.
- Every release table prints the selection-set ratio beside the confirmation ratio. If the confirmation edge is less than half the selection edge, the card uses the confirmation number and the CHANGELOG flags the gap.
- A confirmation set stays valid for later files as long as nothing was picked on it. When a set is used for a pick, it moves to selection and a new one is built.

## Diversification, each with the decision it changes

- Tool-trace KL set (new, cheap): Q8_0's own tool-call conversations on prompts disjoint from BFCL and battery B, split by conversation into calibration half A and selection half B. Scoring takes minutes per file and resolves differences that 100-item task tests cannot. Decides: whether a candidate passes the tool guard, and it is the tool-call calibration source of plan 1a.
- Fresh chat set (registered 5 Dec, amendment 33). Decides: the card's chat line.
- 16K long-context check, at idle time only. Decides: whether the card's 16K recommendation needs a quality note.
- Not added: broad benchmarks (MMLU-style) at affordable sizes. At 100-1,000 items they cannot resolve the 1-5% differences between these files, so no outcome changes a decision.
