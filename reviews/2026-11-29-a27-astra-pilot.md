# Amendment 27 pilot code: astra review, 29 Nov 2026

Model: gpt-6.2-astra via codex-ask.sh, effort high. Inputs at 635dc0a. Prompt: `reviews/2026-11-29-a27-astra-pilot-prompt.md`.

## Reply (verbatim)

1. [measured] `analysis/a27_combine.py:54,78` — Both arms get pooled visit counts. If 1,000 tokens reach an expert on all three visits, A′ has 3,000 rows, but C has only 1,000 summed-token rows. C passes the 2,304-row gate incorrectly. Capture per-expert distinct-token counts for C, retain visit counts for A′, and test this overlap case. The CLI test currently requires pooled counts for both arms.

2. [inference] `scripts/a27-pilot.sh:47,61` — The script deletes BF16 and starting codes before splicing, scoring, and reporting. If any later step fails, restarting stops at line 47 even when both refinements finished. Check for inputs only when refinement needs them, and defer cleanup until the report succeeds.

3. [inference] `scripts/a27-pilot.sh:50,58` — If `v2r-check.py` rejects an arm after the refiner writes its JSON, the next invocation skips the check, can delete the inputs, and proceeds with the rejected arm. Require the GGUF and JSON, and mark an arm complete only after its check passes.

4. [inference] `scripts/a27-pilot.sh:16–18,78–87` — Five logs containing `Mean KLD` skip even the model checks. After an arm is rebuilt under the same name, old scores can decide the registered rebuild. Bind each completed score to the scored model hash, DV inputs, and settings, and verify all expected chunk results before reuse.

5. [inference] `analysis/a27_combine.py:77–84`, `scripts/a27-pilot.sh:27` — Both Grams are published before pair counts are read and diagnostics are written. A missing pair-count file can fail the combine, yet restart skips it because both `.f32` files exist. Validate inputs first and write a per-layer completion marker only after both arms, counts, and diagnostics are complete.

6. [inference] `scripts/a27-pilot.sh:27–42` — Two pilot invocations can both pass the layer check. The second can capture into the same directory while the first combines it, then the first can delete the second’s active files. Acquire a pilot-wide lock before checking checkpoints and hold it through cleanup.

7. [inference] `analysis/a27_combine.py:48–54` — A visit-count file truncated to one integer broadcasts that expert’s count across all 128 experts during summation, silently changing eligibility. Rounded width inference and fixed-shape mappings can also ignore trailing data. Validate exact matrix and count file sizes against the capture dimensions before combining. Add a truncated-count regression test.

8. [measured] `analysis/a27_combine.py:70–74` — The stop predicate accepts eigenvalues `(-2, -1)` and records a relative minimum of zero because the largest eigenvalue is negative. Reject a negative maximum outright and apply the minimum-eigenvalue check when the maximum is zero. Test negative-definite and all-zero matrices separately.

9. [measured] `analysis/a27.py:41–47` — NaN bounds fall through to “interval touches 1.” An invalid interval therefore produces a registered outcome. Require a finite estimate and finite, ordered bounds before deciding. Pass the release identifier explicitly to `g` so the primary denominator matches the report label independently of the helper default.

10. [measured] `analysis/a27.py:32–35,68`, `scripts/a27-pilot.sh:89` — An arm with no recorded sweeps returns zero energies. Formatting its percentage change raises `ZeroDivisionError` after scoring, and shell redirection has already truncated the report. Report the sweep count and render zero-denominator percentages as `N/A`. Publish the report by rename after successful generation.

## Answers

1. Not adopted as proposed, recorded instead. Both arms keep the pooled counts so the refiner's 2304-row gate refines the same experts in C and A′ (and as in v2c); different gates would confound the arm comparison. The diag reports, per layer, how many gated-in experts have an inclusion-exclusion lower bound on distinct tokens under the width (M_C's rank can be below 2304 there; the 0.1 diagonal damping keeps the problem well posed).
2. Fixed. BF16 and starting codes are checked only when an arm still needs refining and deleted after the report.
3. Fixed. An arm is complete only with `<out>.ok`, written after v2r-check passed; a failed check stops the script and a rerun refines again.
4. Fixed for the realistic case. A new splice of a name deletes that name's DV logs first, so scores of an earlier build never count; dv-score.sh's own completeness rule (48 chunks per domain in the analysis) stays.
5. Fixed. The combiner validates every input file first and writes `blk.L.done` last; the pilot skips a layer only on that marker.
6. Fixed. A pilot-wide lock directory, removed on exit.
7. Fixed. Exact sizes of all twelve input files against 128 × 2304; truncated-count regression test.
8. Fixed. An expert with rows needs a positive largest eigenvalue; an expert without rows needs an all-zero Gram; tests for -I and all-zero blocks.
9. Fixed. The primary interval must be finite and ordered; the base is passed explicitly.
10. Fixed. Sweep counts reported, N/A for a zero denominator, the report written to a .part file and renamed.
