# Rebuild pipeline review, 30 Nov 2026 (~16:00)

Checkpoint: build. Model: gpt-6.2-sol via codex-ask-search.sh, effort high. Input: `reviews/2026-11-30-rebuild-prompt.md` (scripts/a30.sh plus the measured structural checks; HEAD c4315ed).

## Reply

1. **Inference — Stale KL scores can pass as a completed run.** `dv_done` accepts five logs containing `Mean *KLD` and then skips the model existence, size, and hash checks. Completion should require all five scores to parse as finite values and tie the logs to the exact GGUF, reference, and development inputs.

2. **Inference — Resume can silently mix artifacts from different runs.** The starting GGUF, Gram directories, refined outputs, and final GGUF are reused by pathname or marker. If an input or setting changes between attempts, the build can combine groups produced with different starting codes, calibration Grams, or refinement settings. The reported structural checks can still pass.

3. **Inference — Layers 6 and 7 have a separate provenance gap.** The script trusts the earlier run’s `.ok` marker and does not run the current group check on those layers. Confirm the earlier run used the same starting tensor bytes, Grams, and refinement settings. The measured differences from B establish that the imported payloads differ from B’s current payloads. They say nothing about the earlier run’s starting codes.

4. **Measured — The tensor-level result matches the description.** Exactly the expected 22 tensor payloads changed, and types, shapes, scale bits, and file size match B. The exact-byte requirement also covers GGUF metadata, offsets, and padding. That part remains unverified unless `splice.py --verify` compares every byte outside the 22 replacement spans.

5. **Inference — Report generation can fail while the script reports success.** If `analysis/a30.py` fails, its position on the left of `&&` exempts the failure from `set -e`. If `a30.md` already exists, the script can print that stale report and say `a30 done`.

6. **Guess — Calibration overlap could make development KL optimistic.** The corpus descriptions leave room for shared or near-duplicate content, especially older code carried into 2025+ files. The dates alone cannot resolve this. Check the actual 400 calibration chunks against each development subset before attributing any score advantage to overlap.

7. **Inference — No capture ordering bug found within a single invocation.** The next capture uses a different Gram directory, and `wait` checks its exit before that group is refined. Deleting Grams after creating `.ok` is consistent with resuming from an intact checked output. If the first group’s output needs rebuilding after its Grams are deleted, the script has no path to recapture them.

8. **Inference — No regex or loop `set -e` bug found.** With the shown paths and normal shell field splitting, `$T` supplies separate `--take` arguments and `set -f` prevents glob expansion. False optional tests on the left of `&&` can fall through, while the capture and refinement failure paths explicitly exit.

## Answers (measured unless labelled)

1, 2, 5. This file came from one uninterrupted invocation (`logs/a30.out`, start 08:17, nothing resumed): the splice wrote `models/a30-r.gguf` at 14:35:54, all five DV logs are later (14:47 to 15:30), and `results/a30/a30.md` was written at 15:30:02, after the last log. The stale-log and stale-report paths did not occur. Hardening the script (finite-value parse, input fingerprints, analysis failure exits) is left for the next pipeline (inference: no effect on this file).
3. Layers 6 and 7: arm Lm's start file and a30's start file come from llama-quantize with the same imatrix dataset line, the same override (q6_K -> iq2_s) and the same BF16 tensors; same Grams directory (gu-6-7-8-12-mixc), same refiner flags (scripts/a28m.sh vs scripts/a30.sh). Lm's own group check passed (`logs/a28-check-Lm.txt`). a30's start file was deleted after use, so the start bytes of 6 and 7 cannot be compared directly; the fp16 block scales of 6 and 7 in a30-r equal a25-c1's.
4. Every byte outside the 22 replaced tensor spans is identical to a25-c1 (0 of 6,233,305,216 differ; offsets of the 22 spans equal), so metadata, offsets and padding match.
6. DV's build checked 13-token overlap with calib-mix, calib-mixc and calib-code: at most 0.069% (python), 0.000% for german and english (`results/a23/data.md`).
7, 8. Agreed.
