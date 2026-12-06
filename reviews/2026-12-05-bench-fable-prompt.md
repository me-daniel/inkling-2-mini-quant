ROLE: direction reviewer ("Fable"), effort high. Question: could any of our benchmark results be gamed, leaky, mis-measured or simply not enough to support the decisions and the release claim, and is there a route we can improve easily and fast?

Read first: ~/GitHub/inkling-2-mini-quant/reviews/2026-12-05-context.md (rules there apply: no private/, no .env, read-only). Then whatever you need from CHANGELOG.md (amendment 33, line ~1259 on), results/a33/, analysis/, data/ (sizes, overlap; you may grep or hash-compare text files), scripts/gpuq.sh.

Check concretely, and mark each point measured (file:line or a command you ran), inference or guess:
1. Leakage or overlap: calibration texts (calib-mixc, calib-gen-*, imatrix inputs) vs DV, M and Mt; prompts shared between calib-gen and M; anything that favours our files or the rivals' (UD and Ora presumably calibrate on chat).
2. Selection overfitting: DV used for dozens of selections. How much of "1.19 of UD on DV" or the pilot's 0.961 could be selection bias, and what fresh check would size it?
3. Reference and metric: KL against our own Q8_0 at P = 3 (Q8_0 vs Unsloth's upcast reference, P choice, --parse-special for Mt, 84 conversations, chunk bootstrap on one token stream). Could the chat gap be partly an artefact (e.g. template tokens, chunk boundaries, the second half of each chunk only)?
4. Not enough: what the current sets cannot show that the release claim needs.
5. The fast route: given that UD's gate_up everywhere still leaves 1.15 of UD on written tokens, is there a cheap measurement or fix (hours, not days) that could move the decision? Rank by expected value per hour.

Reply in at most 10 numbered points, most decision-relevant first, under 900 words, plain English, no flattery. End with at most 3 owner questions, only if a decision needs them.
