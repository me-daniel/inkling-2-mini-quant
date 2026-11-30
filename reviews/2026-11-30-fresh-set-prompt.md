ROLE: you review the DESIGN of a final held-out test for a quantization claim, before any of its data exists. Reply in at most 8 numbered points, each labelled measured, inference or guess, most decision-relevant first. Say plainly what to change; "the design is fine" is an acceptable answer for a point.

## Claim and rule (registered)
A GGUF of a looped MoE model, at or below the byte size of a competitor file (called UD), is closer to the BF16 model than UD. Metric: G = exp(weighted mean over domains of the mean log ratio of per-chunk KL to the reference, candidate over UD). Paired bootstrap resampling documents within domains, 95% interval. Win rule: G <= 0.97 and upper bound < 1. Exactly one candidate file (a30-r) is tested; it was built by a method fixed before this set exists and selected on a development set DV (5 domains x 12 documents x 4 chunks), which has been used for selection dozens of times.

## Earlier sets
- A3 and DV: python, javascript (files from open-source repositories, half at a commit before 2023, half from files added since 2025), german and english (new Wikipedia articles from a cached recent-changes list, frozen 27 Nov, page-id order, at least 25,000 bytes at creation and 4,096 tokens of plain-text extract), math (arXiv papers from a cached OAI record set, id order). 12 documents per domain, 4,096 tokens each.
- A4: same rules, the documents after DV's, scored once (python, javascript, english, math) for the previous candidate. German was deferred: only 1 qualifying article remained after DV's; the plan was to extend the recent-changes list once around 4 Dec and take 4 to 12, at weight n/12. Previous candidate vs UD on A4 (4 domains): 1.022 [0.998, 1.047]; on DV 1.014 [0.995, 1.034]. DV per domain for that candidate: german 1.059 (where it trails UD most), math 1.077 on A4.
- Scoring: llama-perplexity, context 1024, second half of each chunk scored, 4 chunks per document, loop count 3, Q8_0 logits as reference (the BF16 file is 52 GB and the machine has 48 GB of unified memory; the KL of Q8_0 itself against BF16 has not been measured on these sets).

## Proposed A5 (the final test)
1. Five domains, 12 documents each, 4,096 tokens, scoring exactly as above; once each for a30-r, UD and the previous candidate (descriptive). Hashes and the manifest are written before any file is scored. Equal domain weights.
2. python, javascript: 12 + 12 repositories used in no earlier set or calibration text, chosen by a fixed rule instead of by hand: GitHub's most-starred repositories of that language with an OSI licence, in star order, skipping used ones; first six at their last commit before 2023, last six from files added since 2025; a repository that fails gives way to the next in order.
3. english: the next 12 qualifying articles after A4's, extending the recent-changes list once at build time (pages newer than any known one).
4. german: the bottleneck. Only about 6 new qualifying articles are expected by 4 Dec, and A4's pending German would take them. Options: (a) same rule, wait until 12 exist (about 10 days), A4's German dropped; (b) same rule, take what exists (4 to 12) at weight n/12, as A4 planned; (c) a different German source with enough supply now: long existing German Wikipedia articles (current revision >= 4,096 tokens) drawn by a seeded random page-id rule, excluding any page in calibration text or earlier sets. Contamination with pretraining text is likely for (c), but the metric is a ratio between two quantizations of the same model on the same text.
5. math: the next 12 qualifying arXiv papers after A4's in the cached OAI set, or a fresh OAI pull if fewer than 12 remain.
6. Overlap check: the share of each domain's 13-token windows also present in the calibration texts, A3, DV and A4, reported per domain; a domain above 1% is rebuilt from the next documents.
7. A4 is also completed (its German) and scored for a30-r as a secondary, descriptive check; the claim rests on A5 alone.

## Questions
A. Is A5 alone, at 60 documents, enough power for the rule if the true G is about 0.95 (DV intervals have been about +/- 0.02 around the point estimate)? Should A4 and A5 be pooled instead, registered now?
B. German: which option, and is a source change (c) a problem for the claim's meaning given DV's german is recent articles?
C. Anything in the rule-based repository pick, the overlap rule or the scoring protocol that could bias the result toward the candidate or toward UD?
D. Is the Q8_0 reference acceptable for the final claim, or should the final scoring use the BF16 model on CPU or split (how many hours, roughly, is that worth)?
