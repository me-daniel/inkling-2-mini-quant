# Release path review (Astra)

- Date: 2026-12-01
- Checkpoint: plan (fast release, simplified A5)
- Model: gpt-6.2-astra, effort high (Codex CLI, isolated, no web)
- Input: `reviews/2026-12-01-release-path-prompt.md`; HEAD 2b3d51b, tree dirty (builder edits)

## Reply (verbatim)

1. **inference** — **Wait the four hours and release once.** The simplified A5 is sound enough for the claim “closer to the Q8_0 reference than UD on the registered A5 mix at P = 3.” Check the exact byte counts of both release files first. Claim a win only if the candidate is at or below UD’s size, A5 gives \(G \le 0.97\), and the upper 95% bound is strictly below 1. If the test misses, say so as plainly as on the previous card.

2. **inference** — **Keep Q8_0 for that claim.** No percentage of candidate KL gives a defensible cutoff for switching to BF16. The Q8_0–BF16 KL alone cannot tell you how changing reference moves the *candidate versus UD* comparison. Use the eight DV chunks already in flight to score both files against both references on identical tokens. Report how much their ratio moves and whether the ranking reverses. A reversal matters even if the reference KL looks small. A claim about BF16 fidelity warrants a registered BF16 comparison regardless of the pilot result.

3. **measured** — Halving German’s weight moved DV \(G\) from 0.9368 to 0.9317 in your favour. **The most embarrassing outcome would be a headline win that depends on this choice, with readers left to discover that themselves.** Keep the registered half-weight primary. Report A5 \(G\) and its interval at both weights, disclose the DV shift and the switch to established articles, and say explicitly if only the half-weight result clears the rule.

4. **inference** — **Keep star order and fix reuse by repository ID.** Resolve earlier repos to IDs before selection so `react/react` is excluded. Keep tutorials and agent projects when their files meet the registered language, licence, date and 4,096-token rules. A “mostly docs or generated” veto adds discretion after you have seen the names. Freeze the ranked list and publish the IDs, commit hashes, selected paths and skip reasons so readers can reproduce the sample. [GitHub repository API](https://docs.github.com/en/rest/repos/repos)

5. **inference** — Scoring only the candidate and UD is fine. Leave the previous candidate, Rust, C++ and Chinese out. Keep all 60 A5 documents, identical token chunks and the same three passes through layers 6–17 for both files and the reference. Preserve the registered aggregation and paired **document** bootstrap within domains. Publish per-domain results alongside the aggregate.

6. **measured** — DV gave \(G=0.937\) after repeated use for selection. A4 gave \(G=0.939\) on held-out documents, with German absent and math at 1.011. Both support spending four hours on A5. On the card, label DV as selection evidence and A4 as supporting evidence, disclose the candidate’s WikiText-2/Python/Rust calibration and UD’s unknown calibration, and limit the headline to the tested mix.
