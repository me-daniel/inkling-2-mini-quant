ROLE: technical reviewer ("Sol"), effort medium. Read ~/GitHub/inkling-2-mini-quant/reviews/2026-12-05-context.md first (no private/, no .env, read-only), then ~/GitHub/inkling-2-mini-quant/reviews/2026-12-05-reviews-response.md ("Accepted as open"), ~/GitHub/inkling-2-mini-quant/analysis/mt-tokens.py, ~/GitHub/inkling-2-mini-quant/scripts/m-set.py and ~/GitHub/inkling-2-mini-quant/scripts/gpuq.sh.

Decision to make fast: how "level on chat" is measured for the release claim of the ~8.7 GB file, fixed before a fresh chat set is opened. Today's measurements disagree by averaging: udgu / UD on written tokens 1.149 (ratio of token sums), 1.138 (geometric mean of chunk ratios, the statistic DV and M use), 1.125 (equal conversation weight); Ora / UD 0.996 or 0.948. Mt packs conversations into 1,024-token contexts scored on their second half only: 51/53 contexts cross conversation boundaries and 14/84 conversations contribute no scored tokens. Owner's claim shape: closer than UD and Ora on documents, level on chat.

Give the most efficient route, concretely:
1. The statistic (unit, weighting, ratio form, CI method) and the equivalence margin for "level", against UD and Ora, with a one-line reason.
2. The cheapest fresh-set construction that scores every conversation (e.g. one conversation per context with padding or n_ctx per conversation, or `--kl-divergence` per file), using the existing llama-perplexity path and scripts; what to change in m-set.py / gpuq.sh / mt-tokens.py, with file:line.
3. Size (number of conversations, multi-turn share, long prompts) that gives a CI half-width around 3% at our per-conversation spread, and the GPU minutes per file it costs (about 12 min per file for today's 84-conversation Mt at -c 1024).
4. Anything that must be frozen in writing before the set is opened.

At most 8 numbered points, under 600 words, mark measured (file:line) / inference / guess.
