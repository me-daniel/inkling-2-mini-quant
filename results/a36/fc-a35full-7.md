# Fresh chat set Fc: the card's chat line (amendment 36)

Built by `analysis/fc.py` from `KLD_TOKEN_DUMP` runs against Q8_0 at P = 3. Statistic and rule: amendment 33 (5 Dec); per-conversation mean KL over scored model-written tokens, equal weight per conversation, paired bootstrap within source strata (90%, 10,000, seed 0). Parts 1-7 only, conversations reweighted to the full set's source mix (10 Dec).

- Conversations: 720 in the set, 523 with scored written tokens; written tokens scored 192,407 of 385,189 (50%).

| file | mean of conversation means | a35-full / file [90% CI] | reading |
|---|---|---|---|
| a35-full | 0.0672 | | |
| UD-IQ2_XXS | 0.0690 | 0.974 [0.963, 0.985] | closer (and level) |
| ora-2.6bpw | 0.0678 | 0.991 [0.974, 1.006] | level |

By conversation kind (point ratios, no CI; diagnostics only):

| kind | conversations | a35-full / UD-IQ2_XXS | a35-full / ora-2.6bpw |
|---|---|---|---|
| single | 451 | 0.980 | 1.008 |
| two | 72 | 0.964 | 0.944 |
