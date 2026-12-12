# Fresh chat set Fc: the card's chat line (amendment 36)

Built by `analysis/fc.py` from `KLD_TOKEN_DUMP` runs against Q8_0 at P = 3. Statistic and rule: amendment 33 (5 Dec); per-conversation mean KL over scored model-written tokens, equal weight per conversation, paired bootstrap within source strata (90%, 10,000, seed 0). Parts 1-7 only, conversations reweighted to the full set's source mix (10 Dec).

- Conversations: 720 in the set, 523 with scored written tokens; written tokens scored 192,407 of 385,189 (50%).

| file | mean of conversation means | c3-dn / file [90% CI] | reading |
|---|---|---|---|
| c3-dn | 0.0592 | | |
| a35-full | 0.0672 | 0.881 [0.872, 0.890] | closer |
| UD-IQ2_XXS | 0.0690 | 0.858 [0.848, 0.868] | closer |
| ora-2.6bpw | 0.0678 | 0.873 [0.858, 0.887] | closer |

By conversation kind (point ratios, no CI; diagnostics only):

| kind | conversations | c3-dn / a35-full | c3-dn / UD-IQ2_XXS | c3-dn / ora-2.6bpw |
|---|---|---|---|---|
| single | 451 | 0.874 | 0.857 | 0.881 |
| two | 72 | 0.905 | 0.872 | 0.854 |
