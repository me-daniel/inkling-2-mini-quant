# Amendment 25: gap split, price list, v3 candidates, per-visit test

Built by `analysis/a25.py`. DV, P = 3; G against v2c-A (chunk level, registered) and document level.

## 1. Where the gap to UD sits (donor tensors, never shipped)

| file | G | doc-level G |
|---|---|---|
| UD attention | 0.975 [0.963, 0.987] | 0.975 [0.963, 0.988] |
| UD gate_up + scales | 0.955 [0.939, 0.972] | 0.952 [0.934, 0.971] |
| UD output, token_embd, downs 20-23 | 0.998 [0.988, 1.008] | 0.998 [0.986, 1.011] |
| UD (all three) | 0.937 [0.921, 0.952] | 0.933 [0.916, 0.949] |

Interaction, log G(UD) minus the sum of the three: +0.0074.

## 2. Price list (own tensors, single edits on v2c-A)

| edit | bytes vs v2c-A | G | doc-level G |
|---|---|---|---|
| U | +169.9 MB | 0.941 [0.928, 0.955] | 0.940 [0.924, 0.956] |
| att-qgo | +123.4 MB | 0.989 [0.977, 1.002] | 0.989 [0.977, 1.002] |
| att-kvr | +32.6 MB | 0.985 [0.976, 0.994] | 0.988 [0.977, 0.998] |
| att-v | +6.9 MB | 0.992 [0.983, 1.002] | 0.995 [0.985, 1.005] |
| out-q6 | +61.5 MB | 0.986 [0.982, 0.989] | 0.986 [0.984, 0.988] |
| out-q4 | -57.9 MB | 1.052 [1.049, 1.055] | 1.052 [1.049, 1.056] |
| emb-q3 | -61.5 MB | 1.049 [1.031, 1.067] | 1.051 [1.032, 1.070] |
| U67 | +84.9 MB | 0.971 [0.960, 0.983] | 0.971 [0.958, 0.983] |
| U812 | +84.9 MB | 0.965 [0.953, 0.976] | 0.966 [0.951, 0.980] |

## Predicted combinations at UD's limit (sum of single log G; top 8)

| edits | bytes | bytes left | predicted G vs v2c-A | predicted G vs UD |
|---|---|---|---|---|
| U812 att-v | 11,658,506,368 | 4,804,416 | 0.957 | 1.022 |
| U67 att-v | 11,658,506,368 | 4,804,416 | 0.964 | 1.029 |
| U812 | 11,651,649,664 | 11,661,120 | 0.965 | 1.030 |
| out-q6 att-kvr | 11,660,797,696 | 2,513,088 | 0.971 | 1.037 |
| U67 | 11,651,649,664 | 11,661,120 | 0.971 | 1.037 |
| out-q6 att-v | 11,635,085,056 | 28,225,728 | 0.978 | 1.044 |
| att-kvr | 11,599,284,352 | 64,026,432 | 0.985 | 1.052 |
| out-q6 | 11,628,228,352 | 35,082,432 | 0.986 | 1.052 |

Selected by rule: U812 att-v / U67 att-v.
