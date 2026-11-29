# Side checks (descriptive)

Built by `analysis/side_checks.py` from DV logs, P = 3.

## 1. Per-visit contrasts (layer 6, paired document bootstrap)

| contrast | log G | 95% CI | G |
|---|---|---|---|
| s-v1 against s-v2 | -0.0037 | [-0.0143, +0.0073] | 0.996 |
| s-v2 against s-v3 | -0.0017 | [-0.0068, +0.0033] | 0.998 |
| s-v1 against s-v3 | -0.0054 | [-0.0154, +0.0046] | 0.995 |
| all minus the sum of single visits | -0.0011 | [-0.0144, +0.0091] | |

Single-visit log G against v2c-A: s-v1 -0.0078, s-v2 -0.0041, s-v3 -0.0024, s-all -0.0155.

## 2. Screening backtest (a quarter of DV against full DV, G against v2c-A)

Files: 31. Spearman rank correlation 0.961. Quarter minus full log G: median abs 0.0061, max abs 0.0187.

| k | full-DV top k kept in the screen's top k + 2 |
|---|---|
| 1 | yes |
| 2 | yes |
| 3 | yes |
| 5 | yes |

| file | full G | quarter G | rank full | rank quarter |
|---|---|---|---|---|
| UD-IQ3_XXS | 0.937 | 0.930 | 1 | 1 |
| b-U | 0.941 | 0.941 | 2 | 2 |
| a25-c1 | 0.950 | 0.955 | 3 | 3 |
| e-g-gu | 0.955 | 0.963 | 4 | 4 |
| e-U812 | 0.965 | 0.965 | 5 | 5 |
| e-U67 | 0.971 | 0.979 | 6 | 8 |
| a25-c2 | 0.972 | 0.991 | 7 | 14 |
| b-Uc | 0.973 | 0.972 | 8 | 7 |
| e-g-att | 0.975 | 0.969 | 9 | 6 |
| s-all | 0.985 | 0.995 | 10 | 17 |
| e-att-kvr | 0.985 | 0.982 | 11 | 9 |
| e-out-q6 | 0.986 | 0.985 | 12 | 10 |
| e-att-qgo | 0.989 | 0.994 | 13 | 16 |
| e-att-v | 0.992 | 0.992 | 14 | 15 |
| s-v1 | 0.992 | 0.988 | 15 | 12 |
| s-v2 | 0.996 | 0.986 | 16 | 11 |
| s-v3 | 0.998 | 0.988 | 17 | 13 |
| e-g-rest | 0.998 | 1.005 | 18 | 19 |
| s-noop | 1.000 | 1.000 | 19 | 18 |
| b-d19 | 1.037 | 1.028 | 20 | 21 |
| b-d22 | 1.038 | 1.025 | 21 | 20 |
| b-d21 | 1.040 | 1.037 | 22 | 23 |
| b-d20 | 1.041 | 1.035 | 23 | 22 |
| b-d23 | 1.046 | 1.045 | 24 | 24 |
| e-emb-q3 | 1.049 | 1.066 | 25 | 27 |
| v2c | 1.051 | 1.056 | 26 | 26 |
| e-out-q4 | 1.052 | 1.056 | 27 | 25 |
| b-X | 1.089 | 1.082 | 28 | 28 |
| UD-IQ2_XXS | 3.080 | 3.078 | 29 | 29 |
| c1-A | 3.151 | 3.193 | 30 | 30 |
| c1 | 3.186 | 3.236 | 31 | 31 |
