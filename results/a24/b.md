# Amendment 24 (B): loop-aware gate_up exchange on v2c-A

Built by `analysis/a24.py`. DV, P = 3.

| file | change | G vs v2c-A [95% CI] |
|---|---|---|
| b-U | gate_up 6, 7, 8, 12 IQ2_S → IQ3_XXS, +169.9 MB | 0.941 [0.928, 0.955] |
| b-Uc | gate_up 1, 2, 3, 5 IQ2_S → IQ3_XXS, +169.9 MB | 0.973 [0.958, 0.988] |
| b-d19 | gate_up 19 IQ3_XXS → IQ2_S, −42.5 MB | 1.037 [1.031, 1.043] |
| b-d20 | gate_up 20 IQ3_XXS → IQ2_S, −42.5 MB | 1.041 [1.036, 1.047] |
| b-d21 | gate_up 21 IQ3_XXS → IQ2_S, −42.5 MB | 1.040 [1.034, 1.045] |
| b-d22 | gate_up 22 IQ3_XXS → IQ2_S, −42.5 MB | 1.038 [1.032, 1.043] |
| b-d23 | gate_up 23 IQ3_XXS → IQ2_S, −42.5 MB | 1.046 [1.041, 1.051] |
| b-X | U + demotions 19, 20, 21, 22, ±0 bytes | 1.089 [1.067, 1.111] |

D4 by rule (lowest G of the five demotions): 19, 20, 21, 22.

Primary: G(X / v2c-A) = 1.089 [1.067, 1.111]. Upper bound not below 1: v2c-A stays the base.
Release margin (amendment 18's rule, G ≤ 0.97 and upper bound below 1): v2c-A closer.

Descriptive:

- Thesis contrast G(U / Uc), paired: 0.968 [0.949, 0.986] (below 1: the loop promotion bought more).
- Additivity: predicted G(X) from the singles 1.096, measured 1.089.

| set | b-X | v2c-A | b-X − v2c-A |
|---|---|---|---|
| S | 0.02195 | 0.01990 | +0.00205 [+0.00153, +0.00263] (+10.3%) |
| T1 | 0.02108 | 0.01891 | +0.00217 [+0.00137, +0.00310] (+11.5%) |
| T2 | 0.01365 | 0.01380 | -0.00015 [-0.00110, +0.00072] (-1.1%) |
