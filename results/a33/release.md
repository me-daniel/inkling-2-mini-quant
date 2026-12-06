# The 8.9G release (c1-F2) against the 9 GB rivals

Built by `analysis/release9.py`. Ratios are c1-F2 / rival, chunk bootstrap 95%; below 1 means closer to Q8_0.

| rival | documents (DV) | chat, model-written tokens (Mt) | model-written text (M) |
|---|---|---|---|
| Ora 2.6bpw | 0.769 [0.753, 0.786] | 0.986 [0.942, 1.034] | 0.857 [0.808, 0.910] |
| ISTA-IQ2_S | 0.686 [0.669, 0.704] | 0.775 [0.732, 0.829] | 0.794 [0.756, 0.836] |
| UD-IQ2_XXS | 0.939 [0.917, 0.961] | 0.982 [0.947, 1.017] | 1.047 [1.002, 1.094] |
| the old 8.9G file | 0.908 [0.888, 0.929] | - | - |

Battery B (items right) and BFCL multi-turn base (100 cases, official parsing):

| task | n | Q8_0 | this file | Ora 2.6bpw | ISTA-IQ2_S | UD-IQ2_XXS | the old 8.9G file |
|---|---|---|---|---|---|---|---|
| math (GSM8K) | 80 | 78 | 78 | 78 | 77 | 77 | 77 |
| tool calls (BFCL live_simple) | 100 | 78 | 70 | 74 | 68 | 75 | 72 |
| code (MBPP+) | 60 | 47 | 47 | 46 | 47 | 47 | 47 |
| JSON schema | 60 | 57 | 55 | 56 | 54 | 57 | 56 |
| BFCL multi-turn base | 100 | - | 60.00% | 54.00% | 63.00% | 54.00% | - |

Paired tool-call tests (items only this file got right / only the rival got right, exact McNemar):

| rival | simple tool calls (100) | BFCL multi-turn base (100) |
|---|---|---|
| Q8_0 | 4 / 12, p = 0.08 | - |
| Ora 2.6bpw | 8 / 12, p = 0.50 | 14 / 8, p = 0.29 |
| ISTA-IQ2_S | 10 / 8, p = 0.81 | 7 / 10, p = 0.63 |
| UD-IQ2_XXS | 6 / 11, p = 0.33 | 14 / 8, p = 0.29 |
