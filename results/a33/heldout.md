# Amendment 33 G3: held-out Gram check for p-mix

Built by `analysis/a33-heldout.py`. Relative error J / tr(W H W^T), H = G + 0.1 diag G, mean over the experts listed; ratio = mean of per-expert ratios.

## Layer 7 (IQ2_XXS), experts [0, 16, 32, 48, 64, 80, 96, 112]

| Gram | m0rk-A | UD | A (mixc) | B (mixc + gen-A) | B / A |
|---|---|---|---|---|---|
| gen-B (held out) | 0.06736 | 0.05149 | 0.04681 | 0.04211 | 0.8988 |
| mixc | 0.06783 | 0.05407 | 0.03891 | 0.03997 | 1.0270 |

## Layer 10 (IQ2_XS), experts [0, 16, 32, 48, 64, 80, 96, 112]

| Gram | m0rk-A | UD | A (mixc) | B (mixc + gen-A) | B / A |
|---|---|---|---|---|---|
| gen-B (held out) | 0.05510 | 0.04503 | 0.04507 | 0.03954 | 0.8765 |
| mixc | 0.05581 | 0.04791 | 0.03443 | 0.03593 | 1.0429 |

All experts: B / A on gen-B 0.8877, on mixc 1.0350. Rule: gen-B at or below 0.95 and mixc at or below 1.02. Outcome: fail, p-mix does not run.
