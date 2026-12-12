# A5 (document confirmation): c3-dn against the rivals

Built by `analysis/a34.py` from `logs/ppl-a5-*-P3.log`. KL against Q8_0 logits, P = 3, -c 1024, 5 domains x 12 documents x 4 chunks; weights german 1/2. DV is the selection set the pick used; A5 never picked anything in the 9 GB work.

| rival | size difference (c3-dn minus rival) | A5, registered weights | A5, German weight 1 | DV (selection) |
|---|---|---|---|---|
| Ora 2.6bpw | +430 MB | 0.723 [0.705, 0.740] | 0.715 [0.699, 0.731] | 0.719 [0.705, 0.733] |
| UD-IQ2_XXS | +393 MB | 0.900 [0.887, 0.914] | 0.899 [0.887, 0.912] | 0.877 [0.862, 0.893] |
| ISTA-IQ2_S | -97 MB | 0.662 [0.644, 0.680] | 0.655 [0.638, 0.671] | - |
