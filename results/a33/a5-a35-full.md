# A5 (document confirmation): a35-full against the rivals

Built by `analysis/a34.py` from `logs/ppl-a5-*-P3.log`. KL against Q8_0 logits, P = 3, -c 1024, 5 domains x 12 documents x 4 chunks; weights german 1/2. DV is the selection set the pick used; A5 never picked anything in the 9 GB work.

| rival | size difference (a35-full minus rival) | A5, registered weights | A5, German weight 1 | DV (selection) |
|---|---|---|---|---|
| Ora 2.6bpw | -19 MB | 0.802 [0.784, 0.820] | 0.793 [0.776, 0.809] | 0.805 [0.790, 0.821] |
| UD-IQ2_XXS | -57 MB | 0.999 [0.984, 1.013] | 0.997 [0.984, 1.010] | - |
| ISTA-IQ2_S | -546 MB | 0.735 [0.716, 0.753] | 0.726 [0.709, 0.743] | - |
