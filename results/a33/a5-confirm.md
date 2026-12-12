# Amendment 34: the 8.9G file on A5 (confirmation of the card's document line)

Built by `analysis/a34.py` from `logs/ppl-a5-*-P3.log`. KL against Q8_0 logits, P = 3, -c 1024, 5 domains x 12 documents x 4 chunks; weights german 1/2. DV is the selection set the pick used; A5 never picked anything in the 9 GB work.

| rival | size difference (c1-F2 minus rival) | A5, registered weights | A5, German weight 1 | DV (selection) |
|---|---|---|---|---|
| Ora 2.6bpw | +430 MB | 0.778 [0.756, 0.800] | 0.771 [0.751, 0.791] | 0.769 [0.753, 0.786] |
| UD-IQ2_XXS | +393 MB | 0.969 [0.949, 0.990] | 0.969 [0.950, 0.988] | 0.939 [0.917, 0.961] |
| ISTA-IQ2_S | -97 MB | 0.713 [0.692, 0.736] | 0.705 [0.687, 0.726] | 0.686 [0.669, 0.704] |
