# Amendment 25, third note: UD's gate_up codes on the frozen candidate (diagnostic, never shipped)

Built by `analysis/a25-donor.py`. Base a25-c1; UD gate_up layers: 0|1|2|3|4|5|6|7|9|10|11|13|14|15|16|17|18|19|20|21|22|23. DV, P = 3, chunk-level G with document bootstrap.

| comparison | G | doc-level G |
|---|---|---|
| donor vs a25-c1 | 0.961 [0.944, 0.979] | 0.953 [0.937, 0.970] |
| donor vs UD | 0.974 [0.964, 0.986] | 0.974 [0.963, 0.984] |
| a25-c1 vs UD | 1.014 [0.995, 1.034] | 1.022 [1.002, 1.043] |
| for reference: UD gate_up on v2c-A (e-g-gu) vs v2c-A | 0.955 [0.939, 0.972] | |

Share of the v2c-A donor gain that survives on a25-c1 (log ratio): 0.88.
Reading (registered before data): the donor-vs-UD row is the KL this byte layout would reach if our gate_up encoding matched UD's in the shared-type layers; it is the target for amendments 26 and 27, not a claim about any shipped file.
