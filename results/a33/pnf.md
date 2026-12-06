# Amendment 33: arm p-nf, refine log and the p-f rule

Built by `analysis/a33-pnf.py`; refine run 20261203T231959-45286, 52346 s wall.

| layer | type | refined | gain m0rk-A (mean) | gain p-nf (mean) | min change | experts with change < -0.01 |
|---|---|---|---|---|---|---|
| 7 | IQ2_XXS | 128 | 0.9998 | 0.9750 | -0.0330 | 128 |
| 10 | IQ2_XS | 126 | 1.0113 | 0.9867 | -0.0389 | 126 |
| 12 | IQ2_XXS | 127 | 0.9998 | 0.9745 | -0.0356 | 127 |
| 15 | IQ2_XS | 128 | 1.0116 | 0.9867 | -0.0401 | 128 |

p-f rule: 509 experts with a gain fall above 0.01; a layer mean fell: True. Outcome: p-f is run as registered.

Share of each expert's J reduction under H (mean over refined experts; error-feedback start, then sweeps):

| step | start | sweep 1 | sweep 2 | sweep 3 | sweep 4 |
|---|---|---|---|---|---|
| mean share | 0.923 | 0.047 | 0.016 | 0.009 | 0.006 |
| cumulative | 0.923 | 0.970 | 0.986 | 0.994 | 1.000 |

Experts: 509.
