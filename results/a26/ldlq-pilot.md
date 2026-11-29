# Error-feedback start, offline check

Built by `analysis/ldlq_pilot.py`.

| layer | expert | tokens | today: start, refined | feedback, no floor: start, refined (gain) | feedback, floor: start, refined (rows kept of 2304) | refined, floor / today |
|---|---|---|---|---|---|---|
| 6 | 23 | 225,267 | 0.0404, 0.0251 (gain 1.014) | 0.0209, 0.0199 (gain 0.996) | 0.0316, 0.0241 (1024) | 0.962 |
| 6 | 47 | 174,796 | 0.0409, 0.0249 (gain 1.008) | 0.0216, 0.0206 (gain 0.995) | 0.0322, 0.0239 (1020) | 0.961 |
| 12 | 19 | 128,652 | 0.0415, 0.0235 (gain 1.011) | n/a | 0.0311, 0.0221 (1040) | 0.942 |
| 12 | 54 | 118,947 | 0.0428, 0.0244 (gain 1.007) | n/a | 0.0332, 0.0231 (976) | 0.949 |
