# BFCL multi-turn, inspect_evals port (Ora's harness)

Built by `analysis/bfcl_inspect.py`. Accuracy in points; errors and unscored cases count as wrong.

| file | cases | overall | base | composite | long_context | miss_func | miss_param |
|---|---|---|---|---|---|---|---|
| ora-2.6bpw-mac | 120 | 38.3 | 62.5 (24) | 0.0 (24) | 41.7 (24) | 29.2 (24) | 58.3 (24) |
| a35-full-mac | 120 | 25.8 | 37.5 (24) | 0.0 (24) | 29.2 (24) | 16.7 (24) | 45.8 (24) |

Paired against ora-2.6bpw-mac (cases both ran):

| file | cases | difference, points [95% CI] | only this right / only first right | sign test p |
|---|---|---|---|---|
| a35-full-mac | 120 | -12.5 [-20.0, -5.0] | 4 / 19 | 0.00 |
