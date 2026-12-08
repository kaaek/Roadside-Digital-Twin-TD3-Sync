# Paired comparison: Learned (MPC imitation)

30 test scenarios, same scenarios for every policy.

| Policy | Weighted AoI | Gap to optimum | Between-model std | Violations / episode |
| --- | --- | --- | --- | --- |
| MILP Optimum | 3.429 | +0.0% | — | 3.50 |
| MPC | 3.470 | +1.2% | — | 3.57 |
| Learned (MPC imitation) | 3.481 | +1.5% | 0.002 | 4.06 |
| Whittle Index | 3.513 | +2.5% | — | 7.50 |
| CPU-aware Greedy | 3.600 | +5.0% | — | 18.47 |
| Max-AoI Greedy | 3.655 | +6.6% | — | 6.43 |
| Proximity Greedy | 9.905 | +188.8% | — | 110.13 |

Differences are (other − Learned (MPC imitation)); positive means Learned (MPC imitation) is better.

| Metric | Versus | Mean difference | 95% CI | t-test p | Wilcoxon p | Reference wins |
| --- | --- | --- | --- | --- | --- | --- |
| Weighted AoI | CPU-aware Greedy | +0.1190 | [+0.0935, +0.1466] | 2.2e-09 | 1.9e-09 | 30/30 (ties 0) |
| Weighted AoI | Proximity Greedy | +6.4236 | [+5.8551, +6.9951] | 1.8e-19 | 1.9e-09 | 30/30 (ties 0) |
| Weighted AoI | Max-AoI Greedy | +0.1736 | [+0.1367, +0.2143] | 1.5e-09 | 1.9e-09 | 30/30 (ties 0) |
| Weighted AoI | Whittle Index | +0.0321 | [+0.0105, +0.0563] | 0.012 | 0.029 | 17/30 (ties 0) |
| Weighted AoI | MPC | -0.0114 | [-0.0211, -0.0014] | 0.032 | 0.014 | 8/30 (ties 0) |
| Weighted AoI | MILP Optimum | -0.0521 | [-0.0614, -0.0438] | 2.8e-12 | 1.9e-09 | 0/30 (ties 0) |
| Violations / episode | CPU-aware Greedy | +14.4083 | [+13.7083, +15.0833] | 6e-27 | 1.7e-06 | 30/30 (ties 0) |
| Violations / episode | Proximity Greedy | +106.0750 | [+102.4917, +109.5252] | 1.2e-31 | 1.7e-06 | 30/30 (ties 0) |
| Violations / episode | Max-AoI Greedy | +2.3750 | [+1.2000, +3.6167] | 0.0007 | 0.0017 | 18/30 (ties 3) |
| Violations / episode | Whittle Index | +3.4417 | [+2.3500, +4.5917] | 2e-06 | 7.6e-06 | 27/30 (ties 0) |
| Violations / episode | MPC | -0.4917 | [-0.9417, +0.0000] | 0.052 | 0.0049 | 4/30 (ties 4) |
| Violations / episode | MILP Optimum | -0.5583 | [-1.1833, +0.0333] | 0.087 | 0.2 | 13/30 (ties 0) |
