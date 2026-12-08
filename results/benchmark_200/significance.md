# Paired comparison: Learned (MPC imitation)

200 test scenarios, same scenarios for every policy.

| Policy | Weighted AoI | Gap to optimum | Between-model std | Violations / episode |
| --- | --- | --- | --- | --- |
| MPC | 3.509 | — | — | 4.37 |
| Learned (MPC imitation) | 3.526 | — | 0.001 | 4.97 |
| Whittle Index | 3.554 | — | — | 8.26 |
| CPU-aware Greedy | 3.634 | — | — | 19.34 |
| Max-AoI Greedy | 3.683 | — | — | 6.87 |
| Proximity Greedy | 9.461 | — | — | 107.83 |

Differences are (other − Learned (MPC imitation)); positive means Learned (MPC imitation) is better.

| Metric | Versus | Mean difference | 95% CI | t-test p | Wilcoxon p | Reference wins |
| --- | --- | --- | --- | --- | --- | --- |
| Weighted AoI | CPU-aware Greedy | +0.1076 | [+0.0958, +0.1199] | 3.9e-42 | 1.9e-34 | 196/200 (ties 0) |
| Weighted AoI | Proximity Greedy | +5.9344 | [+5.6795, +6.1944] | 6.4e-105 | 1.4e-34 | 200/200 (ties 0) |
| Weighted AoI | Max-AoI Greedy | +0.1563 | [+0.1429, +0.1704] | 9.2e-56 | 1.4e-34 | 200/200 (ties 0) |
| Weighted AoI | Whittle Index | +0.0281 | [+0.0158, +0.0416] | 4.3e-05 | 0.0076 | 97/200 (ties 0) |
| Weighted AoI | MPC | -0.0171 | [-0.0214, -0.0131] | 5.6e-14 | 2.5e-18 | 34/200 (ties 0) |
| Violations / episode | CPU-aware Greedy | +14.3763 | [+13.9887, +14.7600] | 1.7e-145 | 1.3e-34 | 200/200 (ties 0) |
| Violations / episode | Proximity Greedy | +102.8563 | [+101.0575, +104.5838] | 2e-183 | 1.4e-34 | 200/200 (ties 0) |
| Violations / episode | Max-AoI Greedy | +1.9013 | [+1.5137, +2.2988] | 1.2e-17 | 7.6e-17 | 119/200 (ties 34) |
| Violations / episode | Whittle Index | +3.2862 | [+2.9175, +3.6600] | 1.4e-41 | 3.9e-32 | 189/200 (ties 0) |
| Violations / episode | MPC | -0.5988 | [-0.7762, -0.4275] | 1.4e-10 | 1.2e-11 | 31/200 (ties 44) |
