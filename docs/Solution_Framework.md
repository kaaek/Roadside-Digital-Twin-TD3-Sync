# Solution framework: benchmark, baselines and learned scheduler

## What is new

| Piece | File | Role |
| --- | --- | --- |
| Exact MILP of Problem (4) | `leader_dt/optimization/milp_solver.py` | Offline optimum with full knowledge (the benchmark) and the engine of MPC. Solved with HiGHS through SciPy. |
| MILP policies | `leader_dt/optimization/milp_policies.py` | `MilpOraclePolicy` (benchmark, not deployable) and `MpcPolicy` (rolling horizon, expected future data, deployable). |
| Provider rule | `leader_dt/simulator/provider_rule.py` | Results 1–2: upload exactly η of the data; for a chosen type, use the CPU-safe vehicle with the smallest reset AoI. |
| Whittle-type index | `leader_dt/baselines/index_policy.py` | Strongest rule-based baseline. |
| Sensor-type environment | `leader_dt/simulator/type_environment.py` | Discrete action: which sensor type to refresh, or idle; invalid types masked. Same dynamics and metrics as before, and it accepts every older action, so all policies are evaluated in it. |
| Imitation dataset | `scripts/build_imitation_dataset.py` | Labels states with a teacher (MPC recommended); DAgger rounds with `--learner-model`. |
| Imitation pre-training | `scripts/pretrain_imitation.py` | Behaviour cloning of the policy plus value pre-training. |
| MaskablePPO training | `scripts/train_maskable_ppo.py` | PPO fine-tuning (or from scratch) with held-out evaluation and best-model selection. |
| Tests | `tests/test_solution_framework.py` | MILP replay equals its objective; MILP ≤ index; type actions reproduce the index; masks and observations valid. |

`diagnose_policy.py`, `run_monte_carlo.py` and `run_sensitivity.py` accept the new
policies: `whittle`, `mpc`, `milp`, `maskppo` (diagnose) and `--include-mpc`,
`--include-milp`, `--maskppo-model-path` (Monte Carlo and sweeps).

## Reference numbers (seeds 50000–50011, paper model)

| Policy | Weighted AoI | Gap to optimum | Freshness violations / episode | Time per decision |
| --- | --- | --- | --- | --- |
| MILP optimum (full knowledge) | 3.44 | — | 4.6 | 60–120 s per episode, offline |
| MPC, 8-slot window | 3.48 | +1.2% | 4.6 | about 0.14 s |
| Whittle-type index | 3.54 | +2.9% | 10.0 | < 1 ms |
| CPU-aware greedy | 3.61 | +5.0% | 19.2 | < 1 ms |
| Max-AoI greedy (paper baseline) | 3.63 | +5.5% | 7.1 | < 1 ms |

The target for the learned policy: MPC quality (about 3.48, few violations) at
under 1 ms per decision. MPC executed through sensor-type actions scores the
same 3.48, so the action space can express it.

## Two action modes

`--action-mode type` (default): the network picks one of the sensor types.
`--action-mode rank` (hybrid): the refreshable types are ranked by the Whittle-type
index and the network picks a rank, so action 0 is exactly the Whittle policy.
MPC's choices are rank 0 in about 70% of slots, rank 1 in 20%, rank 2 in 5%, so
the network only has to learn when to deviate from the index. Use the same mode
for the dataset, the pre-training and the PPO run; evaluate rank models with
`rankppo` / `--rankppo-model-path`.

## Lookahead features (needed to imitate MPC)

`--lookahead-slots 4` adds, per sensor type, the quality of its best upload in
each of the next 4 slots, computed from the known vehicle motion and the expected
data size (what MPC plans with). Without it the network cannot tell when MPC
deviates from the index, and imitation lands at about 3.55 (worse than the
index). With it, a 128x128 network trained by imitation reached 3.47 on the test
seeds (tested with scikit-learn): MPC quality in about 1 ms instead of 140 ms.
Evaluation wrappers read the lookahead length from the model's observation size.

## Workflow (PowerShell, from the repo folder, environment active)

Set `--workers` / `--n-envs` to your CPU core count minus one (7 on an 8-core machine).

```powershell
pip install -r requirements.txt
python -m pytest -q tests

# 1. Baselines and MPC on the same 30 test seeds
python scripts/diagnose_policy.py --policies maxaoi,greedy,whittle,mpc --trials 30

# 2. Recommended method: Whittle-ranked actions + lookahead, imitation of MPC
python scripts/build_imitation_dataset.py --teacher mpc --seed-start 1 --episodes 300 --workers 7 --action-mode rank --lookahead-slots 4 --output results/imitation/rankL4_round0.npz
python scripts/pretrain_imitation.py --datasets results/imitation/rankL4_round0.npz --epochs 40 --action-mode rank --lookahead-slots 4 --output results/imitation/rankL4_bc_round0.zip
python scripts/diagnose_policy.py --policies whittle,mpc,rankppo --rankppo-model-path results/imitation/rankL4_bc_round0.zip --trials 30

# 3. DAgger round (optional: learner acts in half the slots, MPC labels every state)
python scripts/build_imitation_dataset.py --teacher mpc --seed-start 301 --episodes 300 --workers 7 --action-mode rank --lookahead-slots 4 --learner-model results/imitation/rankL4_bc_round0.zip --learner-share 0.5 --output results/imitation/rankL4_round1.npz
python scripts/pretrain_imitation.py --datasets results/imitation/rankL4_round0.npz,results/imitation/rankL4_round1.npz --epochs 40 --action-mode rank --lookahead-slots 4 --output results/imitation/rankL4_bc_round1.zip

# 4. PPO fine-tuning (optional; so far it has not improved on imitation)
python scripts/train_maskable_ppo.py --seed 1 --timesteps 500000 --n-envs 7 --action-mode rank --lookahead-slots 4 --init-model results/imitation/rankL4_bc_round1.zip --learning-rate 0.00005 --clip-range 0.1 --ent-coef 0.001 --output-dir results/rankL4_ppo_seed1

# 5. Benchmark table with the MILP optimum (slow: up to 2 min per scenario)
python scripts/run_monte_carlo.py --trials 30 --seed-start 50000 --include-mpc --include-milp --milp-time-limit 120 --rankppo-model-path results/imitation/rankL4_bc_round1.zip --output-dir results/benchmark
```

What to look for: after step 2 the printed evaluation should already be close to
MPC; step 3 usually closes most of the rest; step 4 should not make it worse
(the best checkpoint is kept, and step 0 of training is the imitation policy).

Notes:
- HiGHS sometimes prints `HighsMipSolverData::transformNewIntegerFeasibleSolution`
  while solving. It is a harmless internal message.
- The MILP assumes data is available at every slot (the paper model). If random
  arrivals are adopted, the oracle needs the sample-age extension; MPC and the
  learned policy work as they are.
- The old feature-weight PPO (`train_ppo_until_convergence.py`) still works and
  is kept as an ablation.

## Reporting

- `run_monte_carlo.py` writes two figures (PNG and PDF): mean weighted AoI with 95%
  confidence intervals next to violations per episode, and the per-scenario gap to
  the MILP optimum (when `--include-milp` is used). Policies far off the scale are
  listed in a note instead of flattening the axis.
- `scripts/paired_significance.py --metrics <run>/monte_carlo_metrics.json` writes
  `significance.md` / `.csv`: paired differences, bootstrap 95% CIs, t-test and
  Wilcoxon p-values, and wins per scenario, against the learned policy.
- `--learned-label` sets the learned policy's display name (default
  "Learned (MPC imitation)"; use e.g. "Learned (imitation + PPO)" for a fine-tuned model).
- Several trained models of the learned policy (one per training seed) can be passed
  comma-separated to `--rankppo-model-path`; put each in a folder named `seed_<k>` so
  results are tagged by training seed. Significance tests average them per scenario
  and report the spread between models.

