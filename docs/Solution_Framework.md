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

## Workflow (PowerShell, from the repo folder, environment active)

Set `--workers` / `--n-envs` to your CPU core count minus one.

```powershell
pip install -r requirements.txt
python -m pytest -q tests

# 1. Baselines and MPC on the same 30 test seeds
python scripts/diagnose_policy.py --policies maxaoi,greedy,whittle,mpc --trials 30

# 2. Imitation data from the MPC teacher (round 0), then behaviour cloning
python scripts/build_imitation_dataset.py --teacher mpc --seed-start 1 --episodes 300 --workers 7 --output results/imitation/mpc_round0.npz
python scripts/pretrain_imitation.py --datasets results/imitation/mpc_round0.npz --epochs 30 --output results/imitation/bc_round0.zip

# 3. DAgger round 1: the learner acts in half the slots, MPC labels every state
python scripts/build_imitation_dataset.py --teacher mpc --seed-start 301 --episodes 300 --workers 7 --learner-model results/imitation/bc_round0.zip --learner-share 0.5 --output results/imitation/mpc_round1.npz
python scripts/pretrain_imitation.py --datasets results/imitation/mpc_round0.npz,results/imitation/mpc_round1.npz --epochs 30 --output results/imitation/bc_round1.zip

# 4. PPO fine-tuning from the imitation model
python scripts/train_maskable_ppo.py --seed 1 --timesteps 1000000 --n-envs 7 --init-model results/imitation/bc_round1.zip --learning-rate 0.0001 --clip-range 0.1 --ent-coef 0.001 --output-dir results/maskppo_bc_seed1

# 5. Ablation: the same PPO from scratch
python scripts/train_maskable_ppo.py --seed 1 --timesteps 1000000 --n-envs 7 --output-dir results/maskppo_scratch_seed1

# 6. Compare everything on the test seeds
python scripts/diagnose_policy.py --policies maxaoi,whittle,mpc,maskppo --maskppo-model-path results/maskppo_bc_seed1/models/best_maskppo.zip --trials 30

# Hybrid (rank mode): same steps with --action-mode rank
python scripts/build_imitation_dataset.py --teacher mpc --seed-start 1 --episodes 300 --workers 7 --action-mode rank --output results/imitation/rank_round0.npz
python scripts/pretrain_imitation.py --datasets results/imitation/rank_round0.npz --epochs 40 --action-mode rank --output results/imitation/rank_bc_round0.zip
python scripts/train_maskable_ppo.py --seed 1 --timesteps 1000000 --n-envs 7 --action-mode rank --init-model results/imitation/rank_bc_round0.zip --learning-rate 0.0001 --clip-range 0.1 --ent-coef 0.001 --output-dir results/rankppo_bc_seed1
python scripts/diagnose_policy.py --policies whittle,mpc,rankppo --rankppo-model-path results/rankppo_bc_seed1/models/best_maskppo.zip --trials 30

# 7. Benchmark table with the MILP optimum (slow: up to 2 min per scenario)
python scripts/run_monte_carlo.py --trials 30 --seed-start 50000 --include-mpc --include-milp --milp-time-limit 120 --maskppo-model-path results/maskppo_bc_seed1/models/best_maskppo.zip --output-dir results/benchmark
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
