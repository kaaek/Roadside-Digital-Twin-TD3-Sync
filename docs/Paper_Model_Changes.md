# Aligning the simulator with the paper's model (Section III)

This change makes the simulator implement the system model and problem
formulation of the paper (Eqs. (1)–(4)). Physical constants from standards
(3GPP TR 37.885 path loss at 5.9 GHz, 23 dBm transmit power, −174 dBm/Hz noise
with a 9 dB noise figure, 1.8 MHz sub-channel, 2 GHz CPU, cycles per bit,
payload sizes, sensing delays) are unchanged.

## Model changes

| Paper element | Before | After | Files |
| --- | --- | --- | --- |
| Data availability δ_i(t) | Poisson arrivals (λ = 0.10) | Data available at every slot (`DEFAULT_SAMPLE_ARRIVAL_RATE_PER_SLOT = None`); Poisson kept as an option | `constants.py` |
| Eq. (1) channel | 3GPP path loss + 3 dB shadowing | 3GPP path loss only: κ₀ = 10^−(32.4 + 20 log10 5.9)/10, α = 2. Shadowing kept as an option (`DEFAULT_SHADOWING_STD_DB`) | `constants.py` |
| Eq. (3) CPU backlog | Per-pair backlog; work of vehicles leaving Zone B was deleted | Single backlog C(t+1) = max{0, C(t) + κ_i x_i(t) − f_L ζ}; collected work is never dropped | `dynamics.py`, `state.py` |
| T_exit | 40-slot episode, leader still mid-zone (920 m of 2000 m) | Leader starts at the zone entry, drives at nominal speed, exits at T: zone length = v·T·ζ = 920 m | `constants.py`, `config.py`, `scenario.py` |
| Constraint 4g (accuracy) | Soft: uploads below η_acc allowed and counted as failures | Hard: requests clipped to [η_acc, 1]; only pairs with R_i ζ ≥ η_acc δ_i are feasible, so every upload meets 4d, 4f and 4g | `action.py`, `dynamics.py` |
| Constraint 4c (one pair per slot) | Action could request accuracy 0 (idle) | The leader idles only when no pair is feasible | `action.py` |
| Objective (4a), constraint (4b) | Averaged over sensor types with a provider in Zone B | Averaged over all sensor types | `dynamics.py`, `environment.py` |
| Sensor types | First 8 included LiDAR, not Ambient Weather | First 8 are the paper's types (camera, radar, engine temp., BMS, TPMS, IMU, ambient weather, fuel level); LiDAR and the rest are used when `sensor_type_count > 8` | `constants.py` |

## Learning changes (Section IV)

- Action box is now [−1, 1] (Stable-Baselines3 recommendation). The first six
  values are the feature weights; the last maps to accuracy
  η_acc + (1 − η_acc)(a + 1)/2.
- Reward: r(t) = −weighted AoI/τ − 25·(weighted squared AoI excess over τ)
  − 20·log(1 + undrainable backlog / f_L ζ), where the undrainable backlog is the
  part of C(t) that cannot be processed before T_exit. The flat accuracy bonus,
  the accuracy-shortfall term and the duplicate proximity term are removed.
- PPO: `log_std_init = −1` (was 0), `ent_coef = 0.001` (was 0); new CLI flag
  `--log-std-init`.
- PPO convergence training keeps the checkpoint with the lowest penalized score
  (AoI + violation penalties) instead of the highest reward.
- TD3 action noise doubled to 0.10 to keep the same noise relative to the wider box.
- Sensitivity sweeps over zone size and speed now set the horizon to the
  leader's exit slot.

## Reference results (30 seeds 50000–50029, new defaults, no training)

| Policy | Weighted AoI | Freshness violations / episode | Failed uploads | Episodes with CPU backlog at T |
| --- | --- | --- | --- | --- |
| CPU-aware greedy | 3.60 | 18.5 | 0% | 0% |
| Fixed rule (urgency + reachable acc. − 0.3 CPU − 0.3 age) | 3.58 | 13.3 | 0% | 7% |
| Max-AoI greedy | 3.65 | 6.4 | 0% | 3% |
| Random feasible pair | 6.56 | 72.5 | 0% | 3% |
| Untrained PPO (std e⁻¹) | 6.44 | 92.0 | 0% | 7% |
| Proximity greedy | 9.90 | 110.1 | 0% | 7% |

PPO should reach a weighted AoI below about 3.6 with fewer violations than the
greedy baselines and no CPU backlog at T.

## Known open points

- Vehicles start ahead of the leader inside Zone B and leave it before the
  leader does, so the last 2–3 slots often have no provider, and 57% of the
  remaining violations occur when no provider of that type is reachable.
  Placing some vehicles in Zone A (entering behind the leader) would keep the
  traffic density steady; this is a modeling choice to agree on.
- The MILP benchmark lives in MATLAB outside this repo and must be updated to
  this model (per-type AoI, 3GPP path loss, 920 m zone).
- `docs/Context.md` and `docs/Experiment_Setup.md` still describe the previous
  model.
- `scripts/train_td3_until_convergence.py` still selects by reward.
- Models trained before this change are incompatible (different action box and
  reward) and must be retrained.
