#!/usr/bin/env bash
# Reproduce every result: train the learned schedulers, run the sweeps and draw the figure.
#   bash reproduce.sh [workers]
# Each step skips work that is already finished, so the script can be stopped and restarted.
# Approximate cost on 8 cores: training 30-60 min per model (9 models); sweeps of the greedy
# baselines and the learned scheduler a few minutes; the MILP benchmark 10-15 min per scenario
# (400 scenarios), which dominates the total.
set -euo pipefail
cd "$(dirname "$0")"
W="${1:-8}"
PY="${PYTHON:-python}"
OUT=results

# 1. Learned scheduler at the default point (p = 0.3, 4 sensors per vehicle), with its convergence curve.
if [ ! -f "$OUT/models/sample_probability_0.3.zip" ]; then
  [ -f "$OUT/datasets/sample_probability_0.3.npz" ] || \
    "$PY" scripts/build_dataset.py --setting sample_probability=0.3 --episodes 50 --workers "$W" \
      --output "$OUT/datasets/sample_probability_0.3.npz"
  "$PY" scripts/train_scheduler.py --datasets "$OUT/datasets/sample_probability_0.3.npz" --setting sample_probability=0.3 \
    --curve-output "$OUT/convergence.csv" --output "$OUT/models/sample_probability_0.3.zip"
fi
# The default point is also the 4-sensor point of the second sweep.
[ -f "$OUT/models/sensors_per_vehicle_4.zip" ] || cp "$OUT/models/sample_probability_0.3.zip" "$OUT/models/sensors_per_vehicle_4.zip"

# 2. One learned scheduler per remaining sweep value.
"$PY" scripts/train_models.py --parameter sample_probability --values 0.1,0.2,0.4,0.5 --workers "$W"
"$PY" scripts/train_models.py --parameter sensors_per_vehicle --values 2,6,8 --workers "$W"

# 3. Sweeps on the 50 test scenarios (seeds 50000-50049).
POLICIES=learned_scheduler,max_aoi_greedy,proximity_greedy
"$PY" scripts/run_sweep.py --parameter sample_probability --values 0.1,0.2,0.3,0.4,0.5 --policies "$POLICIES" \
  --workers "$W" --output "$OUT/probability.csv"
"$PY" scripts/run_sweep.py --parameter sensors_per_vehicle --values 2,4,6,8 --policies "$POLICIES" \
  --workers "$W" --output "$OUT/sensors.csv"
"$PY" scripts/run_sweep.py --parameter sample_probability --values 0.1,0.2,0.3,0.4,0.5 --policies milp \
  --workers "$W" --output "$OUT/probability_milp.csv"
"$PY" scripts/merge_results.py copy-point --source "$OUT/probability_milp.csv" --from sample_probability=0.3 \
  --target "$OUT/sensors_milp.csv" --to sensors_per_vehicle=4
"$PY" scripts/run_sweep.py --parameter sensors_per_vehicle --values 2,6,8 --policies milp \
  --workers "$W" --output "$OUT/sensors_milp.csv"

# 4. Figure.
"$PY" scripts/merge_results.py merge "$OUT/probability.csv" "$OUT/probability_milp.csv" --output "$OUT/fig_probability.csv"
"$PY" scripts/merge_results.py merge "$OUT/sensors.csv" "$OUT/sensors_milp.csv" --output "$OUT/fig_sensors.csv"
"$PY" scripts/plot_figures.py --results "$OUT/convergence.csv" "$OUT/fig_probability.csv" "$OUT/fig_sensors.csv" \
  --output "$OUT/fig_results.png"
