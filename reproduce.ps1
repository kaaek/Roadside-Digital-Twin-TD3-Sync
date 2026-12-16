# Reproduce every result: train the learned schedulers, run the sweeps and draw the figure.
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\reproduce.ps1 [-Workers 8]
# Each step skips work that is already finished, so the script can be stopped and restarted.
# Approximate cost on 8 cores: training 30-60 min per model (9 models); sweeps of the greedy
# baselines and the learned scheduler a few minutes; the MILP benchmark 10-15 min per scenario
# (400 scenarios), which dominates the total.
param([int]$Workers = 8)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
$W = "$Workers"
$out = "results"

function Run([string[]]$PyArgs) {
    & $py @PyArgs
    if ($LASTEXITCODE -ne 0) { throw "failed: python $($PyArgs -join ' ')" }
}

# 1. Learned scheduler at the default point (p = 0.3, 4 sensors per vehicle), with its convergence curve.
if (-not (Test-Path "$out/models/sample_probability_0.3.zip")) {
    if (-not (Test-Path "$out/datasets/sample_probability_0.3.npz")) {
        Run @("scripts/build_dataset.py", "--setting", "sample_probability=0.3", "--episodes", "50", "--workers", $W,
              "--output", "$out/datasets/sample_probability_0.3.npz")
    }
    Run @("scripts/train_scheduler.py", "--datasets", "$out/datasets/sample_probability_0.3.npz",
          "--setting", "sample_probability=0.3", "--curve-output", "$out/convergence.csv",
          "--output", "$out/models/sample_probability_0.3.zip")
}
# The default point is also the 4-sensor point of the second sweep.
if (-not (Test-Path "$out/models/sensors_per_vehicle_4.zip")) {
    Copy-Item "$out/models/sample_probability_0.3.zip" "$out/models/sensors_per_vehicle_4.zip"
}

# 2. One learned scheduler per remaining sweep value.
Run @("scripts/train_models.py", "--parameter", "sample_probability", "--values", "0.1,0.2,0.4,0.5", "--workers", $W)
Run @("scripts/train_models.py", "--parameter", "sensors_per_vehicle", "--values", "2,6,8", "--workers", $W)

# 3. Sweeps on the 50 test scenarios (seeds 50000-50049).
$policies = "learned_scheduler,max_aoi_greedy,proximity_greedy"
Run @("scripts/run_sweep.py", "--parameter", "sample_probability", "--values", "0.1,0.2,0.3,0.4,0.5",
      "--policies", $policies, "--workers", $W, "--output", "$out/probability.csv")
Run @("scripts/run_sweep.py", "--parameter", "sensors_per_vehicle", "--values", "2,4,6,8",
      "--policies", $policies, "--workers", $W, "--output", "$out/sensors.csv")
Run @("scripts/run_sweep.py", "--parameter", "sample_probability", "--values", "0.1,0.2,0.3,0.4,0.5",
      "--policies", "milp", "--workers", $W, "--output", "$out/probability_milp.csv")
Run @("scripts/merge_results.py", "copy-point", "--source", "$out/probability_milp.csv", "--from", "sample_probability=0.3",
      "--target", "$out/sensors_milp.csv", "--to", "sensors_per_vehicle=4")
Run @("scripts/run_sweep.py", "--parameter", "sensors_per_vehicle", "--values", "2,6,8",
      "--policies", "milp", "--workers", $W, "--output", "$out/sensors_milp.csv")

# 4. Figure.
Run @("scripts/merge_results.py", "merge", "$out/probability.csv", "$out/probability_milp.csv", "--output", "$out/fig_probability.csv")
Run @("scripts/merge_results.py", "merge", "$out/sensors.csv", "$out/sensors_milp.csv", "--output", "$out/fig_sensors.csv")
Run @("scripts/plot_figures.py", "--results", "$out/convergence.csv", "$out/fig_probability.csv", "$out/fig_sensors.csv",
      "--output", "$out/fig_results.png")
