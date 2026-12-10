"""Merge several run_monte_carlo.py output folders (e.g. seed ranges run in parallel) into one.

Each input folder must contain monte_carlo_metrics.json.  Per-scenario rows are concatenated
per policy (scenarios must not overlap), means and standard deviations are recomputed, and the
merged metrics and comparison plots are written to --output-dir.

Example (8 terminals, 30 scenarios, then merge):
  python scripts/run_monte_carlo.py --seed-start 50000 --trials 4 --include-mpc --include-milp --output-dir results/bench_parts/p0
  ...
  python scripts/merge_monte_carlo.py --run-dirs results/bench_parts/p0 results/bench_parts/p1 ... --output-dir results/benchmark
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from leader_dt.evaluation.monte_carlo import MonteCarloResult  # noqa: E402
from leader_dt.plotting.comparison_plots import (  # noqa: E402
    plot_monte_carlo_comparison_bar,
    plot_policy_consistency_distribution,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dirs", nargs="+", required=True, help="Folders containing monte_carlo_metrics.json")
    parser.add_argument("--output-dir", type=str, required=True)
    args = parser.parse_args()

    rows_by_policy: dict[str, list[dict]] = {}
    for run_dir in args.run_dirs:
        data = json.loads((Path(run_dir) / "monte_carlo_metrics.json").read_text())
        for name, entry in data.items():
            rows_by_policy.setdefault(name, []).extend(entry["per_trial_metric_list"])

    results = {}
    merged_json = {}
    for name, rows in rows_by_policy.items():
        keys = [key for key, value in rows[0].items() if isinstance(value, (int, float)) and not isinstance(value, bool)]
        mean = {key: float(np.mean([row[key] for row in rows])) for key in keys}
        std = {key: float(np.std([row[key] for row in rows])) for key in keys}
        results[name] = MonteCarloResult(name, mean, std, rows)
        merged_json[name] = {"metric_mean_dictionary": mean, "metric_std_dictionary": std, "per_trial_metric_list": rows}
        print(f"{name:32s} scenarios={len(rows):3d}  " + "  ".join(
            f"{key}={mean[key]:.4f}" for key in keys if "aoi" in key.lower() or "violation" in key.lower()))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "monte_carlo_metrics.json").write_text(json.dumps(merged_json, indent=2))
    print(plot_monte_carlo_comparison_bar(results, output_path=output_dir / "plots" / "monte_carlo_comparison.png"))
    print(plot_policy_consistency_distribution(results, output_path=output_dir / "plots" / "policy_consistency_distribution.png"))


if __name__ == "__main__":
    main()
