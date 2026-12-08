"""Redraw the comparison figures from an existing run_monte_carlo.py output folder.

Example:
  python scripts/replot_benchmark.py --run-dir results/benchmark_milp
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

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
    parser.add_argument("--run-dir", type=str, required=True, help="Folder containing monte_carlo_metrics.json")
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    data = json.loads((run_dir / "monte_carlo_metrics.json").read_text())
    results = {
        name: MonteCarloResult(name, entry["metric_mean_dictionary"], entry["metric_std_dictionary"], entry["per_trial_metric_list"])
        for name, entry in data.items()
    }
    print(plot_monte_carlo_comparison_bar(results, output_path=run_dir / "plots" / "monte_carlo_comparison.png"))
    print(plot_policy_consistency_distribution(results, output_path=run_dir / "plots" / "policy_consistency_distribution.png"))


if __name__ == "__main__":
    main()
