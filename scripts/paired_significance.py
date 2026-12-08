"""Paired significance tests between one reference policy and every other policy.

Reads ``monte_carlo_metrics.json`` from ``run_monte_carlo.py``.  All policies were
run on the same scenarios, so the comparisons are paired per scenario:
- mean difference with a bootstrap 95% confidence interval,
- paired t-test and Wilcoxon signed-rank test,
- number of scenarios won / tied,
for weighted AoI and freshness violations, plus each policy's gap to the MILP
optimum when it was evaluated.  A policy evaluated with several trained models
(comma-separated model paths) is averaged per scenario over its models, and the
spread between models is reported.

Example:
  python scripts/paired_significance.py --metrics results/benchmark/monte_carlo_metrics.json
Writes significance.md and significance.csv next to the metrics file.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

OPTIMUM = "MILP Optimum"
METRICS = (
    ("average_weighted_aoi_float", "Weighted AoI"),
    ("freshness_violation_count_integer", "Violations / episode"),
)


def per_scenario(entry: dict, metric: str, scenario_count: int) -> tuple[np.ndarray, float | None]:
    """Values per scenario (averaged over pooled models) and the between-model std of the mean."""
    rows = entry["per_trial_metric_list"]
    values = np.array([row[metric] for row in rows], dtype=np.float64)
    if values.size == scenario_count or values.size % scenario_count:
        return values, None
    by_model = values.reshape(-1, scenario_count)
    return by_model.mean(axis=0), float(by_model.mean(axis=1).std(ddof=1))


def bootstrap_interval(differences: np.ndarray, repetitions: int = 10_000, seed: int = 0) -> tuple[float, float]:
    generator = np.random.default_rng(seed)
    means = generator.choice(differences, size=(repetitions, differences.size)).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def p_values(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    if np.allclose(a, b):
        return 1.0, 1.0
    t_p = float(stats.ttest_rel(a, b).pvalue)
    try:
        w_p = float(stats.wilcoxon(a, b).pvalue)
    except ValueError:
        w_p = float("nan")
    return t_p, w_p


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metrics", type=str, required=True, help="monte_carlo_metrics.json")
    parser.add_argument("--reference", type=str, default=None,
                        help="Policy to compare against all others (default: the one whose name starts with 'Learned').")
    args = parser.parse_args()

    metrics_path = Path(args.metrics)
    data = json.loads(metrics_path.read_text())
    reference = args.reference or next((name for name in data if name.startswith("Learned")), None)
    if reference is None or reference not in data:
        raise SystemExit(f"Reference policy not found; available: {', '.join(data)}")
    scenario_count = min(len(entry["per_trial_metric_list"]) for entry in data.values())

    summary_rows = []
    for name, entry in data.items():
        aoi, aoi_spread = per_scenario(entry, METRICS[0][0], scenario_count)
        violations, _ = per_scenario(entry, METRICS[1][0], scenario_count)
        row = {"policy": name, "weighted_aoi": aoi.mean(), "between_model_std": aoi_spread,
               "violations_per_episode": violations.mean()}
        if OPTIMUM in data:
            optimum, _ = per_scenario(data[OPTIMUM], METRICS[0][0], scenario_count)
            row["gap_to_optimum_percent"] = 100.0 * (aoi.mean() / optimum.mean() - 1.0)
        summary_rows.append(row)
    summary_rows.sort(key=lambda row: row["weighted_aoi"])

    comparison_rows = []
    for metric, label in METRICS:
        reference_values, _ = per_scenario(data[reference], metric, scenario_count)
        for name, entry in data.items():
            if name == reference:
                continue
            other, _ = per_scenario(entry, metric, scenario_count)
            differences = other - reference_values  # positive = reference is better (lower)
            low, high = bootstrap_interval(differences)
            t_p, w_p = p_values(other, reference_values)
            comparison_rows.append({
                "metric": label, "versus": name, "mean_difference": float(differences.mean()),
                "ci_low": low, "ci_high": high, "t_test_p": t_p, "wilcoxon_p": w_p,
                "reference_wins": int(np.sum(differences > 1e-9)), "ties": int(np.sum(np.abs(differences) <= 1e-9)),
                "scenarios": scenario_count,
            })

    lines = [f"# Paired comparison: {reference}", "", f"{scenario_count} test scenarios, same scenarios for every policy.", ""]
    lines += ["| Policy | Weighted AoI | Gap to optimum | Between-model std | Violations / episode |",
              "| --- | --- | --- | --- | --- |"]
    for row in summary_rows:
        gap = f"{row['gap_to_optimum_percent']:+.1f}%" if "gap_to_optimum_percent" in row else "—"
        spread = f"{row['between_model_std']:.3f}" if row["between_model_std"] is not None else "—"
        lines.append(f"| {row['policy']} | {row['weighted_aoi']:.3f} | {gap} | {spread} | {row['violations_per_episode']:.2f} |")
    lines += ["", f"Differences are (other − {reference}); positive means {reference} is better.", "",
              "| Metric | Versus | Mean difference | 95% CI | t-test p | Wilcoxon p | Reference wins |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in comparison_rows:
        lines.append(
            f"| {row['metric']} | {row['versus']} | {row['mean_difference']:+.4f} | "
            f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] | {row['t_test_p']:.2g} | {row['wilcoxon_p']:.2g} | "
            f"{row['reference_wins']}/{row['scenarios']} (ties {row['ties']}) |"
        )
    report = "\n".join(lines)
    print(report)
    (metrics_path.parent / "significance.md").write_text(report + "\n", encoding="utf-8")
    with (metrics_path.parent / "significance.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison_rows[0]))
        writer.writeheader()
        writer.writerows(comparison_rows)
    print(f"\nSaved {metrics_path.parent / 'significance.md'} and significance.csv")


if __name__ == "__main__":
    main()
