"""Comparison and rollout plotting helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable
import numpy as np
import matplotlib.pyplot as plt

from leader_dt.evaluation.monte_carlo import MonteCarloResult
from leader_dt.simulator.recorder import EpisodeRecord


def _prepare_output_path(output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


OPTIMUM_POLICY_NAME = "MILP Optimum"
LEARNED_POLICY_PREFIX = "Learned"


def _use_academic_style() -> None:
    """Thesis style when SciencePlots is installed; Matplotlib defaults otherwise."""
    try:
        from leader_dt.plotting.academic_style import apply_academic_plot_style

        apply_academic_plot_style()
    except ImportError:
        plt.rcParams.update({"savefig.bbox": "tight", "font.size": 10})


def _trial_values(result: MonteCarloResult, metric_name: str) -> np.ndarray:
    return np.array([row[metric_name] for row in result.per_trial_metric_list], dtype=np.float64)


def _per_scenario(values: np.ndarray, scenario_count: int) -> np.ndarray:
    """Average pooled models (k models x n scenarios, stored model by model) per scenario."""
    if values.size == scenario_count or values.size % scenario_count != 0:
        return values
    return values.reshape(-1, scenario_count).mean(axis=0)


def _shown_and_hidden(results: dict, metric_name: str, outlier_factor: float) -> tuple[list[str], list[str]]:
    means = {name: result.metric_mean_dictionary[metric_name] for name, result in results.items()}
    best = min(means.values())
    shown = sorted([name for name in means if means[name] <= outlier_factor * best], key=lambda name: means[name])
    hidden = [name for name in means if name not in shown]
    return shown, hidden


def _policy_color(name: str) -> str:
    if name.startswith(LEARNED_POLICY_PREFIX):
        return "#D55E00"
    if name == OPTIMUM_POLICY_NAME:
        return "#000000"
    return "#0072B2"


def _hidden_note(results: dict, hidden: list[str], metric_name: str) -> str:
    if not hidden:
        return ""
    parts = [f"{name} ({results[name].metric_mean_dictionary[metric_name]:.2f})" for name in hidden]
    return "Off scale, not shown: " + ", ".join(parts)


def plot_monte_carlo_comparison_bar(
    monte_carlo_result_dictionary: dict[str, MonteCarloResult],
    metric_name: str = "average_weighted_aoi_float",
    output_path: str | Path = "results/plots/monte_carlo_comparison.png",
    title: str | None = None,
    ylabel: str | None = None,
    outlier_factor: float = 1.5,
) -> Path:
    """Mean weighted AoI with 95% confidence intervals (left) and freshness violations (right).

    Policies are sorted best first; policies whose mean is more than ``outlier_factor``
    times the best are listed in a note instead of flattening the scale.  The MILP
    optimum, when present, is drawn as a dashed reference line.  Saved as PNG and PDF.
    """
    _use_academic_style()
    results = monte_carlo_result_dictionary
    shown, hidden = _shown_and_hidden(results, metric_name, outlier_factor)
    positions = np.arange(len(shown))[::-1]
    figure, (aoi_axis, violation_axis) = plt.subplots(
        1, 2, figsize=(6.3, 0.42 * len(shown) + 1.4), sharey=True, gridspec_kw={"width_ratios": [3, 2]}
    )
    for position, name in zip(positions, shown):
        values = _trial_values(results[name], metric_name)
        mean = float(np.mean(values))
        half_width = 1.96 * float(np.std(values, ddof=1)) / np.sqrt(max(len(values), 1)) if len(values) > 1 else 0.0
        color = _policy_color(name)
        aoi_axis.errorbar(mean, position, xerr=half_width, fmt="o", color=color, capsize=3, markersize=5)
        aoi_axis.annotate(f"{mean:.3f}", (mean, position), xytext=(0, 6), textcoords="offset points",
                          ha="center", va="bottom", fontsize=8, color=color)
        violations = _trial_values(results[name], "freshness_violation_count_integer")
        violation_axis.barh(position, float(np.mean(violations)), color=color, alpha=0.8, height=0.55)
        violation_axis.annotate(f"{np.mean(violations):.1f}", (float(np.mean(violations)), position), xytext=(3, 0),
                                textcoords="offset points", va="center", fontsize=8)
    if OPTIMUM_POLICY_NAME in results:
        optimum = results[OPTIMUM_POLICY_NAME].metric_mean_dictionary[metric_name]
        aoi_axis.axvline(optimum, color="#000000", linestyle="--", linewidth=0.8, alpha=0.6)
    aoi_axis.set_yticks(positions)
    aoi_axis.set_yticklabels(shown)
    aoi_axis.set_xlabel(ylabel or "Weighted AoI (slots), mean ± 95% CI")
    aoi_axis.margins(x=0.12)
    violation_axis.set_xlabel("Violations / episode")
    violation_axis.margins(x=0.3)
    trial_count = len(_trial_values(results[shown[0]], metric_name))
    figure.suptitle(title or f"Policy comparison on {trial_count} test scenarios", fontsize=11)
    note = _hidden_note(results, hidden, metric_name)
    if note:
        figure.text(0.01, 0.005, note, fontsize=7.5, color="#555555", ha="left", va="bottom")
    figure.tight_layout(rect=(0, 0.04 if note else 0, 1, 1))
    path = _prepare_output_path(output_path)
    figure.savefig(path, dpi=300)
    figure.savefig(path.with_suffix(".pdf"))
    plt.close(figure)
    return path


def plot_policy_consistency_distribution(
    monte_carlo_result_dictionary: dict[str, MonteCarloResult],
    metric_name: str = "average_weighted_aoi_float",
    output_path: str | Path = "results/plots/policy_consistency_distribution.png",
    title: str | None = None,
    ylabel: str | None = None,
    outlier_factor: float = 1.5,
) -> Path:
    """Per-scenario spread: gap to the MILP optimum in % when it was evaluated, else the raw metric."""
    _use_academic_style()
    results = monte_carlo_result_dictionary
    shown, hidden = _shown_and_hidden(results, metric_name, outlier_factor)
    has_optimum = OPTIMUM_POLICY_NAME in results
    scenario_count = min(len(result.per_trial_metric_list) for result in results.values())
    if has_optimum:
        optimum = _trial_values(results[OPTIMUM_POLICY_NAME], metric_name)
        shown = [name for name in shown if name != OPTIMUM_POLICY_NAME]
    data = []
    for name in shown:
        # A policy evaluated with several trained models is averaged per scenario.
        values = _per_scenario(_trial_values(results[name], metric_name), scenario_count)
        if has_optimum:
            values = 100.0 * (values / optimum - 1.0)
        data.append(values)
    positions = np.arange(len(shown))[::-1]
    figure, axis = plt.subplots(figsize=(6.3, 0.42 * len(shown) + 1.3))
    try:
        boxes = axis.boxplot(data, positions=positions, orientation="horizontal", showmeans=True, widths=0.55,
                             patch_artist=True, medianprops={"color": "#000000"})
    except TypeError:  # Matplotlib < 3.10
        boxes = axis.boxplot(data, positions=positions, vert=False, showmeans=True, widths=0.55, patch_artist=True,
                             medianprops={"color": "#000000"})
    for patch, name in zip(boxes["boxes"], shown):
        patch.set_facecolor(_policy_color(name))
        patch.set_alpha(0.35)
    axis.set_yticks(positions)
    axis.set_yticklabels(shown)
    if has_optimum:
        axis.axvline(0.0, color="#000000", linestyle="--", linewidth=0.8, alpha=0.6)
        axis.set_xlabel(ylabel or "Gap to the MILP optimum per scenario (%)")
        default_title = "Per-scenario gap to the optimum (triangle = mean)"
    else:
        axis.set_xlabel(ylabel or "Average weighted AoI per scenario (slots)")
        default_title = "Per-scenario spread (triangle = mean)"
    axis.set_title(title or default_title, fontsize=11)
    note = _hidden_note(results, hidden, metric_name)
    if note:
        figure.text(0.01, 0.005, note, fontsize=7.5, color="#555555", ha="left", va="bottom")
    figure.tight_layout(rect=(0, 0.05 if note else 0, 1, 1))
    path = _prepare_output_path(output_path)
    figure.savefig(path, dpi=300)
    figure.savefig(path.with_suffix(".pdf"))
    plt.close(figure)
    return path


def plot_aoi_trajectory(
    episode_record: EpisodeRecord,
    output_path: str | Path = "results/plots/aoi_trajectory.png",
    title: str = "AoI trajectory",
    max_pairs_to_plot: int = 20,
) -> Path:
    aoi_history_matrix = episode_record.aoi_history_matrix()
    path = _prepare_output_path(output_path)
    plt.figure(figsize=(10, 5))
    if aoi_history_matrix.size > 0:
        pair_count_to_plot = min(max_pairs_to_plot, aoi_history_matrix.shape[1])
        for pair_index in range(pair_count_to_plot):
            plt.plot(np.arange(1, aoi_history_matrix.shape[0] + 1), aoi_history_matrix[:, pair_index], alpha=0.75)
    plt.xlabel("Time slot")
    plt.ylabel("AoI (slots)")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()
    return path


def plot_cpu_backlog(
    episode_record: EpisodeRecord,
    output_path: str | Path = "results/plots/cpu_backlog.png",
    title: str = "CPU backlog trajectory",
) -> Path:
    backlog_values = [record.cpu_backlog_cycles_float for record in episode_record.step_records]
    path = _prepare_output_path(output_path)
    plt.figure(figsize=(8, 4.5))
    plt.plot(np.arange(1, len(backlog_values) + 1), backlog_values, marker="o")
    plt.xlabel("Time slot")
    plt.ylabel("CPU backlog (cycles)")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()
    return path


def plot_accuracy_compliance(
    episode_record: EpisodeRecord,
    accuracy_threshold_float: float,
    output_path: str | Path = "results/plots/accuracy_compliance.png",
    title: str = "Upload accuracy compliance",
) -> Path:
    accuracy_values = [record.achieved_accuracy_float for record in episode_record.step_records if not np.isnan(record.achieved_accuracy_float)]
    path = _prepare_output_path(output_path)
    plt.figure(figsize=(8, 4.5))
    if accuracy_values:
        plt.scatter(np.arange(1, len(accuracy_values) + 1), accuracy_values)
    plt.axhline(accuracy_threshold_float, linestyle="--", label="Accuracy threshold")
    plt.xlabel("Refresh event")
    plt.ylabel("Achieved accuracy")
    plt.title(title)
    plt.ylim(0.0, 1.05)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()
    return path
