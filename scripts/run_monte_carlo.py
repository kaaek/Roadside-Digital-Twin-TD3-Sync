"""Run Monte Carlo evaluation for baselines, TD3, and PPO policies.

The Greedy baseline used here is CPU-aware by default. Its CPU penalty and
requested accuracy fraction can be overridden from the command line. The script
keeps the historical ``--model-path`` argument as a TD3 checkpoint alias while
adding explicit ``--td3-model-path`` and ``--ppo-model-path`` arguments for
multi-RL-model comparisons.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from leader_dt import constants
from leader_dt.config import MonteCarloConfig, SimulationConfig
from leader_dt.evaluation.monte_carlo import MonteCarloEvaluator
from leader_dt.evaluation.policy_factory import build_policy_dictionary, model_path_metadata
from leader_dt.evaluation.reporting import ReportWriter
from leader_dt.plotting.comparison_plots import plot_monte_carlo_comparison_bar, plot_policy_consistency_distribution
from leader_dt.simulator.type_environment import SensorTypeSchedulingEnv

def main() -> None:
    """Run Monte Carlo evaluation and save metrics, plots, and a report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seed-start", type=int, default=1)
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Backward-compatible alias for --td3-model-path.",
    )
    parser.add_argument(
        "--td3-model-path",
        type=str,
        default=None,
        help="Optional Stable-Baselines3 TD3 checkpoint path, or comma-separated paths (one per training seed).",
    )
    parser.add_argument(
        "--ppo-model-path",
        type=str,
        default=None,
        help="Optional Stable-Baselines3 PPO checkpoint path, or comma-separated paths (one per training seed).",
    )
    parser.add_argument(
        "--maskppo-model-path",
        type=str,
        default=None,
        help="Optional MaskablePPO (sensor-type action) checkpoint path, or comma-separated paths.",
    )
    parser.add_argument(
        "--rankppo-model-path",
        type=str,
        default=None,
        help="Optional MaskablePPO trained with --action-mode rank (Whittle-ranked), or comma-separated paths.",
    )
    parser.add_argument(
        "--learned-action-mode",
        choices=["rank", "drank"],
        default="rank",
        help="Action mode the --rankppo-model-path model was trained with.",
    )
    parser.add_argument(
        "--learned-label",
        type=str,
        default="Learned (MPC imitation)",
        help="Display name of the --rankppo-model-path policy (e.g. 'Learned (imitation + PPO)').",
    )
    parser.add_argument("--include-mpc", action="store_true", help="Also evaluate the rolling-horizon MILP policy.")
    parser.add_argument("--mpc-window", type=int, default=8)
    parser.add_argument(
        "--freshness-thresholds",
        type=str,
        default=None,
        help="Optional comma-separated tau_max per sensor type, in sensor-type order "
             "(e.g. 5,5,10,10,20,8,30,30).  Omit to use the same tau_max for every type.",
    )
    parser.add_argument("--include-milp", action="store_true", help="Also evaluate the offline MILP optimum (benchmark).")
    parser.add_argument("--milp-time-limit", type=float, default=300.0)
    parser.add_argument("--milp-candidates", type=int, default=3,
                        help="Freshest candidates kept per sensor type and slot in the MILP (0 = all).")
    parser.add_argument("--output-dir", type=str, default="results/metrics")
    parser.add_argument(
        "--greedy-lambda-cpu",
        type=float,
        default=constants.DEFAULT_GREEDY_CPU_LAMBDA,
        help="CPU penalty coefficient for the CPU-aware Greedy baseline.",
    )
    parser.add_argument(
        "--greedy-requested-accuracy-fraction",
        type=float,
        default=constants.DEFAULT_GREEDY_REQUESTED_ACCURACY_FRACTION,
        help="Payload fraction requested by the CPU-aware Greedy baseline.",
    )
    args = parser.parse_args()

    simulation_config = SimulationConfig(random_seed=args.seed_start)
    if args.freshness_thresholds:
        simulation_config = replace(
            simulation_config,
            system=replace(
                simulation_config.system,
                freshness_threshold_by_type=tuple(float(value) for value in args.freshness_thresholds.split(",")),
            ),
        )
    monte_carlo_config = MonteCarloConfig(trial_count=args.trials, seed_start=args.seed_start)

    # SensorTypeSchedulingEnv has the same dynamics and metrics as LeaderSynchronizationEnv
    # and accepts every policy's actions, so all policies run in it on the same scenarios.
    def environment_factory() -> SensorTypeSchedulingEnv:
        return SensorTypeSchedulingEnv(simulation_config)

    evaluator = MonteCarloEvaluator(trial_count=monte_carlo_config.trial_count, seed_start=monte_carlo_config.seed_start)
    results = evaluator.evaluate_policy_dictionary(
        build_policy_dictionary(
            legacy_model_path=args.model_path,
            td3_model_path=args.td3_model_path,
            ppo_model_path=args.ppo_model_path,
            # include_random_policy=True,
            greedy_lambda_cpu=args.greedy_lambda_cpu,
            greedy_requested_accuracy_fraction=args.greedy_requested_accuracy_fraction,
            maskppo_model_path=args.maskppo_model_path,
            rankppo_model_path=args.rankppo_model_path,
            learned_policy_label=args.learned_label,
            learned_action_mode=args.learned_action_mode,
            include_mpc=args.include_mpc,
            mpc_window_slots=args.mpc_window,
            include_milp=args.include_milp,
            milp_time_limit_seconds=args.milp_time_limit,
            milp_candidates_per_type_slot=(args.milp_candidates or None),
        ),
        environment_factory,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_writer = ReportWriter()
    metrics_json_path = output_dir / "monte_carlo_metrics.json"
    metrics_csv_path = output_dir / "monte_carlo_metrics.csv"
    # Keep the historical JSON shape: top-level policy names map directly to
    # MonteCarloResult objects. Greedy parameters are stored in the report.
    report_writer.save_metrics_json(results, metrics_json_path)
    report_writer.save_metrics_csv(report_writer.monte_carlo_results_to_rows(results), metrics_csv_path)

    plot_output_dir = output_dir / "plots"
    plot_paths = [
        str(plot_monte_carlo_comparison_bar(results, output_path=plot_output_dir / "monte_carlo_comparison.png")),
        str(plot_policy_consistency_distribution(results, output_path=plot_output_dir / "policy_consistency_distribution.png")),
    ]
    report = report_writer.build_report(
        config_used=simulation_config,
        seed_used=args.seed_start,
        model_path=args.td3_model_path or args.model_path or args.ppo_model_path,
        training_hyperparameters={
            **model_path_metadata(
                legacy_model_path=args.model_path,
                td3_model_path=args.td3_model_path,
                ppo_model_path=args.ppo_model_path,
            ),
            "greedy_lambda_cpu": args.greedy_lambda_cpu,
            "greedy_requested_accuracy_fraction": args.greedy_requested_accuracy_fraction,
        },
        metrics_json_path=str(metrics_json_path),
        metrics_csv_path=str(metrics_csv_path),
        plot_paths=plot_paths,
    )
    report_writer.save_report(report, output_dir / "monte_carlo_report.json")
    print("TD3 model path:", args.td3_model_path or args.model_path)
    print("PPO model path:", args.ppo_model_path)
    print("Greedy lambda_cpu:", args.greedy_lambda_cpu)
    print("Greedy requested accuracy fraction:", args.greedy_requested_accuracy_fraction)
    print("Saved", metrics_json_path)
    print("Saved", metrics_csv_path)
    for plot_path in plot_paths:
        print("Saved", plot_path)
    for policy_name, result in results.items():
        print(policy_name, result.metric_mean_dictionary)


if __name__ == "__main__":
    main()
