"""Train MaskablePPO on the sensor-type environment, optionally starting from an imitation model.

Every ``--eval-frequency-steps`` the deterministic policy is evaluated on held-out
seeds; the checkpoint with the lowest penalized score (weighted AoI + violation
penalties) is kept as ``best_maskppo.zip``.  History goes to metrics/history.csv.

Examples (PowerShell, one line each):
  From scratch:        python scripts/train_maskable_ppo.py --seed 1 --timesteps 1000000 --n-envs 8 --output-dir results/maskppo_scratch_seed1
  From imitation:      python scripts/train_maskable_ppo.py --seed 1 --timesteps 1000000 --n-envs 8 --init-model results/imitation/bc_round1.zip --learning-rate 0.0001 --clip-range 0.1 --ent-coef 0.001 --output-dir results/maskppo_bc_seed1
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from maskable_common import build_model, build_vec_env, evaluate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--n-steps", type=int, default=512, help="Rollout length per environment.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--init-model", type=str, default=None, help="Imitation model (.zip) to start from.")
    parser.add_argument("--eval-frequency-steps", type=int, default=50_000)
    parser.add_argument("--evaluation-episodes", type=int, default=50)
    parser.add_argument("--evaluation-seed-start", type=int, default=10_000)
    parser.add_argument("--action-mode", choices=["type", "rank", "drank"], default="type",
                        help="type: choose a sensor type; rank: choose among the Whittle-index ranking (0 = Whittle).")
    parser.add_argument("--lookahead-slots", type=int, default=0, help="Must match the --init-model, if any (4 recommended).")
    parser.add_argument(
        "--freshness-thresholds",
        type=str,
        default=None,
        help="Optional comma-separated tau_max per sensor type (e.g. 5,5,15,10,30,5,30,30). "
             "Use the same value for dataset building, training, evaluation and the benchmark.",
    )
    parser.add_argument("--deadline-features", action="store_true",
                        help="Add per-type deadline features to the observation (must match between dataset, training and evaluation).")
    parser.add_argument("--output-dir", type=str, required=True)
    args = parser.parse_args()

    from sb3_contrib import MaskablePPO

    output_dir = Path(args.output_dir)
    (output_dir / "models").mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics").mkdir(parents=True, exist_ok=True)
    vec_env = build_vec_env(args.n_envs, args.seed, args.action_mode, args.lookahead_slots, args.freshness_thresholds,
                            args.deadline_features)
    model = build_model(
        vec_env, seed=args.seed, learning_rate=args.learning_rate, n_steps=args.n_steps,
        batch_size=args.batch_size, n_epochs=args.n_epochs, gamma=args.gamma,
        clip_range=args.clip_range, ent_coef=args.ent_coef,
    )
    if args.init_model:
        model.policy.load_state_dict(MaskablePPO.load(args.init_model, device="cpu").policy.state_dict())
        print(f"Initialized policy and value network from {args.init_model}", flush=True)

    history_path = output_dir / "metrics" / "history.csv"
    best_score = float("inf")
    started = time.time()
    trained = 0
    rows = []

    def evaluate_and_log(step_count: int) -> None:
        nonlocal best_score
        metrics = evaluate(model, args.evaluation_seed_start, args.evaluation_episodes, args.action_mode, args.freshness_thresholds)
        score = metrics["penalized_score_float"]
        improved = score < best_score - 1.0e-9
        if improved:
            best_score = score
            model.save(str(output_dir / "models" / "best_maskppo"))
        model.save(str(output_dir / "models" / "latest_maskppo"))
        row = {
            "timesteps": step_count,
            "average_weighted_aoi": metrics["average_weighted_aoi_float"],
            "freshness_violations_per_episode": metrics["freshness_violation_count_integer"],
            "terminal_cpu_violation_share": metrics["terminal_cpu_violation_count_integer"],
            "penalized_score": score,
            "best_penalized_score": best_score,
            "elapsed_seconds": round(time.time() - started, 1),
        }
        rows.append(row)
        with history_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        print(
            f"[{step_count:>9,} steps] AoI {row['average_weighted_aoi']:.3f}  "
            f"violations {row['freshness_violations_per_episode']:.2f}/ep  "
            f"CPU-left {row['terminal_cpu_violation_share']:.0%}  score {score:.3f}"
            f"{'  <- best' if improved else ''}  ({row['elapsed_seconds']:.0f}s)",
            flush=True,
        )

    evaluate_and_log(0)  # starting point: the imitation policy, or a random one
    while trained < args.timesteps:
        chunk = min(args.eval_frequency_steps, args.timesteps - trained)
        model.learn(total_timesteps=chunk, reset_num_timesteps=False)
        trained += chunk
        evaluate_and_log(trained)
    print(f"Done. Best model: {output_dir / 'models' / 'best_maskppo.zip'} (penalized score {best_score:.3f})", flush=True)
    vec_env.close()


if __name__ == "__main__":
    main()
