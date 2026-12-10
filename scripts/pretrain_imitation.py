"""Pre-train the MaskablePPO policy by imitating a teacher (behaviour cloning).

Loss = cross-entropy of the teacher's sensor-type choice under the masked policy
+ value_coefficient * MSE between the value head and the discounted returns, so
PPO fine-tuning starts with both a good policy and a calibrated critic.
Several dataset files (e.g. DAgger rounds) can be passed, comma-separated.

Example (PowerShell, one line):
  python scripts/pretrain_imitation.py --datasets results/imitation/mpc_round0.npz --epochs 30 --output results/imitation/bc_round0.zip
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from maskable_common import build_model, build_vec_env, evaluate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", type=str, required=True, help="Comma-separated .npz files from build_imitation_dataset.py")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--value-coefficient", type=float, default=0.5)
    parser.add_argument("--validation-share", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--evaluation-episodes", type=int, default=30)
    parser.add_argument("--evaluation-seed-start", type=int, default=10_000)
    parser.add_argument("--action-mode", choices=["type", "rank", "drank"], default="type", help="Must match the dataset.")
    parser.add_argument("--lookahead-slots", type=int, default=0, help="Must match the dataset.")
    parser.add_argument(
        "--freshness-thresholds",
        type=str,
        default=None,
        help="Optional comma-separated tau_max per sensor type (e.g. 5,5,15,10,30,5,30,30). "
             "Use the same value for dataset building, training, evaluation and the benchmark.",
    )
    parser.add_argument("--deadline-features", action="store_true",
                        help="Add per-type deadline features to the observation (must match between dataset, training and evaluation).")
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    import torch

    parts = [np.load(path.strip()) for path in args.datasets.split(",") if path.strip()]
    observations = np.concatenate([part["observations"] for part in parts]).astype(np.float32)
    masks = np.concatenate([part["masks"] for part in parts]).astype(bool)
    actions = np.concatenate([part["actions"] for part in parts]).astype(np.int64)
    returns = np.concatenate([part["returns"] for part in parts]).astype(np.float32)
    seeds = np.concatenate([part["seeds"] for part in parts])
    for part in parts:
        if "freshness_thresholds" in part and str(part["freshness_thresholds"]) != (args.freshness_thresholds or ""):
            raise SystemExit(f"Dataset was built with --freshness-thresholds '{part['freshness_thresholds']}'; pass the same value here.")
        dataset_deadline = bool(part["deadline_features"]) if "deadline_features" in part else False
        if dataset_deadline != bool(args.deadline_features):
            raise SystemExit("Dataset and --deadline-features do not match.")
        if "action_mode" in part and str(part["action_mode"]) != args.action_mode:
            raise SystemExit(f"Dataset action mode {part['action_mode']} does not match --action-mode {args.action_mode}.")
    # Split by episode so validation states come from unseen scenarios.
    unique_seeds = np.unique(seeds)
    random_generator = np.random.default_rng(args.seed)
    validation_seeds = random_generator.choice(unique_seeds, size=max(1, int(len(unique_seeds) * args.validation_share)), replace=False)
    validation = np.isin(seeds, validation_seeds)
    print(f"{len(actions)} states ({(~validation).sum()} train / {validation.sum()} validation) from {len(unique_seeds)} episodes")

    torch.manual_seed(args.seed)
    vec_env = build_vec_env(1, args.seed, args.action_mode, args.lookahead_slots, args.freshness_thresholds, args.deadline_features)
    if vec_env.observation_space.shape[0] != observations.shape[1]:
        raise SystemExit(
            f"Dataset observations have {observations.shape[1]} values but the environment has "
            f"{vec_env.observation_space.shape[0]}: check --lookahead-slots."
        )
    model = build_model(vec_env, seed=args.seed)
    policy = model.policy
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.learning_rate)

    def batches(index_array, shuffle):
        order = random_generator.permutation(index_array) if shuffle else index_array
        for start in range(0, len(order), args.batch_size):
            yield order[start:start + args.batch_size]

    def run_epoch(index_array, train):
        policy.set_training_mode(train)
        total_loss = correct = count = 0.0
        for batch in batches(index_array, shuffle=train):
            obs = torch.as_tensor(observations[batch], device=policy.device)
            act = torch.as_tensor(actions[batch], device=policy.device)
            ret = torch.as_tensor(returns[batch], device=policy.device)
            with torch.set_grad_enabled(train):
                values, log_prob, _ = policy.evaluate_actions(obs, act, action_masks=masks[batch])
                loss = -log_prob.mean() + args.value_coefficient * torch.nn.functional.mse_loss(values.flatten(), ret)
                if train:
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    optimizer.step()
                distribution = policy.get_distribution(obs, action_masks=masks[batch])
                predicted = distribution.distribution.probs.argmax(dim=1)
            total_loss += loss.item() * len(batch)
            correct += float((predicted == act).sum())
            count += len(batch)
        return total_loss / max(count, 1), correct / max(count, 1)

    train_index = np.flatnonzero(~validation)
    validation_index = np.flatnonzero(validation)
    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(train_index, True)
        validation_loss, validation_accuracy = run_epoch(validation_index, False)
        print(
            f"epoch {epoch:3d}: loss {train_loss:.4f} / {validation_loss:.4f}, "
            f"teacher agreement {train_accuracy:.1%} / {validation_accuracy:.1%} (train / validation)",
            flush=True,
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output_path))
    metrics = evaluate(model, args.evaluation_seed_start, args.evaluation_episodes, args.action_mode, args.freshness_thresholds)
    print(
        f"Saved {output_path}. Evaluation on {args.evaluation_episodes} held-out seeds: "
        f"weighted AoI {metrics['average_weighted_aoi_float']:.3f}, "
        f"freshness violations {metrics['freshness_violation_count_integer']:.2f}/episode, "
        f"terminal CPU violations {metrics['terminal_cpu_violation_count_integer']:.2f}",
        flush=True,
    )
    vec_env.close()


if __name__ == "__main__":
    main()
