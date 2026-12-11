"""Train the learned scheduler by behaviour cloning of MPC.

The loss is the cross-entropy of MPC's choice under the masked policy.  10% of the episodes are
held out to measure the agreement with MPC.  With --curve-output, the policy is also evaluated on
the test scenarios before training and after every --curve-every epochs (the convergence curve).

Example:
  python scripts/train_scheduler.py --datasets results/datasets/default.npz \
      --curve-output results/convergence.csv --output results/models/default.zip
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leader_dt.config import SimulationConfig, with_setting  # noqa: E402
from leader_dt.environment import SchedulingEnv  # noqa: E402
from leader_dt.evaluation import evaluate  # noqa: E402
from leader_dt.policies.learned import LearnedScheduler, build_network  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", required=True, help="Comma-separated .npz files from build_dataset.py")
    parser.add_argument("--setting", default="", help="The setting the datasets were built with.")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--validation-share", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--evaluation-seed-start", type=int, default=50000)
    parser.add_argument("--evaluation-episodes", type=int, default=50)
    parser.add_argument("--curve-output", default=None, help="CSV of the test AoI after each evaluated epoch.")
    parser.add_argument("--curve-every", type=int, default=1)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    import torch

    parts = [np.load(path.strip()) for path in args.datasets.split(",") if path.strip()]
    config = with_setting(SimulationConfig(), args.setting)
    for part, path in zip(parts, args.datasets.split(",")):
        if "setting" in part and with_setting(SimulationConfig(), str(part["setting"])) != config:
            raise SystemExit(f"{path.strip()} was built with --setting '{part['setting']}'; pass the same setting.")
    observations = np.concatenate([part["observations"] for part in parts]).astype(np.float32)
    masks = np.concatenate([part["masks"] for part in parts]).astype(bool)
    actions = np.concatenate([part["actions"] for part in parts]).astype(np.int64)
    seeds = np.concatenate([part["seeds"] for part in parts])

    # Hold out whole episodes, so validation states come from unseen scenarios.
    rng = np.random.default_rng(args.seed)
    episodes = np.unique(seeds)
    held_out = rng.choice(episodes, size=max(1, int(len(episodes) * args.validation_share)), replace=False)
    validation = np.isin(seeds, held_out)
    train_index, validation_index = np.flatnonzero(~validation), np.flatnonzero(validation)
    print(f"{len(actions)} states ({len(train_index)} train / {len(validation_index)} validation) "
          f"from {len(episodes)} episodes", flush=True)

    test_seeds = range(args.evaluation_seed_start, args.evaluation_seed_start + args.evaluation_episodes)
    torch.manual_seed(args.seed)
    model = build_network(SchedulingEnv(config), seed=args.seed)
    if model.observation_space.shape[0] != observations.shape[1]:
        raise SystemExit(f"The dataset has {observations.shape[1]} inputs per state; the environment has "
                         f"{model.observation_space.shape[0]}.")
    policy = model.policy
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.learning_rate)

    def run_epoch(index, train):
        """Mean loss and agreement with MPC over ``index``; one optimizer step per mini-batch if ``train``."""
        policy.set_training_mode(train)
        order = rng.permutation(index) if train else index
        total_loss = correct = count = 0.0
        for start in range(0, len(order), args.batch_size):
            batch = order[start:start + args.batch_size]
            obs = torch.as_tensor(observations[batch])
            act = torch.as_tensor(actions[batch])
            with torch.set_grad_enabled(train):
                _, log_prob, _ = policy.evaluate_actions(obs, act, action_masks=masks[batch])
                loss = -log_prob.mean()
                if train:
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    optimizer.step()
                predicted = policy.get_distribution(obs, action_masks=masks[batch]).distribution.probs.argmax(dim=1)
            total_loss += loss.item() * len(batch)
            correct += float((predicted == act).sum())
            count += len(batch)
        return total_loss / max(count, 1), correct / max(count, 1)

    curve = []

    def record(epoch, agreement, train_loss=float("nan"), validation_loss=float("nan")):
        metrics = evaluate(LearnedScheduler(model), config, test_seeds)
        curve.append({"epoch": epoch, "weighted_aoi": metrics["weighted_aoi"],
                      "freshness_violations": metrics["freshness_violations"], "teacher_agreement": agreement,
                      "train_loss": train_loss, "validation_loss": validation_loss})
        print(f"  epoch {epoch:3d}: test weighted AoI {metrics['weighted_aoi']:.3f}", flush=True)

    if args.curve_output:
        validation_loss, agreement = run_epoch(validation_index, False)
        record(0, agreement, validation_loss=validation_loss)
    for epoch in range(1, args.epochs + 1):
        train_loss, train_agreement = run_epoch(train_index, True)
        validation_loss, agreement = run_epoch(validation_index, False)
        print(f"epoch {epoch:3d}: loss {train_loss:.4f} / {validation_loss:.4f}, "
              f"agreement with MPC {train_agreement:.1%} / {agreement:.1%} (train / validation)", flush=True)
        if args.curve_output and (epoch % max(args.curve_every, 1) == 0 or epoch == args.epochs):
            record(epoch, agreement, train_loss, validation_loss)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output))
    if args.curve_output:
        path = Path(args.curve_output)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(curve[0]))
            writer.writeheader()
            writer.writerows(curve)
        print(f"Saved the convergence curve to {path}", flush=True)
    metrics = evaluate(LearnedScheduler(model), config, test_seeds)
    print(f"Saved {output}. Test scenarios: weighted AoI {metrics['weighted_aoi']:.3f}, "
          f"maximum-AoI violations {metrics['freshness_violations']:.2f} per episode", flush=True)


if __name__ == "__main__":
    main()
