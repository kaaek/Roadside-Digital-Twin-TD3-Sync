"""Build an imitation-learning dataset of (observation, action mask, teacher action, return).

The teacher labels every visited state with the sensor type it would refresh:
- ``mpc``      rolling-horizon MILP with expected future data (recommended: uses
               only information the leader has, so its choices are learnable);
- ``whittle``  the Whittle-type index rule (fast, weaker);
- ``milp``     the offline optimum (uses future data, so its labels can look
               inconsistent from the observation; useful for comparison only).

DAgger: pass ``--learner-model`` (a MaskablePPO .zip) and ``--learner-share`` to let
the learner choose the executed action in that share of slots while the teacher
still labels every state.  This fixes the states plain imitation never visits.

Example (PowerShell, one line):
  python scripts/build_imitation_dataset.py --teacher mpc --seed-start 1 --episodes 300 --workers 8 --output results/imitation/mpc_round0.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from leader_dt.config import SimulationConfig, with_freshness_thresholds  # noqa: E402
from leader_dt.simulator.type_environment import SensorTypeSchedulingEnv  # noqa: E402

DISCOUNT_FACTOR = 0.99


def _build_teacher(name: str, mpc_window: int):
    if name == "mpc":
        from leader_dt.optimization.milp_policies import MpcPolicy
        return MpcPolicy(window_slots=mpc_window)
    if name == "whittle":
        from leader_dt.baselines.index_policy import WhittleIndexPolicy
        return WhittleIndexPolicy()
    if name == "milp":
        from leader_dt.optimization.milp_policies import MilpOraclePolicy
        return MilpOraclePolicy()
    raise ValueError(f"Unknown teacher {name!r}")


def collect_episode(arguments: tuple) -> dict[str, np.ndarray]:
    seed, teacher_name, mpc_window, learner_model_path, learner_share, action_mode, lookahead_slots, thresholds, deadline_features = arguments
    environment = SensorTypeSchedulingEnv(
        with_freshness_thresholds(SimulationConfig(), thresholds), action_mode=action_mode, lookahead_slots=lookahead_slots,
        deadline_features=deadline_features,
    )
    teacher = _build_teacher(teacher_name, mpc_window)
    learner = None
    if learner_model_path:
        from sb3_contrib import MaskablePPO
        from leader_dt.rl.wrappers import MaskablePpoPolicyWrapper
        learner = MaskablePpoPolicyWrapper(MaskablePPO.load(learner_model_path, device="cpu"), action_mode=action_mode)
    random_generator = np.random.default_rng(seed + 7919)
    observation, _ = environment.reset(seed=seed)
    observations, masks, actions, rewards = [], [], [], []
    done = False
    while not done:
        mask = environment.action_masks()
        teacher_action = environment.request_to_action(teacher.select_action(environment), action_mode)
        executed_action = teacher_action
        if learner is not None and random_generator.random() < learner_share:
            executed_action = environment.request_to_action(learner.select_action(environment), action_mode)
        observations.append(observation)
        masks.append(mask)
        actions.append(teacher_action)
        observation, reward, done, _, info = environment.step(int(executed_action))
        rewards.append(reward)
    returns = np.zeros(len(rewards))
    running = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        running = rewards[index] + DISCOUNT_FACTOR * running
        returns[index] = running
    return {
        "observations": np.asarray(observations, dtype=np.float32),
        "masks": np.asarray(masks, dtype=bool),
        "actions": np.asarray(actions, dtype=np.int64),
        "returns": returns.astype(np.float32),
        "seeds": np.full(len(actions), seed, dtype=np.int64),
        "episode_weighted_aoi": np.full(len(actions), np.mean(environment.episode_record.to_metric_dictionary()["average_weighted_aoi_float"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", choices=["mpc", "whittle", "milp"], default="mpc")
    parser.add_argument("--mpc-window", type=int, default=8)
    parser.add_argument("--seed-start", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--learner-model", type=str, default=None, help="MaskablePPO .zip for DAgger rounds.")
    parser.add_argument("--learner-share", type=float, default=0.5, help="Share of slots where the learner acts (DAgger).")
    parser.add_argument("--action-mode", choices=["type", "rank", "drank"], default="type")
    parser.add_argument("--lookahead-slots", type=int, default=0, help="Forecast features for the next L slots (4 recommended).")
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

    tasks = [
        (seed, args.teacher, args.mpc_window, args.learner_model, args.learner_share, args.action_mode, args.lookahead_slots,
         args.freshness_thresholds, args.deadline_features)
        for seed in range(args.seed_start, args.seed_start + args.episodes)
    ]
    started = time.time()
    episodes = []
    if args.workers > 1:
        from multiprocessing import Pool
        with Pool(args.workers) as pool:
            for index, episode in enumerate(pool.imap_unordered(collect_episode, tasks), start=1):
                episodes.append(episode)
                if index % 10 == 0 or index == len(tasks):
                    print(f"{index}/{len(tasks)} episodes, {time.time() - started:.0f}s", flush=True)
    else:
        for index, task in enumerate(tasks, start=1):
            episodes.append(collect_episode(task))
            if index % 10 == 0 or index == len(tasks):
                print(f"{index}/{len(tasks)} episodes, {time.time() - started:.0f}s", flush=True)

    dataset = {key: np.concatenate([episode[key] for episode in episodes]) for key in episodes[0]}
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, action_mode=np.array(args.action_mode),
                        freshness_thresholds=np.array(args.freshness_thresholds or ""),
                        deadline_features=np.array(bool(args.deadline_features)), **dataset)
    episode_aoi = np.array([episode["episode_weighted_aoi"][0] for episode in episodes])
    print(
        f"Saved {len(dataset['actions'])} labelled states from {len(episodes)} episodes to {output_path}. "
        f"Executed-policy weighted AoI: {episode_aoi.mean():.3f} +/- {episode_aoi.std():.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
