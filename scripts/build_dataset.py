"""Label training states with the MPC teacher.

Runs MPC-labelled episodes and saves, for every visited state, the observation, the action mask
and the sensor type MPC refreshes.  The labelled action is executed, through the type's best
provider, so the states are those the learned scheduler meets when it imitates MPC.

Example:
  python scripts/build_dataset.py --episodes 50 --workers 8 --output results/datasets/default.npz
  python scripts/build_dataset.py --setting sensors_per_vehicle=2 --output results/datasets/sensors_per_vehicle_2.npz
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leader_dt.config import SimulationConfig, with_setting  # noqa: E402
from leader_dt.environment import SchedulingEnv  # noqa: E402
from leader_dt.policies import Mpc  # noqa: E402


def collect_episode(task: tuple) -> dict[str, np.ndarray]:
    seed, setting, window = task
    environment = SchedulingEnv(with_setting(SimulationConfig(), setting))
    teacher = Mpc(window_slots=window)
    observation, _ = environment.reset(seed=seed)
    observations, masks, actions = [], [], []
    done = False
    while not done:
        action = environment.request_to_action(teacher.select_action(environment))
        observations.append(observation)
        masks.append(environment.action_masks())
        actions.append(action)
        observation, _, done, _, _ = environment.step(action)
    return {
        "observations": np.asarray(observations, dtype=np.float32),
        "masks": np.asarray(masks, dtype=bool),
        "actions": np.asarray(actions, dtype=np.int64),
        "seeds": np.full(len(actions), seed, dtype=np.int64),
        "weighted_aoi": np.full(len(actions), environment.metrics()["weighted_aoi"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--setting", default="", help='e.g. "sample_probability=0.2" or "sensors_per_vehicle=6"')
    parser.add_argument("--seed-start", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--mpc-window", type=int, default=8)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    tasks = [(seed, args.setting, args.mpc_window) for seed in range(args.seed_start, args.seed_start + args.episodes)]
    started = time.time()
    episodes = []

    def progress(count):
        if count % 10 == 0 or count == len(tasks):
            print(f"{count}/{len(tasks)} episodes, {time.time() - started:.0f} s", flush=True)

    if args.workers > 1:
        from multiprocessing import Pool
        with Pool(args.workers) as pool:
            for count, episode in enumerate(pool.imap_unordered(collect_episode, tasks), start=1):
                episodes.append(episode)
                progress(count)
    else:
        for count, task in enumerate(tasks, start=1):
            episodes.append(collect_episode(task))
            progress(count)

    dataset = {key: np.concatenate([episode[key] for episode in episodes]) for key in episodes[0]}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, setting=np.array(args.setting), **dataset)
    aoi = np.array([episode["weighted_aoi"][0] for episode in episodes])
    print(f"Saved {len(dataset['actions'])} labelled states from {len(episodes)} episodes to {output} "
          f"(MPC weighted AoI {aoi.mean():.3f} +/- {aoi.std():.3f})", flush=True)


if __name__ == "__main__":
    main()
