"""Train one learned scheduler per value of a swept parameter (MPC labels, then behaviour cloning).

Models are saved as <models-dir>/<parameter>_<value>.zip, the names run_sweep.py loads.
Finished datasets and models are skipped, so the script can be stopped and restarted.

Example:
  python scripts/train_models.py --parameter sensors_per_vehicle --values 2,6,8 --workers 8
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent


def run(command: list[str]) -> None:
    print("  >", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parameter", required=True, help="sample_probability, sensors_per_vehicle or vehicle_speed")
    parser.add_argument("--values", required=True, help="Comma-separated values, e.g. 2,6,8")
    parser.add_argument("--episodes", type=int, default=50, help="MPC-labelled training episodes per value.")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--models-dir", default="results/models")
    parser.add_argument("--datasets-dir", default="results/datasets")
    args = parser.parse_args()

    models_dir, datasets_dir = Path(args.models_dir), Path(args.datasets_dir)
    for raw in args.values.split(","):
        value = f"{float(raw):g}"
        setting = f"{args.parameter}={value}"
        model = models_dir / f"{args.parameter}_{value}.zip"
        dataset = datasets_dir / f"{args.parameter}_{value}.npz"
        if model.exists():
            print(f"[{setting}] {model} exists, skipped", flush=True)
            continue
        started = time.time()
        print(f"[{setting}]", flush=True)
        if not dataset.exists():
            run([sys.executable, str(SCRIPTS / "build_dataset.py"), "--setting", setting, "--episodes", str(args.episodes),
                 "--workers", str(args.workers), "--output", str(dataset)])
        run([sys.executable, str(SCRIPTS / "train_scheduler.py"), "--datasets", str(dataset), "--setting", setting,
             "--epochs", str(args.epochs), "--seed", str(args.seed), "--output", str(model)])
        print(f"[{setting}] done in {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
