"""Evaluate scheduling policies on the test scenarios while one parameter is varied.

Each (value, policy, scenario) episode is one row of the output CSV.  Runs are parallel and
resumable: rows already in the CSV are skipped, so the script can be stopped and restarted, or a
policy added later.

Policies (comma-separated --policies):
  max_aoi_greedy    Max-AoI greedy
  proximity_greedy  Proximity greedy
  learned_scheduler Learned scheduler; one model per value, see --model
  mpc               Model predictive control (the learned scheduler's teacher)
  milp              Offline MILP optimum (minutes per scenario; see --milp-time-limit, --milp-candidates)

Example:
  python scripts/run_sweep.py --parameter sample_probability --values 0.1,0.2,0.3,0.4,0.5 \
      --policies max_aoi_greedy,proximity_greedy,learned_scheduler --output results/probability.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leader_dt.config import SETTINGS  # noqa: E402
from leader_dt.policies import LEGACY_NAMES, POLICIES  # noqa: E402

COLUMNS = ["parameter", "value", "policy", "seed", "weighted_aoi", "freshness_violations",
           "terminal_cpu_violations", "seconds", "milp_gap", "milp_status"]
_WORKER: dict = {}


def make_policy(name: str, options: dict, parameter: str, value: float):
    from leader_dt.policies import MaxAoiGreedy, Mpc, OfflineMilp, ProximityGreedy
    if name == "max_aoi_greedy":
        return MaxAoiGreedy()
    if name == "proximity_greedy":
        return ProximityGreedy()
    if name == "mpc":
        return Mpc(window_slots=options["mpc_window"])
    if name == "milp":
        return OfflineMilp(time_limit_seconds=options["milp_time_limit"], max_candidates=options["milp_candidates"] or None)
    if name == "learned_scheduler":
        from leader_dt.policies.learned import LearnedScheduler
        path = options["model"].format(parameter=parameter, value=f"{value:g}")
        if not Path(path).exists():
            raise SystemExit(f"Model {path} not found (train it with scripts/train_models.py).")
        return LearnedScheduler.load(path)
    raise SystemExit(f"Unknown policy {name!r}; use one of {', '.join(POLICIES)}.")


def init_worker(options: dict) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _WORKER["options"] = options
    _WORKER["policies"] = {}


def run_task(task: tuple) -> dict:
    from leader_dt.config import SimulationConfig, with_setting
    from leader_dt.evaluation import run_episode
    parameter, value, name, seed = task
    options = _WORKER["options"]
    key = (name, value)
    if key not in _WORKER["policies"]:
        _WORKER["policies"][key] = make_policy(name, options, parameter, value)
    policy = _WORKER["policies"][key]
    config = with_setting(with_setting(SimulationConfig(), options["base_setting"]), f"{parameter}={value:g}")
    started = time.perf_counter()
    metrics = run_episode(policy, config, seed)
    solution = getattr(policy, "last_solution", None)
    return {
        "parameter": parameter, "value": value, "policy": name, "seed": seed,
        "weighted_aoi": f"{metrics['weighted_aoi']:.6f}",
        "freshness_violations": metrics["freshness_violations"],
        "terminal_cpu_violations": metrics["terminal_cpu_violations"],
        "seconds": f"{time.perf_counter() - started:.2f}",
        "milp_gap": "" if solution is None or solution.mip_gap is None else f"{solution.mip_gap:.6f}",
        "milp_status": "" if solution is None else solution.status,
    }


def summarize(rows: list[dict], parameter: str) -> None:
    groups: dict = {}
    for row in rows:
        if row["parameter"] == parameter:
            groups.setdefault((float(row["value"]), LEGACY_NAMES.get(row["policy"], row["policy"])), []).append(row)
    print(f"\n{parameter:>20} {'policy':>17} {'n':>4} {'weighted AoI':>16} {'violations/ep':>14} {'max MILP gap':>13}")
    for (value, policy), group in sorted(groups.items()):
        aoi = np.array([float(r["weighted_aoi"]) for r in group])
        violations = np.mean([float(r["freshness_violations"]) for r in group])
        gaps = [float(r["milp_gap"]) for r in group if r.get("milp_gap")]
        half_width = 1.96 * aoi.std(ddof=1) / np.sqrt(len(aoi)) if len(aoi) > 1 else float("nan")
        gap_text = f"{100 * max(gaps):.2f}%" if gaps else ""
        print(f"{value:>20g} {policy:>17} {len(group):>4} {aoi.mean():>8.3f} ±{half_width:.3f} {violations:>14.2f} {gap_text:>13}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parameter", choices=sorted(SETTINGS), required=True)
    parser.add_argument("--values", required=True, help="Comma-separated values, e.g. 2,4,6,8")
    parser.add_argument("--policies", default="max_aoi_greedy,proximity_greedy")
    parser.add_argument("--scenarios", type=int, default=50)
    parser.add_argument("--seed-start", type=int, default=50000, help="Test scenarios (never used in training).")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--base-setting", default="", help='Setting applied at every point, e.g. "sample_probability=0.2".')
    parser.add_argument("--model", default="results/models/{parameter}_{value}.zip",
                        help="Learned model; {parameter} and {value} select one model per value.")
    parser.add_argument("--mpc-window", type=int, default=8)
    parser.add_argument("--milp-time-limit", type=float, default=900.0, help="Seconds per scenario.")
    parser.add_argument("--milp-candidates", type=int, default=3,
                        help="Uploads kept per slot and sensor type (0 = all: the full model, much slower).")
    parser.add_argument("--output", required=True, help="CSV file (appended to; finished rows are skipped).")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    if output.exists():
        with output.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
    if args.summary_only:
        summarize(rows, args.parameter)
        return
    done = {(r["parameter"], float(r["value"]), LEGACY_NAMES.get(r["policy"], r["policy"]), int(r["seed"])) for r in rows}
    values = [float(v) for v in args.values.split(",")]
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    for name in policies:
        if name not in POLICIES:
            raise SystemExit(f"Unknown policy {name!r}; use one of {', '.join(POLICIES)}.")
    tasks = [(args.parameter, v, p, s) for p in policies for v in values
             for s in range(args.seed_start, args.seed_start + args.scenarios) if (args.parameter, v, p, s) not in done]
    print(f"{len(tasks)} episodes to run ({len(done)} already in {output}).", flush=True)
    options = {"model": args.model, "mpc_window": args.mpc_window, "milp_time_limit": args.milp_time_limit,
               "milp_candidates": args.milp_candidates, "base_setting": args.base_setting}
    write_header = not output.exists() or output.stat().st_size == 0
    with output.open("a", newline="") as handle, Pool(args.workers, init_worker, (options,)) as pool:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        if write_header:
            writer.writeheader()
        for count, row in enumerate(pool.imap_unordered(run_task, tasks), 1):
            writer.writerow(row)
            handle.flush()
            rows.append(row)
            if count % 25 == 0 or count == len(tasks):
                print(f"  {count}/{len(tasks)} done", flush=True)
    summarize(rows, args.parameter)


if __name__ == "__main__":
    main()
