"""Figures from the CSV files of run_sweep.py and train_scheduler.py.

Results figure (three panels with one legend: (a) convergence of the learned scheduler with the
MILP optimum, (b) AoI versus the sample generation probability, (c) AoI versus the number of
sensors per vehicle):
  python scripts/plot_figures.py --results results/convergence.csv results/fig_probability.csv \
      results/fig_sensors.csv --output results/fig_results.png

One sweep:
  python scripts/plot_figures.py --sweep results/fig_sensors.csv --output results/fig_sensors.png

MILP scenarios that stopped at the time limit more than 1% from optimal are left out.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leader_dt.policies import LEGACY_NAMES  # noqa: E402

STYLE = {  # policy: (label, color, marker, line style), in legend order
    "milp": ("MILP", "black", "*", "-"),
    "learned_scheduler": ("Learned scheduler", "#1b9e77", "o", "-"),
    "mpc": ("MPC", "#7570b3", "^", "--"),
    "max_aoi_greedy": ("Max-AoI greedy", "#2c6fbb", "s", "-."),
    "proximity_greedy": ("Proximity greedy", "#c0392b", "D", ":"),
}
X_LABEL = {
    "sample_probability": "Sample generation probability $p$",
    "sensors_per_vehicle": "Number of sensors per vehicle",
    "vehicle_speed": "Mean vehicle speed (m/s)",
}
Y_LABEL = "Average Sum AoI"
MAX_MILP_GAP = 0.01


def read(path, policies=None) -> list[dict]:
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if "policy" in row:
            row["policy"] = LEGACY_NAMES.get(row["policy"], row["policy"])
    if policies is not None and rows and "policy" in rows[0]:
        rows = [r for r in rows if r["policy"] in policies]
    return rows


def drop_unsolved_milp(rows: list[dict]) -> list[dict]:
    """Leave out MILP scenarios that stopped at the time limit more than MAX_MILP_GAP from optimal."""
    kept = [r for r in rows if not (r["policy"] == "milp" and r.get("milp_gap") and float(r["milp_gap"]) > MAX_MILP_GAP)]
    total = sum(r["policy"] == "milp" for r in rows)
    if total:
        print(f"MILP: {sum(r['policy'] == 'milp' for r in kept)} of {total} scenarios within "
              f"{100 * MAX_MILP_GAP:.0f}% of optimal")
    return kept


def mean_ci(values) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    half = 1.96 * values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0
    return float(values.mean()), float(half)


def draw_sweep(ax, rows: list[dict], marker_size: float = 4, cap_size: float = 2.5) -> None:
    for policy, (label, color, marker, line) in STYLE.items():
        values = sorted({float(r["value"]) for r in rows if r["policy"] == policy})
        if not values:
            continue
        stats = [mean_ci([r["weighted_aoi"] for r in rows if r["policy"] == policy and float(r["value"]) == v]) for v in values]
        counts = [sum(r["policy"] == policy and float(r["value"]) == v for r in rows) for v in values]
        print(f"  {label:18s} " + "  ".join(f"{v:g}: {m:.3f} (n={n})" for v, (m, _), n in zip(values, stats, counts)))
        ax.errorbar(values, [m for m, _ in stats], yerr=[h for _, h in stats], color=color, marker=marker,
                    linestyle=line, capsize=cap_size, markersize=marker_size, label=label)


def save(fig, output: str) -> None:
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    fig.savefig(Path(output).with_suffix(".pdf"))
    print("Saved", output)


def plot_results(curve, probability, sensors, reference_p: float, output: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    probability, sensors = drop_unsolved_milp(probability), drop_unsolved_milp(sensors)
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 2.9))

    ax = axes[0]
    points = [(int(r["epoch"]), float(r["weighted_aoi"])) for r in curve if int(r["epoch"]) >= 1]
    untrained = [float(r["weighted_aoi"]) for r in curve if int(r["epoch"]) == 0]
    if untrained:
        print(f"Untrained network (epoch 0): weighted AoI {untrained[0]:.3f}")
    ax.plot([e for e, _ in points], [a for _, a in points], color=STYLE["learned_scheduler"][1], linewidth=1.2)
    milp = [float(r["weighted_aoi"]) for r in probability
            if r["policy"] == "milp" and abs(float(r["value"]) - reference_p) < 1e-9]
    if milp:
        ax.axhline(np.mean(milp), color=STYLE["milp"][1], linestyle="-", linewidth=1.5)
    ax.set_xlim(left=1)
    ax.set_xticks([1] + list(range(50, max(e for e, _ in points) + 1, 50)))
    ax.set_xlabel("Training epoch\n(a)")

    print("Versus p:")
    draw_sweep(axes[1], probability)
    axes[1].set_xlabel(X_LABEL["sample_probability"] + "\n(b)")
    print("Versus sensors per vehicle:")
    draw_sweep(axes[2], sensors)
    axes[2].set_xlabel(X_LABEL["sensors_per_vehicle"] + "\n(c)")
    sensor_values = sorted({float(r["value"]) for r in sensors})
    if sensor_values:
        axes[2].set_xticks(list(range(int(min(sensor_values)), int(max(sensor_values)) + 1)))
    for ax in axes:
        ax.set_ylabel(Y_LABEL)
        ax.grid(alpha=0.3)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, output)


def plot_sweep(rows: list[dict], output: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = drop_unsolved_milp(rows)
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    draw_sweep(ax, rows, marker_size=6, cap_size=3)
    parameter = rows[0]["parameter"]
    ax.set_xlabel(X_LABEL.get(parameter, parameter))
    ax.set_ylabel(Y_LABEL)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", nargs=3, metavar=("CURVE", "PROBABILITY", "SENSORS"))
    parser.add_argument("--sweep")
    parser.add_argument("--reference-p", type=float, default=0.3,
                        help="Value of p of the convergence run, for the MILP line of panel (a).")
    parser.add_argument("--policies", default="milp,learned_scheduler,max_aoi_greedy,proximity_greedy",
                        help="Comma-separated policies to draw.")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    policies = {p.strip() for p in args.policies.split(",") if p.strip()}
    if args.results:
        curve, probability, sensors = args.results
        plot_results(read(curve), read(probability, policies), read(sensors, policies), args.reference_p, args.output)
    elif args.sweep:
        plot_sweep(read(args.sweep, policies), args.output)
    else:
        raise SystemExit("Pass --results or --sweep.")


if __name__ == "__main__":
    main()
