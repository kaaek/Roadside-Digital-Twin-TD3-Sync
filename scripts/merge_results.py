"""Combine sweep CSV files.

merge       Concatenate sweep CSVs into one (the first copy of a duplicate row is kept).
copy-point  Copy the rows of one sweep point into another sweep file.  Two points can describe
            the same configuration: sample_probability = 0.3 is also sensors_per_vehicle = 4,
            so its MILP rows can be reused instead of solved again.

Examples:
  python scripts/merge_results.py merge results/probability.csv results/probability_milp.csv --output results/fig_probability.csv
  python scripts/merge_results.py copy-point --source results/probability_milp.csv --from sample_probability=0.3 \
      --target results/sensors_milp.csv --to sensors_per_vehicle=4
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def key(row: dict) -> tuple:
    return row["parameter"], float(row["value"]), row["policy"], int(row["seed"])


def merge(args) -> None:
    seen, rows, fields = set(), [], None
    for path in args.inputs:
        for row in read(path):
            fields = fields or list(row)
            if key(row) not in seen:
                seen.add(key(row))
                rows.append(row)
    if not rows:
        print("merge: no rows")
        return
    with open(args.output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"merge: {len(rows)} rows -> {args.output}")


def copy_point(args) -> None:
    from_parameter, from_value = args.from_point.split("=")
    to_parameter, to_value = args.to_point.split("=")
    source = [r for r in read(args.source)
              if r["parameter"] == from_parameter and abs(float(r["value"]) - float(from_value)) < 1e-9]
    target = Path(args.target)
    done = {key(r) for r in read(target)}
    new_rows = []
    for row in source:
        row = dict(row, parameter=to_parameter, value=to_value)
        if key(row) not in done:
            done.add(key(row))
            new_rows.append(row)
    if not new_rows:
        print("copy-point: nothing new to copy")
        return
    write_header = not target.exists() or target.stat().st_size == 0
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(source[0]))
        if write_header:
            writer.writeheader()
        writer.writerows(new_rows)
    print(f"copy-point: {len(new_rows)} rows -> {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("merge")
    command.add_argument("inputs", nargs="+")
    command.add_argument("--output", required=True)
    command.set_defaults(func=merge)
    command = commands.add_parser("copy-point")
    command.add_argument("--source", required=True)
    command.add_argument("--from", dest="from_point", required=True, help="parameter=value, e.g. sample_probability=0.3")
    command.add_argument("--target", required=True)
    command.add_argument("--to", dest="to_point", required=True, help="parameter=value, e.g. sensors_per_vehicle=4")
    command.set_defaults(func=copy_point)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
