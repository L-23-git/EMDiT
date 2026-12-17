#!/usr/bin/env python3

import argparse
import csv
import statistics
from pathlib import Path

METRIC_ORDER = (
    "PixCorr",
    "SSIM",
    "AlexNet(2)",
    "AlexNet(5)",
    "InceptionV3",
    "CLIP",
    "EffNet-B",
    "SwAV",
)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()

def load_metrics(path):
    values = {}
    with path.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            values[row["Metric"]] = float(row["Value"])
    return values

def main():
    args = parse_args()
    root = Path(args.root)
    round_files = sorted(root.glob("round_*/reconstruction_metrics.csv"))
    if not round_files:
        raise RuntimeError(f"No round metrics found under: {root}")

    rounds = [load_metrics(path) for path in round_files]
    rows = []
    for metric in METRIC_ORDER:
        values = [metrics[metric] for metrics in rounds if metric in metrics]
        if not values:
            continue
        rows.append(
            {
                "Metric": metric,
                "Mean": statistics.mean(values),
                "Std": statistics.pstdev(values),
                "Min": min(values),
                "Max": max(values),
                "Rounds": len(values),
            }
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'Metric':<16} {'Mean':>9} {'Std':>9} {'Min':>9} {'Max':>9}")
    print("-" * 58)
    for row in rows:
        print(
            f"{row['Metric']:<16} "
            f"{row['Mean']:>9.4f} "
            f"{row['Std']:>9.4f} "
            f"{row['Min']:>9.4f} "
            f"{row['Max']:>9.4f}"
        )

    print(f"\nSaved summary to: {output}")

if __name__ == "__main__":
    main()
