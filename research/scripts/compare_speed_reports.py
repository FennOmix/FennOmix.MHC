from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def format_summary_row(report: dict) -> dict:
    return {
        "model_name": report.get("model_name"),
        "framework": report.get("framework"),
        "rows": report.get("rows"),
        "mean_elapsed_seconds": report.get("mean_elapsed_seconds"),
        "mean_pairs_per_second": report.get("mean_pairs_per_second"),
        "best_pairs_per_second": report.get("best_pairs_per_second"),
        "max_peak_gpu_memory_bytes": report.get("max_peak_gpu_memory_bytes"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare two benchmark_summary.json reports and compute speedup."
    )
    parser.add_argument("--left-json", required=True)
    parser.add_argument("--right-json", required=True)
    parser.add_argument("--left-name", default=None)
    parser.add_argument("--right-name", default=None)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    left = load_json(args.left_json)
    right = load_json(args.right_json)

    left_name = args.left_name or left.get("model_name", "left")
    right_name = args.right_name or right.get("model_name", "right")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        format_summary_row(left),
        format_summary_row(right),
    ]
    summary_df = pd.DataFrame(rows)

    left_elapsed = float(left["mean_elapsed_seconds"])
    right_elapsed = float(right["mean_elapsed_seconds"])
    left_pps = float(left["mean_pairs_per_second"])
    right_pps = float(right["mean_pairs_per_second"])

    comparison = {
        "left_name": left_name,
        "right_name": right_name,
        "left_rows": int(left["rows"]),
        "right_rows": int(right["rows"]),
        "elapsed_speedup_left_over_right": right_elapsed / left_elapsed,
        "throughput_speedup_left_over_right": left_pps / right_pps,
        "left_mean_elapsed_seconds": left_elapsed,
        "right_mean_elapsed_seconds": right_elapsed,
        "left_mean_pairs_per_second": left_pps,
        "right_mean_pairs_per_second": right_pps,
    }

    summary_df.to_csv(out_dir / "speed_report_table.csv", index=False)
    with open(out_dir / "speed_comparison.json", "w", encoding="utf-8") as handle:
        json.dump(comparison, handle, indent=2)

    print(summary_df.to_string(index=False))
    print()
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
