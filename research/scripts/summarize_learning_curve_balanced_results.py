from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

RUN_DIR_PATTERN = re.compile(
    r"^(?P<curve>pretrained|scratch)_n(?P<target_pos>\d+)_seed(?P<seed>\d+)$"
)


def _collect_run(run_dir: Path) -> dict | None:
    match = RUN_DIR_PATTERN.match(run_dir.name)
    if match is None:
        return None

    test_metrics_path = run_dir / "el_test_metrics.json"
    train_metrics_path = run_dir / "binding_classifier_metrics.json"
    if not test_metrics_path.exists() or not train_metrics_path.exists():
        return None

    test_metrics = json.loads(test_metrics_path.read_text(encoding="utf-8"))
    train_metrics = json.loads(train_metrics_path.read_text(encoding="utf-8"))

    target_pos = int(match.group("target_pos"))
    train_rows = int(train_metrics.get("train_rows", 0) or 0)
    val_rows = int(train_metrics.get("val_rows", 0) or 0)

    return {
        "curve": match.group("curve"),
        "target_positives_per_allele": target_pos,
        "seed": int(match.group("seed")),
        "run_dir": str(run_dir),
        "best_epoch": train_metrics.get("best_epoch"),
        "train_rows": train_rows,
        "val_rows": val_rows,
        "supported_rows": train_metrics.get("supported_rows"),
        "unique_peptides": train_metrics.get("unique_peptides"),
        "unique_alleles": train_metrics.get("unique_alleles"),
        "test_median_ap": test_metrics.get("median_ap"),
        "test_median_auroc": test_metrics.get("median_auroc"),
    }


def _aggregate(raw_df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        raw_df.groupby(["curve", "target_positives_per_allele"], as_index=False)
        .agg(
            n_runs=("seed", "count"),
            mean_train_rows=("train_rows", "mean"),
            std_train_rows=("train_rows", "std"),
            mean_ap=("test_median_ap", "mean"),
            std_ap=("test_median_ap", "std"),
            mean_auroc=("test_median_auroc", "mean"),
            std_auroc=("test_median_auroc", "std"),
            mean_best_epoch=("best_epoch", "mean"),
        )
        .sort_values(["target_positives_per_allele", "curve"], kind="stable")
        .reset_index(drop=True)
    )
    return grouped


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize balanced learning-curve experiment runs."
    )
    parser.add_argument(
        "--run-root",
        required=True,
        help="Directory containing balanced run subdirectories.",
    )
    parser.add_argument(
        "--out-dir", required=True, help="Directory for summary outputs."
    )
    args = parser.parse_args()

    run_root = Path(args.run_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for entry in sorted(run_root.iterdir()):
        if not entry.is_dir():
            continue
        payload = _collect_run(entry)
        if payload is not None:
            rows.append(payload)

    if not rows:
        raise ValueError(
            f"No completed balanced learning-curve runs were found under: {run_root}"
        )

    raw_df = (
        pd.DataFrame(rows)
        .sort_values(["target_positives_per_allele", "curve", "seed"], kind="stable")
        .reset_index(drop=True)
    )
    agg_df = _aggregate(raw_df)

    plot_df = agg_df[
        [
            "curve",
            "target_positives_per_allele",
            "mean_train_rows",
            "std_train_rows",
            "mean_ap",
            "std_ap",
            "mean_auroc",
            "std_auroc",
            "n_runs",
        ]
    ].copy()

    raw_csv = out_dir / "balanced_learning_curve_runs.csv"
    agg_csv = out_dir / "balanced_learning_curve_aggregate.csv"
    plot_csv = out_dir / "balanced_learning_curve_plot_ready.csv"
    summary_json = out_dir / "balanced_learning_curve_summary.json"

    raw_df.to_csv(raw_csv, index=False)
    agg_df.to_csv(agg_csv, index=False)
    plot_df.to_csv(plot_csv, index=False)

    payload = {
        "run_root": str(run_root),
        "num_runs": int(len(raw_df)),
        "curves": sorted(raw_df["curve"].unique().tolist()),
        "target_positives_per_allele": sorted(
            raw_df["target_positives_per_allele"].unique().tolist()
        ),
        "raw_csv": str(raw_csv),
        "aggregate_csv": str(agg_csv),
        "plot_ready_csv": str(plot_csv),
    }
    summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("== Raw runs ==")
    print(raw_df.to_string(index=False))
    print()
    print("== Aggregate ==")
    print(agg_df.to_string(index=False))
    print()
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
