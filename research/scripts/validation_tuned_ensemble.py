from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def evaluate_per_allele(
    df: pd.DataFrame,
    score_column: str,
    label_column: str,
    allele_column: str,
) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for allele, group in df.groupby(allele_column):
        y = group[label_column].astype(int)
        p = group[score_column].astype(float)
        if y.nunique() < 2:
            continue
        rows.append(
            {
                allele_column: allele,
                "ap": float(average_precision_score(y, p)),
                "auroc": float(roc_auc_score(y, p)),
            }
        )
    return pd.DataFrame(rows).sort_values(allele_column).reset_index(drop=True)


def align_predictions(
    left: pd.DataFrame,
    right: pd.DataFrame,
    identity_columns: list[str],
) -> pd.DataFrame:
    if len(left) != len(right):
        raise ValueError(f"Row count mismatch: left={len(left)} right={len(right)}")

    for col in identity_columns:
        if col not in left.columns or col not in right.columns:
            raise ValueError(f"Identity column `{col}` must exist in both CSV files.")
        if not left[col].equals(right[col]):
            raise ValueError(
                f"Prediction files are not row-aligned on column `{col}`. "
                "Generate both predictions from the same input CSV in the same row order."
            )

    return pd.DataFrame({col: left[col].values for col in identity_columns})


def search_weights(
    val_left: pd.DataFrame,
    val_right: pd.DataFrame,
    test_left: pd.DataFrame,
    test_right: pd.DataFrame,
    identity_columns: list[str],
    allele_column: str,
    label_column: str,
    prob_column: str,
    primary_metric: str,
    step: float,
    out_dir: Path,
) -> None:
    aligned_val = align_predictions(val_left, val_right, identity_columns)
    aligned_test = align_predictions(test_left, test_right, identity_columns)

    aligned_val[label_column] = val_left[label_column].values
    aligned_val["prob_left"] = val_left[prob_column].astype(float).values
    aligned_val["prob_right"] = val_right[prob_column].astype(float).values

    aligned_test[label_column] = test_left[label_column].values
    aligned_test["prob_left"] = test_left[prob_column].astype(float).values
    aligned_test["prob_right"] = test_right[prob_column].astype(float).values

    val_keep_mask = np.isfinite(aligned_val["prob_left"]) & np.isfinite(
        aligned_val["prob_right"]
    )
    test_keep_mask = np.isfinite(aligned_test["prob_left"]) & np.isfinite(
        aligned_test["prob_right"]
    )
    val_dropped = int((~val_keep_mask).sum())
    test_dropped = int((~test_keep_mask).sum())
    aligned_val = aligned_val.loc[val_keep_mask].reset_index(drop=True)
    aligned_test = aligned_test.loc[test_keep_mask].reset_index(drop=True)

    if aligned_val.empty:
        raise ValueError(
            "No overlapping validation rows have finite predictions in both model files."
        )
    if aligned_test.empty:
        raise ValueError(
            "No overlapping test rows have finite predictions in both model files."
        )

    search_rows: list[dict[str, float]] = []
    best: dict[str, float] | None = None

    num_steps = int(round(1.0 / step))
    for i in range(num_steps + 1):
        weight_left = round(i * step, 10)
        weight_right = round(1.0 - weight_left, 10)
        score_column = "ensemble_probability"

        val_df = aligned_val.copy()
        val_df[score_column] = (
            weight_left * val_df["prob_left"] + weight_right * val_df["prob_right"]
        )
        val_per_allele = evaluate_per_allele(
            val_df,
            score_column=score_column,
            label_column=label_column,
            allele_column=allele_column,
        )
        val_median_ap = float(val_per_allele["ap"].median())
        val_median_auroc = float(val_per_allele["auroc"].median())

        search_row = {
            "weight_left": weight_left,
            "weight_right": weight_right,
            "val_median_ap": val_median_ap,
            "val_median_auroc": val_median_auroc,
        }
        search_rows.append(search_row)

        if best is None:
            best = search_row
        else:
            current_primary = search_row[f"val_median_{primary_metric}"]
            best_primary = best[f"val_median_{primary_metric}"]
            current_secondary = search_row[
                "val_median_auroc" if primary_metric == "ap" else "val_median_ap"
            ]
            best_secondary = best[
                "val_median_auroc" if primary_metric == "ap" else "val_median_ap"
            ]
            if (current_primary > best_primary) or (
                current_primary == best_primary and current_secondary > best_secondary
            ):
                best = search_row

    assert best is not None

    test_df = aligned_test.copy()
    test_df["ensemble_probability"] = (
        best["weight_left"] * test_df["prob_left"]
        + best["weight_right"] * test_df["prob_right"]
    )
    test_per_allele = evaluate_per_allele(
        test_df,
        score_column="ensemble_probability",
        label_column=label_column,
        allele_column=allele_column,
    )

    summary = {
        "primary_metric": primary_metric,
        "weight_left": best["weight_left"],
        "weight_right": best["weight_right"],
        "val_rows_kept": int(len(aligned_val)),
        "val_rows_dropped": val_dropped,
        "test_rows_kept": int(len(aligned_test)),
        "test_rows_dropped": test_dropped,
        "val_median_ap": best["val_median_ap"],
        "val_median_auroc": best["val_median_auroc"],
        "test_median_ap": float(test_per_allele["ap"].median()),
        "test_median_auroc": float(test_per_allele["auroc"].median()),
    }

    search_df = (
        pd.DataFrame(search_rows)
        .sort_values(
            [f"val_median_{primary_metric}", "val_median_auroc", "val_median_ap"],
            ascending=False,
        )
        .reset_index(drop=True)
    )
    search_df.to_csv(out_dir / "validation_weight_search.csv", index=False)
    test_per_allele.to_csv(out_dir / "test_per_allele_metrics.csv", index=False)
    test_df.to_csv(out_dir / "test_ensemble_predictions.csv", index=False)
    with open(out_dir / "ensemble_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(search_df.to_string(index=False))
    print()
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tune a two-model ensemble on validation predictions and evaluate it once on test predictions."
    )
    parser.add_argument("--val-left-csv", required=True)
    parser.add_argument("--val-right-csv", required=True)
    parser.add_argument("--test-left-csv", required=True)
    parser.add_argument("--test-right-csv", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--identity-columns", default="ensemble_row_id,mhc,pep,label")
    parser.add_argument("--allele-column", default="mhc")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--prob-column", default="classifier_probability")
    parser.add_argument("--primary-metric", choices=["ap", "auroc"], default="ap")
    parser.add_argument("--step", type=float, default=0.05)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    val_left = pd.read_csv(args.val_left_csv)
    val_right = pd.read_csv(args.val_right_csv)
    test_left = pd.read_csv(args.test_left_csv)
    test_right = pd.read_csv(args.test_right_csv)

    identity_columns = [
        col.strip() for col in args.identity_columns.split(",") if col.strip()
    ]
    search_weights(
        val_left=val_left,
        val_right=val_right,
        test_left=test_left,
        test_right=test_right,
        identity_columns=identity_columns,
        allele_column=args.allele_column,
        label_column=args.label_column,
        prob_column=args.prob_column,
        primary_metric=args.primary_metric,
        step=args.step,
        out_dir=out_dir,
    )


if __name__ == "__main__":
    main()
