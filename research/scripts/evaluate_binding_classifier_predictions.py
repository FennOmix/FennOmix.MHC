from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate per-allele median AP/AUROC from binding classifier predictions."
    )
    parser.add_argument("--predictions-csv", required=True)
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--out-per-allele-csv", default=None)
    parser.add_argument("--allele-column", default="mhc")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--score-column", default="classifier_probability")
    args = parser.parse_args()

    df = pd.read_csv(args.predictions_csv)
    rows: list[dict[str, float | int | str]] = []
    for allele, group in df.groupby(args.allele_column):
        y = pd.to_numeric(group[args.label_column], errors="coerce").astype(int)
        p = pd.to_numeric(group[args.score_column], errors="coerce")
        valid = y.notna() & p.notna()
        y = y.loc[valid]
        p = p.loc[valid]
        if len(y) == 0 or y.nunique() < 2:
            continue
        rows.append(
            {
                "mhc": allele,
                "n": int(len(y)),
                "positives": int(y.sum()),
                "ap": float(average_precision_score(y, p)),
                "auroc": float(roc_auc_score(y, p)),
            }
        )

    per_allele = pd.DataFrame(rows).sort_values("mhc").reset_index(drop=True)
    summary = {
        "predictions_csv": str(Path(args.predictions_csv)),
        "num_alleles": int(len(per_allele)),
        "median_ap": float(per_allele["ap"].median()),
        "median_auroc": float(per_allele["auroc"].median()),
    }

    if args.out_per_allele_csv:
        out_per_allele = Path(args.out_per_allele_csv)
        out_per_allele.parent.mkdir(parents=True, exist_ok=True)
        per_allele.to_csv(out_per_allele, index=False)

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(per_allele.to_string(index=False))
    print()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
