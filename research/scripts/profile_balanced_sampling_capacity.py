from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from fennomix_mhc.binding_classifier import _load_hla_library, normalize_allele_name


def _load_supported_alleles(
    use_pseudo: bool,
    hla_file_path: str | None,
) -> set[str]:
    hla_df, _ = _load_hla_library(
        device="cpu",
        use_pseudo=use_pseudo,
        hla_file_path=hla_file_path,
    )
    return set(hla_df["allele"].astype(str).map(normalize_allele_name))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Profile how many supported alleles can satisfy balanced per-allele sampling targets."
    )
    parser.add_argument("--train-pool-csv", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-json", default=None)
    parser.add_argument(
        "--positives-per-allele-list",
        required=True,
        help="Comma-separated list such as 1,2,5,10,20,50",
    )
    parser.add_argument("--negative-multiplier", type=int, default=5)
    parser.add_argument("--allele-column", default="mhc")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--use-pseudo", action="store_true")
    parser.add_argument("--hla-file", default=None)
    args = parser.parse_args()

    if args.negative_multiplier <= 0:
        raise ValueError("negative-multiplier must be positive.")

    df = pd.read_csv(args.train_pool_csv).copy()
    df[args.allele_column] = df[args.allele_column].map(normalize_allele_name)
    df[args.label_column] = pd.to_numeric(df[args.label_column], errors="raise").astype(
        int
    )

    supported = _load_supported_alleles(
        use_pseudo=args.use_pseudo,
        hla_file_path=args.hla_file,
    )
    df = df[df[args.allele_column].isin(supported)].copy()
    if df.empty:
        raise ValueError("No rows remain after filtering to supported alleles.")

    counts = (
        df.groupby(args.allele_column, as_index=False)
        .agg(
            total_rows=(args.label_column, "size"),
            positive_rows=(args.label_column, "sum"),
        )
        .sort_values(args.allele_column, kind="stable")
        .reset_index(drop=True)
    )
    counts["negative_rows"] = counts["total_rows"] - counts["positive_rows"]

    positive_values = [
        int(token.strip())
        for token in args.positives_per_allele_list.split(",")
        if token.strip()
    ]
    if not positive_values:
        raise ValueError("positives-per-allele-list is empty.")

    retained = counts[
        (counts["positive_rows"] > 0) & (counts["negative_rows"] > 0)
    ].copy()

    rows: list[dict] = []
    for n_pos in positive_values:
        sampled = retained.copy()
        sampled["sampled_positive_rows"] = sampled["positive_rows"].clip(upper=n_pos)
        sampled["sampled_negative_rows"] = sampled["negative_rows"].clip(
            upper=sampled["sampled_positive_rows"] * args.negative_multiplier
        )
        sampled["sampled_total_rows"] = (
            sampled["sampled_positive_rows"] + sampled["sampled_negative_rows"]
        )
        rows.append(
            {
                "positives_per_allele_target": n_pos,
                "negative_multiplier": args.negative_multiplier,
                "retained_alleles": int(len(sampled)),
                "total_rows_if_sampled": int(sampled["sampled_total_rows"].sum()),
                "mean_sampled_positive_rows": float(
                    sampled["sampled_positive_rows"].mean()
                ),
                "mean_sampled_negative_rows": float(
                    sampled["sampled_negative_rows"].mean()
                ),
                "mean_sampled_total_rows": float(sampled["sampled_total_rows"].mean()),
                "alleles_capped_by_positive_limit": int(
                    (sampled["positive_rows"] >= n_pos).sum()
                ),
                "alleles_with_positive_shortage": int(
                    (sampled["positive_rows"] < n_pos).sum()
                ),
                "alleles_with_negative_shortage": int(
                    (
                        sampled["negative_rows"]
                        < sampled["sampled_positive_rows"] * args.negative_multiplier
                    ).sum()
                ),
            }
        )

    result_df = pd.DataFrame(rows)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(out_csv, index=False)

    payload = {
        "train_pool_csv": str(Path(args.train_pool_csv)),
        "supported_rows": int(len(df)),
        "supported_alleles": int(df[args.allele_column].nunique()),
        "retained_alleles_with_both_classes": int(len(retained)),
        "negative_multiplier": args.negative_multiplier,
        "out_csv": str(out_csv),
    }
    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(result_df.to_string(index=False))
    print()
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
