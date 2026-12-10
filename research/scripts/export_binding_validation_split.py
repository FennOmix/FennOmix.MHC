from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fennomix_mhc.binding_classifier import (
    normalize_allele_name,
    stratified_train_val_split,
)


def build_valid_mask(
    df: pd.DataFrame,
    peptide_column: str,
    allele_column: str,
    label_column: str,
    min_peptide_length: int,
    max_peptide_length: int,
) -> pd.Series:
    peptide = df[peptide_column].astype(str).str.strip().str.upper()
    allele = df[allele_column].map(normalize_allele_name)
    labels = pd.to_numeric(df[label_column], errors="coerce")

    valid_labels = labels.isin([0, 1])
    valid_lengths = peptide.str.len().between(min_peptide_length, max_peptide_length)
    valid_alleles = allele.fillna("").astype(str).str.len() > 0
    return valid_labels & valid_lengths & valid_alleles


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export the same stratified train/validation split used by binding_classifier training."
    )
    parser.add_argument(
        "--dataset-path", required=True, help="Input CSV used for classifier training."
    )
    parser.add_argument(
        "--out-val-csv", required=True, help="Output CSV for the validation split."
    )
    parser.add_argument(
        "--out-train-csv", default=None, help="Optional output CSV for the train split."
    )
    parser.add_argument("--peptide-column", default="pep")
    parser.add_argument("--allele-column", default="mhc")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--min-peptide-length", type=int, default=8)
    parser.add_argument("--max-peptide-length", type=int, default=15)
    parser.add_argument(
        "--id-column",
        default="ensemble_row_id",
        help="Row id column added to the exported split files for later ensemble alignment.",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset_path)
    df = pd.read_csv(dataset_path)
    valid_mask = build_valid_mask(
        df,
        peptide_column=args.peptide_column,
        allele_column=args.allele_column,
        label_column=args.label_column,
        min_peptide_length=args.min_peptide_length,
        max_peptide_length=args.max_peptide_length,
    )
    filtered = (
        df.loc[valid_mask]
        .copy()
        .reset_index(drop=False)
        .rename(columns={"index": "source_row_index"})
    )
    if filtered.empty:
        raise ValueError("No valid rows remained after filtering.")

    labels = (
        pd.to_numeric(filtered[args.label_column], errors="raise")
        .astype("float32")
        .to_numpy()
    )
    train_idx, val_idx = stratified_train_val_split(
        labels,
        validation_fraction=args.validation_fraction,
        random_state=args.random_state,
    )

    train_df = filtered.iloc[train_idx].copy().reset_index(drop=True)
    val_df = filtered.iloc[val_idx].copy().reset_index(drop=True)

    train_df.insert(0, args.id_column, range(len(train_df)))
    val_df.insert(0, args.id_column, range(len(val_df)))

    out_val = Path(args.out_val_csv)
    out_val.parent.mkdir(parents=True, exist_ok=True)
    val_df.to_csv(out_val, index=False)

    if args.out_train_csv:
        out_train = Path(args.out_train_csv)
        out_train.parent.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(out_train, index=False)

    print(f"total_valid_rows = {len(filtered)}")
    print(f"train_rows = {len(train_df)}")
    print(f"val_rows = {len(val_df)}")
    print(f"saved_val = {out_val}")
    if args.out_train_csv:
        print(f"saved_train = {Path(args.out_train_csv)}")


if __name__ == "__main__":
    main()
