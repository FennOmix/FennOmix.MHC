from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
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
        description="Sample a balanced training subset with fixed positive/negative counts per supported allele."
    )
    parser.add_argument("--train-pool-csv", required=True)
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-meta-json", default=None)
    parser.add_argument("--out-retained-alleles-csv", default=None)
    parser.add_argument("--retained-alleles-csv", default=None)
    parser.add_argument("--positives-per-allele", type=int, required=True)
    parser.add_argument("--negative-multiplier", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allele-column", default="mhc")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--use-pseudo", action="store_true")
    parser.add_argument("--hla-file", default=None)
    args = parser.parse_args()

    if args.positives_per_allele <= 0:
        raise ValueError("positives-per-allele must be positive.")
    if args.negative_multiplier <= 0:
        raise ValueError("negative-multiplier must be positive.")

    n_pos = args.positives_per_allele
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
    retained = counts[
        (counts["positive_rows"] > 0) & (counts["negative_rows"] > 0)
    ].copy()
    if retained.empty:
        raise ValueError(
            "No supported alleles have both positive and negative examples."
        )

    if args.retained_alleles_csv:
        fixed_retained = set(
            pd.read_csv(args.retained_alleles_csv)["allele"]
            .astype(str)
            .map(normalize_allele_name)
        )
        retained = retained[retained[args.allele_column].isin(fixed_retained)].copy()
        if retained.empty:
            raise ValueError("No alleles remain after applying retained-alleles-csv.")

    rng = np.random.default_rng(args.seed)
    sampled_parts: list[pd.DataFrame] = []
    for allele in retained[args.allele_column].tolist():
        allele_df = df[df[args.allele_column] == allele]
        pos_df = allele_df[allele_df[args.label_column] == 1]
        neg_df = allele_df[allele_df[args.label_column] == 0]

        sampled_n_pos = min(len(pos_df), n_pos)
        sampled_n_neg = min(len(neg_df), sampled_n_pos * args.negative_multiplier)
        if sampled_n_pos == 0 or sampled_n_neg == 0:
            continue

        pos_idx = rng.choice(pos_df.index.to_numpy(), size=sampled_n_pos, replace=False)
        neg_idx = rng.choice(neg_df.index.to_numpy(), size=sampled_n_neg, replace=False)

        sampled_parts.append(df.loc[np.sort(pos_idx)].copy())
        sampled_parts.append(df.loc[np.sort(neg_idx)].copy())

    sampled = pd.concat(sampled_parts, ignore_index=True)
    sampled = sampled.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    sampled.to_csv(out_csv, index=False)

    if args.out_retained_alleles_csv:
        out_retained = Path(args.out_retained_alleles_csv)
        out_retained.parent.mkdir(parents=True, exist_ok=True)
        retained[[args.allele_column]].rename(
            columns={args.allele_column: "allele"}
        ).to_csv(out_retained, index=False)

    payload = {
        "train_pool_csv": str(Path(args.train_pool_csv)),
        "out_csv": str(out_csv),
        "seed": args.seed,
        "positives_per_allele": n_pos,
        "negative_multiplier": args.negative_multiplier,
        "retained_alleles": int(len(retained)),
        "sampled_rows": int(len(sampled)),
        "supported_rows_in_pool": int(len(df)),
        "supported_alleles_in_pool": int(df[args.allele_column].nunique()),
    }
    if args.out_meta_json:
        out_meta = Path(args.out_meta_json)
        out_meta.parent.mkdir(parents=True, exist_ok=True)
        out_meta.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
