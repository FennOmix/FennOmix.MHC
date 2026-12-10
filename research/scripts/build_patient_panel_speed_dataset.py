from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import random
import re
import sys
from pathlib import Path

import pandas as pd
from Bio import SeqIO

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fennomix_mhc.binding_classifier import normalize_allele_name  # noqa: E402
from fennomix_mhc.constants._const import MHC_EMBEDDING_PATH  # noqa: E402

CANONICAL_AA = set("ACDEFGHIKLMNPQRSTVWY")


def load_munis_supported_alleles(munis_root: Path) -> set[str]:
    seqs_candidates = [
        munis_root / "munis" / "seqs.py",
        munis_root / "seqs.py",
    ]
    seqs_path = next((path for path in seqs_candidates if path.exists()), None)
    if seqs_path is None:
        raise FileNotFoundError(
            "Could not locate `seqs.py` under the provided --munis-root. "
            "Expected either `<munis-root>/munis/seqs.py` or `<munis-root>/seqs.py`."
        )

    spec = importlib.util.spec_from_file_location(
        "munis_seqs_for_speed_benchmark", seqs_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(
            f"Failed to load MUNIS sequence definitions from `{seqs_path}`."
        )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sequences = module.SEQUENCES

    return {normalize_allele_name(allele) for allele in sequences.keys()}  # noqa: SIM118 - retain mapping interface


def load_fennomix_supported_alleles() -> set[str]:
    with open(MHC_EMBEDDING_PATH, "rb") as handle:
        payload = pickle.load(handle)
    protein_df = payload["protein_df"]
    return {
        normalize_allele_name(allele)
        for allele in protein_df["allele"].astype(str).tolist()
    }


def select_patient_panel(alleles: set[str], seed: int) -> list[str]:
    rng = random.Random(seed)
    panel: list[str] = []
    for prefix in ("A", "B", "C"):
        bucket = sorted(
            a for a in alleles if re.match(rf"^{prefix}[0-9]", a) is not None
        )
        if len(bucket) < 2:
            raise ValueError(f"Not enough supported alleles for prefix `{prefix}`.")
        panel.extend(sorted(rng.sample(bucket, 2)))
    return panel


def denormalize_hla_name(allele: str) -> str:
    match = re.match(r"^([ABC])(\d{2})_(\d{2})$", allele)
    if match is None:
        return allele
    locus, field1, field2 = match.groups()
    return f"HLA-{locus}*{field1}:{field2}"


def is_trypsin_cleavage(sequence: str, index: int) -> bool:
    aa = sequence[index]
    if aa not in {"K", "R"}:
        return False
    if index + 1 < len(sequence) and sequence[index + 1] == "P":
        return False
    return True


def digest_trypsin(
    sequence: str,
    min_length: int,
    max_length: int,
    flank_length: int,
    missed_cleavages: int,
) -> list[dict[str, int | str]]:
    cleavage_sites = [0]
    for idx in range(len(sequence)):
        if is_trypsin_cleavage(sequence, idx):
            cleavage_sites.append(idx + 1)
    if cleavage_sites[-1] != len(sequence):
        cleavage_sites.append(len(sequence))

    peptides: list[dict[str, int | str]] = []
    for start_idx in range(len(cleavage_sites) - 1):
        for missed in range(missed_cleavages + 1):
            end_site_idx = start_idx + missed + 1
            if end_site_idx >= len(cleavage_sites):
                continue
            start = cleavage_sites[start_idx]
            end = cleavage_sites[end_site_idx]
            peptide = sequence[start:end]
            if not (min_length <= len(peptide) <= max_length):
                continue
            if any(aa not in CANONICAL_AA for aa in peptide):
                continue
            left = sequence[max(0, start - flank_length) : start]
            right = sequence[end : min(len(sequence), end + flank_length)]
            if any(aa not in CANONICAL_AA for aa in left + right):
                continue
            peptides.append(
                {
                    "pep": peptide,
                    "left": left,
                    "right": right,
                    "start": start,
                    "end": end,
                }
            )
    return peptides


def build_peptide_table(
    fasta_path: Path,
    min_length: int,
    max_length: int,
    flank_length: int,
    missed_cleavages: int,
    deduplicate: bool,
) -> pd.DataFrame:
    rows: list[dict[str, int | str]] = []
    for record in SeqIO.parse(str(fasta_path), "fasta"):
        sequence = str(record.seq).strip().upper()
        if not sequence:
            continue
        for peptide_row in digest_trypsin(
            sequence=sequence,
            min_length=min_length,
            max_length=max_length,
            flank_length=flank_length,
            missed_cleavages=missed_cleavages,
        ):
            rows.append({"prot": str(record.id), **peptide_row})

    peptide_df = pd.DataFrame(rows)
    if peptide_df.empty:
        raise ValueError("No peptides were generated from the FASTA file.")

    if deduplicate:
        peptide_df = peptide_df.drop_duplicates(
            subset=["prot", "pep", "left", "right", "start", "end"]
        ).reset_index(drop=True)
    return peptide_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a patient-panel speed benchmark dataset from a FASTA file using tryptic digestion."
    )
    parser.add_argument(
        "--fasta", required=True, help="Input protein FASTA for one subject."
    )
    parser.add_argument(
        "--out-csv", required=True, help="Output CSV with peptide/HLA pairs."
    )
    parser.add_argument("--out-meta-json", required=True, help="Output metadata JSON.")
    parser.add_argument("--munis-root", default=str(WORKSPACE_ROOT / "ref" / "munis"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-length", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=15)
    parser.add_argument("--flank-length", type=int, default=5)
    parser.add_argument("--missed-cleavages", type=int, default=0)
    parser.add_argument("--max-peptides", type=int, default=None)
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="Keep duplicate peptide rows instead of deduplicating them.",
    )
    args = parser.parse_args()

    fasta_path = Path(args.fasta)
    out_csv = Path(args.out_csv)
    out_meta_json = Path(args.out_meta_json)
    munis_root = Path(args.munis_root)

    peptide_df = build_peptide_table(
        fasta_path=fasta_path,
        min_length=args.min_length,
        max_length=args.max_length,
        flank_length=args.flank_length,
        missed_cleavages=args.missed_cleavages,
        deduplicate=not args.keep_duplicates,
    )

    peptides_before_sampling = len(peptide_df)
    if args.max_peptides is not None and len(peptide_df) > args.max_peptides:
        peptide_df = peptide_df.sample(
            n=args.max_peptides, random_state=args.seed
        ).reset_index(drop=True)

    munis_supported = load_munis_supported_alleles(munis_root)
    fennomix_supported = load_fennomix_supported_alleles()
    joint_supported = munis_supported & fennomix_supported
    patient_panel = select_patient_panel(joint_supported, seed=args.seed)

    canonical_panel = [denormalize_hla_name(allele) for allele in patient_panel]

    pair_df = (
        peptide_df.assign(_tmp=1)
        .merge(
            pd.DataFrame(
                {
                    "mhc": canonical_panel,
                    "normalized_mhc": patient_panel,
                    "_tmp": 1,
                }
            ),
            on="_tmp",
            how="inner",
        )
        .drop(columns="_tmp")
    )
    pair_df = pair_df[
        ["mhc", "normalized_mhc", "pep", "left", "right", "prot", "start", "end"]
    ].reset_index(drop=True)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_meta_json.parent.mkdir(parents=True, exist_ok=True)
    pair_df.to_csv(out_csv, index=False)

    metadata = {
        "input_fasta": str(fasta_path.resolve()),
        "munis_root": str(munis_root.resolve()),
        "seed": args.seed,
        "enzyme": "trypsin",
        "missed_cleavages": args.missed_cleavages,
        "min_length": args.min_length,
        "max_length": args.max_length,
        "flank_length": args.flank_length,
        "deduplicated": not args.keep_duplicates,
        "peptides_before_sampling": peptides_before_sampling,
        "selected_peptides": int(len(peptide_df)),
        "pair_rows": int(len(pair_df)),
        "selected_panel_normalized": patient_panel,
        "selected_panel_canonical": canonical_panel,
        "output_csv": str(out_csv.resolve()),
    }
    with open(out_meta_json, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
