from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark_utils import (  # noqa: E402
    collect_environment,
    synchronize_device,
    write_json,
)


def run_once(
    dataset_csv: Path,
    checkpoint_path: Path,
    out_file: Path,
    device: str,
    batch_size: int,
    embedding_batch_size: int,
    hla_file_path: str | None,
    use_pseudo: bool | None,
) -> dict[str, float | int | str]:
    from fennomix_mhc.pipeline_api import predict_binding_classifier

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    synchronize_device(device)
    start = time.perf_counter()
    metrics = predict_binding_classifier(
        dataset_path=dataset_csv,
        checkpoint_path=checkpoint_path,
        out_file=out_file,
        device=device,
        batch_size=batch_size,
        embedding_batch_size=embedding_batch_size,
        hla_file_path=hla_file_path,
        use_pseudo=use_pseudo,
    )
    synchronize_device(device)
    elapsed = time.perf_counter() - start
    peak_mem = None
    if device.startswith("cuda") and torch.cuda.is_available():
        peak_mem = int(torch.cuda.max_memory_allocated())
    return {
        "elapsed_seconds": elapsed,
        "peak_gpu_memory_bytes": peak_mem,
        "supported_rows": int(metrics.get("supported_rows", 0)),
        "total_rows": int(metrics.get("total_rows", 0)),
        "output_csv": str(out_file),
    }


def summarize_runs(
    runs: list[dict[str, float | int | str]],
    label: str,
    environment: dict,
    dataset_csv: Path,
    checkpoint_path: Path,
    batch_size: int,
    embedding_batch_size: int,
) -> dict:
    times = [float(run["elapsed_seconds"]) for run in runs]
    rows = int(runs[0]["total_rows"]) if runs else 0
    throughput = [rows / t for t in times if t > 0]
    peak_memories = [
        int(run["peak_gpu_memory_bytes"])
        for run in runs
        if run.get("peak_gpu_memory_bytes") is not None
    ]
    return {
        "model_name": label,
        "framework": "FennOmix.MHC",
        "benchmark_type": "end_to_end_csv_prediction",
        "dataset_csv": str(dataset_csv.resolve()),
        "checkpoint_path": str(checkpoint_path.resolve()),
        "batch_size": batch_size,
        "embedding_batch_size": embedding_batch_size,
        "rows": rows,
        "runs": runs,
        "mean_elapsed_seconds": statistics.mean(times) if times else None,
        "std_elapsed_seconds": statistics.pstdev(times) if len(times) > 1 else 0.0,
        "mean_pairs_per_second": statistics.mean(throughput) if throughput else None,
        "best_pairs_per_second": max(throughput) if throughput else None,
        "max_peak_gpu_memory_bytes": max(peak_memories) if peak_memories else None,
        "environment": environment,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark FennOmix classifier inference speed."
    )
    parser.add_argument("--dataset-csv", required=True)
    parser.add_argument("--checkpoint-path", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--label", default="fennomix")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--embedding-batch-size", type=int, default=1024)
    parser.add_argument("--warmup-runs", type=int, default=0)
    parser.add_argument("--timed-runs", type=int, default=1)
    parser.add_argument("--hla-file-path", default=None)
    parser.add_argument("--use-pseudo", action="store_true")
    args = parser.parse_args()

    dataset_csv = Path(args.dataset_csv)
    checkpoint_path = Path(args.checkpoint_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_df = pd.read_csv(dataset_csv)
    environment = collect_environment(args.device)
    environment["dataset_rows"] = int(len(dataset_df))
    environment["dataset_unique_alleles"] = (
        int(dataset_df["mhc"].nunique()) if "mhc" in dataset_df.columns else None
    )
    environment["dataset_unique_peptides"] = (
        int(dataset_df["pep"].nunique()) if "pep" in dataset_df.columns else None
    )

    for warmup_idx in range(args.warmup_runs):
        warmup_out = out_dir / f"warmup_run_{warmup_idx + 1:02d}.csv"
        run_once(
            dataset_csv=dataset_csv,
            checkpoint_path=checkpoint_path,
            out_file=warmup_out,
            device=args.device,
            batch_size=args.batch_size,
            embedding_batch_size=args.embedding_batch_size,
            hla_file_path=args.hla_file_path,
            use_pseudo=True if args.use_pseudo else None,
        )

    timed_runs: list[dict[str, float | int | str]] = []
    for run_idx in range(args.timed_runs):
        out_file = out_dir / f"timed_run_{run_idx + 1:02d}.csv"
        timed_runs.append(
            run_once(
                dataset_csv=dataset_csv,
                checkpoint_path=checkpoint_path,
                out_file=out_file,
                device=args.device,
                batch_size=args.batch_size,
                embedding_batch_size=args.embedding_batch_size,
                hla_file_path=args.hla_file_path,
                use_pseudo=True if args.use_pseudo else None,
            )
        )

    summary = summarize_runs(
        runs=timed_runs,
        label=args.label,
        environment=environment,
        dataset_csv=dataset_csv,
        checkpoint_path=checkpoint_path,
        batch_size=args.batch_size,
        embedding_batch_size=args.embedding_batch_size,
    )
    write_json(out_dir / "benchmark_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
