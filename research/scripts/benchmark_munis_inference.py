from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import pandas as pd
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[0]
WORKSPACE_ROOT = REPO_ROOT.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from benchmark_utils import (  # noqa: E402
    collect_environment,
    synchronize_device,
    write_json,
)


def resolve_checkpoints(
    munis_root: Path, use_flanks: bool, checkpoint: str | None
) -> list[str]:
    if checkpoint:
        return [checkpoint]
    subdir = "flanks" if use_flanks else "no-flanks"
    return [str(munis_root / "models" / subdir / f"model{i}.ckpt") for i in range(1, 6)]


def run_once(
    munis_root: Path,
    dataset_csv: Path,
    out_file: Path,
    device: str,
    batch_size: int,
    use_flanks: bool,
    checkpoint: str | None,
    cache_dir: Path,
) -> dict[str, float | int | str]:
    if str(munis_root) not in sys.path:
        sys.path.insert(0, str(munis_root))
    from munis.model import MunisModel  # type: ignore
    from predict import predict  # type: ignore

    class BenchmarkEnsembleMunisModel(torch.nn.Module):
        def __init__(self, checkpoints: list[str]):
            super().__init__()
            models = []
            for ckpt in checkpoints:
                model = MunisModel.load_from_checkpoint(ckpt, strict=False)
                models.append(model)
            self.models = torch.nn.ModuleList(models)
            self.feats_dim = models[0].feats_dim

        def forward(self, seq, prot, prot_type, return_feats=False):
            all_logits = []
            all_feats = []
            for model in self.models:
                logits, feats = model(seq, prot, prot_type, return_feats=True)
                all_logits.append(logits)
                all_feats.append(feats)
            all_logits = torch.stack(all_logits, dim=0)
            if return_feats:
                all_feats = torch.stack(all_feats, dim=0)
                return all_logits, all_feats
            return all_logits

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    torch.hub.set_dir(str(cache_dir))
    synchronize_device(device)
    start = time.perf_counter()
    data = pd.read_csv(dataset_csv)
    if not use_flanks:
        data["left"] = "GGGGG"
        data["right"] = "GGGGG"
    checkpoints = resolve_checkpoints(munis_root, use_flanks, checkpoint)
    model = BenchmarkEnsembleMunisModel(checkpoints)
    model.eval()
    model.to(device)
    preds = predict(data, model, device, batch_size)
    preds.to_csv(out_file, index=False)
    synchronize_device(device)
    elapsed = time.perf_counter() - start
    peak_mem = None
    if device.startswith("cuda") and torch.cuda.is_available():
        peak_mem = int(torch.cuda.max_memory_allocated())
    return {
        "elapsed_seconds": elapsed,
        "peak_gpu_memory_bytes": peak_mem,
        "total_rows": int(len(preds)),
        "output_csv": str(out_file),
        "num_checkpoints": len(checkpoints),
    }


def summarize_runs(
    runs: list[dict[str, float | int | str]],
    label: str,
    environment: dict,
    dataset_csv: Path,
    batch_size: int,
    use_flanks: bool,
    checkpoint: str | None,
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
        "framework": "MUNIS",
        "benchmark_type": "end_to_end_csv_prediction",
        "dataset_csv": str(dataset_csv.resolve()),
        "batch_size": batch_size,
        "use_flanks": use_flanks,
        "checkpoint_override": checkpoint,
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
    parser = argparse.ArgumentParser(description="Benchmark MUNIS inference speed.")
    parser.add_argument("--dataset-csv", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--label", default="munis")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup-runs", type=int, default=0)
    parser.add_argument("--timed-runs", type=int, default=1)
    parser.add_argument("--munis-root", default=str(WORKSPACE_ROOT / "ref" / "munis"))
    parser.add_argument(
        "--cache-dir", default=str(WORKSPACE_ROOT / "ref" / "munis" / "cache")
    )
    parser.add_argument(
        "--use-flanks", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    dataset_csv = Path(args.dataset_csv)
    out_dir = Path(args.out_dir)
    munis_root = Path(args.munis_root)
    cache_dir = Path(args.cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    dataset_df = pd.read_csv(dataset_csv)
    environment = collect_environment(args.device)
    environment["dataset_rows"] = int(len(dataset_df))
    environment["dataset_unique_alleles"] = (
        int(dataset_df["mhc"].nunique()) if "mhc" in dataset_df.columns else None
    )
    environment["dataset_unique_peptides"] = (
        int(dataset_df["pep"].nunique()) if "pep" in dataset_df.columns else None
    )
    environment["munis_root"] = str(munis_root.resolve())

    for warmup_idx in range(args.warmup_runs):
        warmup_out = out_dir / f"warmup_run_{warmup_idx + 1:02d}.csv"
        run_once(
            munis_root=munis_root,
            dataset_csv=dataset_csv,
            out_file=warmup_out,
            device=args.device,
            batch_size=args.batch_size,
            use_flanks=args.use_flanks,
            checkpoint=args.checkpoint,
            cache_dir=cache_dir,
        )

    timed_runs: list[dict[str, float | int | str]] = []
    for run_idx in range(args.timed_runs):
        out_file = out_dir / f"timed_run_{run_idx + 1:02d}.csv"
        timed_runs.append(
            run_once(
                munis_root=munis_root,
                dataset_csv=dataset_csv,
                out_file=out_file,
                device=args.device,
                batch_size=args.batch_size,
                use_flanks=args.use_flanks,
                checkpoint=args.checkpoint,
                cache_dir=cache_dir,
            )
        )

    summary = summarize_runs(
        runs=timed_runs,
        label=args.label,
        environment=environment,
        dataset_csv=dataset_csv,
        batch_size=args.batch_size,
        use_flanks=args.use_flanks,
        checkpoint=args.checkpoint,
    )
    write_json(out_dir / "benchmark_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
