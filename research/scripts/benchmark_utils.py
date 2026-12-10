from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch


def timestamp_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def synchronize_device(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def collect_environment(device: str) -> dict[str, Any]:
    env: dict[str, Any] = {
        "timestamp_utc": timestamp_utc(),
        "platform": platform.platform(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "cudnn_version": torch.backends.cudnn.version(),
        "selected_device": device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "working_directory": os.getcwd(),
    }

    if str(device).startswith("cuda") and torch.cuda.is_available():
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        env["cuda_device_index"] = idx
        env["cuda_device_name"] = props.name
        env["cuda_total_memory_bytes"] = int(props.total_memory)

    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            env["nvidia_smi"] = [
                line.strip() for line in result.stdout.splitlines() if line.strip()
            ]
        elif result.stderr:
            env["nvidia_smi_error"] = result.stderr.strip()
    except Exception as exc:  # pragma: no cover - best effort
        env["nvidia_smi_error"] = str(exc)

    return env


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
