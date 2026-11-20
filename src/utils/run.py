"""Run folder helpers: resolved config, provenance metadata, and seeding.

Every run writes enough information to reproduce it: the resolved config,
the git commit, a hash of uv.lock, hardware details, and the random seed.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from omegaconf import DictConfig, OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_SUBDIRS = ("checkpoints", "visualizations")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_commit(repo_root: Path = REPO_ROOT) -> str:
    """Return the current git commit hash, or 'unknown' outside a git checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip()


def uv_lock_sha256(repo_root: Path = REPO_ROOT) -> str:
    """Return the SHA-256 of uv.lock, or 'missing' if it does not exist."""
    lock_file = repo_root / "uv.lock"
    if not lock_file.exists():
        return "missing"
    return hashlib.sha256(lock_file.read_bytes()).hexdigest()


def hardware_info() -> dict[str, Any]:
    """Describe the machine and GPU that ran the experiment."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "ram_total_gb": round(psutil.virtual_memory().total / 1024**3, 1),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_vram_gb"] = round(props.total_memory / 1024**3, 2)
        info["cuda_version"] = torch.version.cuda
    return info


def prepare_run(run_dir: Path, cfg: DictConfig) -> Path:
    """Create the run folder and write its config and provenance metadata.

    Writes:
        config.yaml    resolved configuration (all interpolations expanded)
        metadata.json  git commit, uv.lock hash, hardware, seed, timestamp
        checkpoints/, visualizations/   output subfolders
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    for name in RUN_SUBDIRS:
        (run_dir / name).mkdir(exist_ok=True)

    (run_dir / "config.yaml").write_text(
        OmegaConf.to_yaml(cfg, resolve=True), encoding="utf-8"
    )
    metadata = {
        "exp_id": str(cfg.exp_id),
        "seed": int(cfg.seed),
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "uv_lock_sha256": uv_lock_sha256(),
        "hardware": hardware_info(),
    }
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return run_dir
