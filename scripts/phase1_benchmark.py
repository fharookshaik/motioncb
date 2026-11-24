"""Controlled training-speed benchmark for the six Phase 1 models.

The bake-off's own throughput column is not comparable across families. Ultralytics epoch time
includes its validation pass, and the semantic loop times training only. This script times
training steps only, on the same hardware and settings for every model:

- same batch size, AMP, gradient accumulation (nbs), and data-loader workers as the real runs
- same chips (training split of data/yolo_p1), same augmentation
- no validation, no object-F1 scoring, no checkpoint writes
- WARM_BATCHES are discarded, then TIMED_BATCHES are timed

Writes experiments/phase1_bakeoff/benchmark.csv and benchmark.md.

Usage:
    uv run python scripts/phase1_benchmark.py
"""

from __future__ import annotations

import csv
import gc
import importlib.util
import os
import time
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
WARM_BATCHES = 20
TIMED_BATCHES = 150


def _load_models_table() -> dict[str, dict[str, str]]:
    """Import MODELS from the bake-off driver so both scripts use one model list."""
    path = REPO_ROOT / "scripts" / "phase1_bakeoff.py"
    spec = importlib.util.spec_from_file_location("phase1_bakeoff", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MODELS


def bench_semantic(cfg: DictConfig, arch: str) -> tuple[float, float]:
    """Return (images per second, peak VRAM GB) for one semantic model's training steps."""
    import torch
    from torch.utils.data import DataLoader

    from src.models.adapters import build_model
    from src.models.semantic_train import ChipDataset, segmentation_loss

    device = torch.device("cuda")
    batch = int(cfg.train.batch)
    accumulate = max(1, round(int(cfg.train.nbs) / batch))
    use_amp = bool(cfg.train.amp)
    workers = int(cfg.train.workers)
    dataset = ChipDataset(Path(cfg.paths.yolo), "train", int(cfg.train.imgsz), augment=True)
    loader = DataLoader(
        dataset,
        batch_size=batch,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )
    model = build_model(arch, pretrained=True).to(device).train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(cfg.train.lr0), weight_decay=float(cfg.train.weight_decay)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    torch.cuda.reset_peak_memory_stats()
    started = 0.0
    for step, (x, y) in enumerate(loader, start=1):
        if step == WARM_BATCHES + 1:
            torch.cuda.synchronize()
            started = time.time()
        if step > WARM_BATCHES + TIMED_BATCHES:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=use_amp):
            logits = model(x)
        loss = segmentation_loss(logits.float(), y) / accumulate
        scaler.scale(loss).backward()
        if step % accumulate == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    elapsed = time.time() - started
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3

    del model, optimizer, loader, dataset
    gc.collect()
    torch.cuda.empty_cache()
    return TIMED_BATCHES * batch / elapsed, peak_gb


def bench_yolo(cfg: DictConfig, weights: str, scratch: Path) -> tuple[float, float]:
    """Return (images per second, peak VRAM GB) for one YOLO model's training steps.

    Uses the same Ultralytics train arguments as the bake-off. A batch callback starts the
    clock after the warm-up and stops training after the timed batches. Validation runs once
    after the stop, outside the timed window.
    """
    import torch
    from ultralytics import YOLO

    from src.models.yolo_train import train_kwargs

    batch = int(cfg.train.batch)
    data_yaml = (Path(cfg.paths.yolo) / "dataset.yaml").resolve()
    kwargs = train_kwargs(cfg, data_yaml, scratch)
    kwargs.update(name=f"bench_{Path(weights).stem}", epochs=1, save=False, plots=False)

    state: dict[str, Any] = {"count": 0, "started": 0.0, "elapsed": None}

    def on_batch_end(trainer: Any) -> None:
        state["count"] += 1
        if state["count"] == WARM_BATCHES:
            torch.cuda.synchronize()
            state["started"] = time.time()
        if state["count"] == WARM_BATCHES + TIMED_BATCHES:
            torch.cuda.synchronize()
            state["elapsed"] = time.time() - state["started"]
            trainer.stop = True

    torch.cuda.reset_peak_memory_stats()
    model = YOLO(weights)
    model.add_callback("on_train_batch_end", on_batch_end)
    model.train(**kwargs)
    if state["elapsed"] is None:
        raise RuntimeError(f"{weights}: fewer than {WARM_BATCHES + TIMED_BATCHES} batches per epoch")
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return TIMED_BATCHES * batch / state["elapsed"], peak_gb


def write_outputs(rows: list[dict[str, object]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0].keys())
    with (out_dir / "benchmark.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Phase 1 controlled training-speed benchmark",
        "",
        (
            f"Training steps only, {TIMED_BATCHES} timed batches after {WARM_BATCHES} warm-up batches. "
            "No validation, scoring, or checkpoint writes. Same batch, AMP, gradient accumulation, "
            "and workers for every model. Run on one GPU with nothing else running."
        ),
        "",
        "| model | architecture | images_per_second | peak_vram_gb |",
        "|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['architecture']} | {r['images_per_second']} | {r['peak_vram_gb']} |"
        )
    (out_dir / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    os.chdir(REPO_ROOT)
    models = _load_models_table()
    with initialize_config_dir(version_base="1.3", config_dir=str(REPO_ROOT / "configs")):
        cfg = compose(config_name="phase1_bakeoff")
    scratch = REPO_ROOT / "data" / "benchmark_runs"
    scratch.mkdir(parents=True, exist_ok=True)

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the benchmark.")
    rows: list[dict[str, object]] = []
    for code, spec in models.items():
        print(f"[{code}] benchmarking {spec['name']} ...", flush=True)
        if spec["kind"] == "yolo":
            ips, vram = bench_yolo(cfg, spec["weights"], scratch)
        else:
            ips, vram = bench_semantic(cfg, spec["arch"])
        print(f"[{code}] {ips:.2f} images/s, peak VRAM {vram:.2f} GB", flush=True)
        rows.append(
            {
                "model": code,
                "architecture": spec["name"],
                "images_per_second": round(ips, 2),
                "peak_vram_gb": round(vram, 2),
                "batch": int(cfg.train.batch),
                "amp": bool(cfg.train.amp),
                "workers": int(cfg.train.workers),
                "timed_batches": TIMED_BATCHES,
            }
        )
    write_outputs(rows, REPO_ROOT / "experiments" / "phase1_bakeoff")
    print("Wrote experiments/phase1_bakeoff/benchmark.csv and benchmark.md", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
