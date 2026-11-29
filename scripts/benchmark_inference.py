"""Inference speed, peak VRAM, parameters, and checkpoint size for M1 to M6 and the final model (runbook R1).

Usage (needs an idle GPU; the script refuses to call a run valid when other GPU memory is in use):
    uv run python scripts/benchmark_inference.py

Protocol: 200 test chips (seed 42), 20 warm-up batches, batch 8, FP16 where the model supports it. Timed over all
200 chips, after the images are in memory. Decoding a PNG is not timed. Throughput is in km2 per minute, one chip
being 5.12 km x 5.12 km = 26.2144 km2. YOLO timing includes its own NMS and mask assembly. Semantic timing includes
the forward pass and the sigmoid, but not the connected-component step.

Output: experiments/summary/efficiency.md and efficiency.csv.
"""

from __future__ import annotations

import csv
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.experiment_data import read_split_list
from src.models.adapters import build_model
from src.models.semantic_train import ChipDataset

N_CHIPS = 200
WARMUP_BATCHES = 20
BATCH = 8
SIZE = 512
KM2_PER_CHIP = (SIZE * 10 / 1000) ** 2  # 5.12 km x 5.12 km
SEED = 42
YOLO_DATASET = REPO_ROOT / "data" / "exp_ds" / "p2_rgb_s42"
OUT = REPO_ROOT / "experiments" / "summary"

MODELS: list[dict[str, Any]] = [
    {"name": "M1 yolo11s_seg", "kind": "yolo", "ckpt": "experiments/phase1_bakeoff/M1_yolo11s_seg/checkpoints/best_object_f1.pt"},
    {"name": "M2 segformer_b0", "kind": "semantic", "arch": "segformer_b0", "ckpt": "experiments/phase1_bakeoff/M2_segformer_b0/checkpoints/best_object_f1.pt"},
    {"name": "M3 segformer_b1", "kind": "semantic", "arch": "segformer_b1", "ckpt": "experiments/phase1_bakeoff/M3_segformer_b1/checkpoints/best_object_f1.pt"},
    {"name": "M4 unetpp_convnext_tiny", "kind": "semantic", "arch": "unetpp_convnext_tiny", "ckpt": "experiments/phase1_bakeoff/M4_unetpp_convnext_tiny/checkpoints/best_object_f1.pt"},
    {"name": "M5 unetpp_efficientnetv2_s", "kind": "semantic", "arch": "unetpp_efficientnetv2_s", "ckpt": "experiments/phase1_bakeoff/M5_unetpp_efficientnetv2_s/checkpoints/best_object_f1.pt"},
    {"name": "M6 yolo11m_seg", "kind": "yolo", "ckpt": "experiments/phase1_bakeoff/M6_yolo11m_seg/checkpoints/best_object_f1.pt"},
    {"name": "Final yolo11s_seg (P2 RGB seed 42)", "kind": "yolo", "ckpt": "experiments/p2_rgb_s42/checkpoints/best_object_f1.pt"},
]


def gpu_memory_used_mb() -> float:
    """Memory in use on the GPU by all processes (nvidia-smi), before this script starts."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
        return float(out.strip().splitlines()[0])
    except (OSError, subprocess.CalledProcessError, ValueError):
        return float("nan")


def test_sample() -> tuple[list[Path], list[int]]:
    """Seeded sample of test chips: their paths (for YOLO) and their positions in the test list (for the semantic set)."""
    paths = read_split_list(YOLO_DATASET, "test")
    rng = random.Random(SEED)
    chosen = sorted(rng.sample(range(len(paths)), min(N_CHIPS, len(paths))))
    return [paths[i] for i in chosen], chosen


def time_yolo(model_path: Path, arrays: list[Any]) -> tuple[float, int, float, int]:
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    params = sum(p.numel() for p in model.model.parameters())
    cuda = torch.cuda.is_available()
    half = cuda
    warm = arrays[:BATCH]
    for _ in range(WARMUP_BATCHES):
        model.predict(source=warm, imgsz=SIZE, conf=0.25, half=half, verbose=False)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for start in range(0, len(arrays), BATCH):
        model.predict(source=arrays[start:start + BATCH], imgsz=SIZE, conf=0.25, half=half, verbose=False)
    if cuda:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated() / 1024**3 if cuda else float("nan")
    return seconds, len(arrays), peak, params


def time_semantic(arch: str, ckpt: Path, batches: list[torch.Tensor]) -> tuple[float, int, float, int]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = build_model(arch, pretrained=False)
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model"])
    net.to(device).eval()
    params = sum(p.numel() for p in net.parameters())
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    net = net.to(dtype)
    with torch.inference_mode():
        for batch in batches[:WARMUP_BATCHES]:
            torch.sigmoid(net(batch.to(device, dtype)))
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        count = 0
        for batch in batches:
            torch.sigmoid(net(batch.to(device, dtype)))
            count += batch.shape[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else float("nan")
    return seconds, count, peak, params


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    busy_mb = gpu_memory_used_mb()
    valid = not math.isnan(busy_mb) and busy_mb < 200  # NaN (no nvidia-smi) or more than 200 MB in use means not idle
    paths, chosen = test_sample()
    arrays = [cv2.imread(str(p)) for p in paths]  # BGR, as the training PNGs are read
    dataset = ChipDataset(YOLO_DATASET, "test", SIZE, augment=False)
    tensors = [dataset[i][0] for i in chosen]
    batches = [torch.stack(tensors[s:s + BATCH]) for s in range(0, len(tensors), BATCH)]

    rows = []
    for spec in MODELS:
        ckpt = REPO_ROOT / spec["ckpt"]
        if not ckpt.exists():
            rows.append({"model": spec["name"], "note": f"missing {ckpt.name}"})
            continue
        if spec["kind"] == "yolo":
            seconds, count, peak, params = time_yolo(ckpt, arrays)
        else:
            seconds, count, peak, params = time_semantic(spec["arch"], ckpt, batches)
        km2_per_min = count * KM2_PER_CHIP / (seconds / 60)
        rows.append({
            "model": spec["name"],
            "params_millions": round(params / 1e6, 2),
            "checkpoint_mb": round(ckpt.stat().st_size / 1024**2, 1),
            "peak_vram_gb": round(peak, 2),
            "chips_per_second": round(count / seconds, 2),
            "km2_per_minute": round(km2_per_min, 1),
            "gpu_memory_used_before_mb": round(busy_mb, 0),
            "valid_idle_gpu": valid,
        })
        print(rows[-1], flush=True)

    with (OUT / "efficiency.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Inference efficiency (R1)",
        "",
        f"Protocol: {len(paths)} test chips, batch {BATCH}, {WARMUP_BATCHES} warm-up batches, FP16 on CUDA, "
        f"one chip = {KM2_PER_CHIP:.4f} km2. GPU memory in use before the run: {busy_mb:.0f} MB. "
        + ("Valid: the GPU was idle." if valid else "**Not valid: the GPU was busy, so these timings are not comparable.**"),
        "",
        "| model | params (M) | checkpoint (MB) | peak VRAM (GB) | chips/s | km2/min |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        if "note" in r:
            lines.append(f"| {r['model']} | {r['note']} | | | | |")
        else:
            lines.append(f"| {r['model']} | {r['params_millions']} | {r['checkpoint_mb']} | {r['peak_vram_gb']} | "
                         f"{r['chips_per_second']} | {r['km2_per_minute']} |")
    (OUT / "efficiency.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
