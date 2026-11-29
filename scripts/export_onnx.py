"""ONNX export of the final model and a parity test against PyTorch (runbook R2).

Usage (after `uv add onnx onnxruntime`):
    uv run python scripts/export_onnx.py                  # export, then parity on 50 test chips
    uv run python scripts/export_onnx.py --variant nosimplify   # second attempt, same settings with simplify=False

Export: Ultralytics format="onnx", imgsz=512, opset=17, dynamic=False (runbook R2).
Parity on 50 of the 200 benchmark chips (the same seeded sample): for each chip, the union of the predicted instance
masks in PyTorch and in ONNX is rasterized at 512 px. Pass if the mean pixel IoU is at least 0.95 and the total
detection count differs by at most 5 %. Speed (km2/min) is timed on the 200 chips for ONNX on CPU and, if
onnxruntime-gpu is installed, on CUDA.

Output: experiments/summary/onnx_parity.md. The ONNX file is written next to the checkpoint and goes to release/weights.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmark_inference import BATCH, KM2_PER_CHIP, SIZE, test_sample
from src.utils.metrics import rasterize

CHECKPOINT = REPO_ROOT / "experiments" / "p2_rgb_s42" / "checkpoints" / "best_object_f1.pt"
OUT = REPO_ROOT / "experiments" / "summary"
PARITY_CHIPS = 50


def union_mask(result) -> np.ndarray:
    mask = np.zeros((SIZE, SIZE), dtype=bool)
    if result.masks is None:
        return mask
    for xy in result.masks.xy:
        if len(xy) >= 3:
            mask |= rasterize(np.asarray(xy, dtype=float), SIZE)
    return mask


def count(result) -> int:
    return 0 if result.masks is None else len(result.masks.xy)


def export(variant: str) -> Path:
    from ultralytics import YOLO

    kwargs = {"format": "onnx", "imgsz": SIZE, "opset": 17, "dynamic": False}
    if variant == "nosimplify":
        kwargs["simplify"] = False
    written = Path(YOLO(str(CHECKPOINT)).export(**kwargs))
    target = CHECKPOINT.with_suffix(".onnx")
    if written.resolve() != target.resolve():
        shutil.copy2(written, target)
    return target


def parity(onnx_path: Path, paths: list[Path]) -> dict[str, float]:
    from ultralytics import YOLO

    pt = YOLO(str(CHECKPOINT))
    ox = YOLO(str(onnx_path), task="segment")
    ious, pt_total, ox_total = [], 0, 0
    for path in paths[:PARITY_CHIPS]:
        a = pt.predict(source=str(path), imgsz=SIZE, conf=0.25, verbose=False)[0]
        b = ox.predict(source=str(path), imgsz=SIZE, conf=0.25, verbose=False)[0]
        ma, mb = union_mask(a), union_mask(b)
        union = np.logical_or(ma, mb).sum()
        ious.append(1.0 if union == 0 else float(np.logical_and(ma, mb).sum() / union))
        pt_total += count(a)
        ox_total += count(b)
    rel_diff = abs(ox_total - pt_total) / pt_total if pt_total else 0.0
    return {"mean_pixel_iou": float(np.mean(ious)), "pytorch_detections": pt_total,
            "onnx_detections": ox_total, "count_rel_diff": rel_diff, "chips": min(len(paths), PARITY_CHIPS)}


def speed(onnx_path: Path, arrays: list[np.ndarray]) -> float:
    from ultralytics import YOLO

    model = YOLO(str(onnx_path), task="segment")
    for start in range(0, BATCH * 2, BATCH):
        model.predict(source=arrays[start:start + BATCH], imgsz=SIZE, conf=0.25, verbose=False)
    started = time.perf_counter()
    for start in range(0, len(arrays), BATCH):
        model.predict(source=arrays[start:start + BATCH], imgsz=SIZE, conf=0.25, verbose=False)
    seconds = time.perf_counter() - started
    return len(arrays) * KM2_PER_CHIP / (seconds / 60)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", default="default", choices=["default", "nosimplify"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    onnx_path = export(args.variant)
    paths, _ = test_sample()
    result = parity(onnx_path, paths)
    passed = result["mean_pixel_iou"] >= 0.95 and result["count_rel_diff"] <= 0.05
    lines = [
        "# ONNX export and parity (R2)",
        "",
        f"Export: {onnx_path.relative_to(REPO_ROOT)}, variant `{args.variant}`, imgsz {SIZE}, opset 17, dynamic off.",
        (f"Parity on {result['chips']} test chips: mean pixel IoU {result['mean_pixel_iou']:.4f} (need at least 0.95), "
         f"detections PyTorch {result['pytorch_detections']} vs ONNX {result['onnx_detections']} "
         f"(relative difference {result['count_rel_diff'] * 100:.2f} %, need at most 5 %)."),
        f"Result: **{'PASS' if passed else 'FAIL'}**.",
    ]
    if not passed:
        lines.append("If this fails: try `--variant nosimplify`. If that fails too, ship PyTorch weights only and write "
                     "'ONNX export did not reach parity' in the report.")
    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
    except ImportError:
        providers = []

    arrays = [cv2.imread(str(p)) for p in paths]
    rate = speed(onnx_path, arrays)
    lines.append("")
    lines.append(f"ONNX speed: {rate:.1f} km2/min (200 chips, batch {BATCH}). onnxruntime providers installed: "
                 f"{', '.join(providers) or 'none'}. The speed uses the first provider in that list.")
    (OUT / "onnx_parity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
