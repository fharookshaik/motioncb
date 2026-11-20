"""Run a segmentation model on chip images and score it against the YOLO labels.

Used by the per-epoch callback (Task 12) and the final report (Task 13), so both report
the same numbers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.data.yolo_export import denormalize_coords, parse_label_line
from src.utils.metrics import Counts, pixel_counts, pixel_scores, rasterize, score_chip


def load_gt_polygons(label_path: Path, size: int) -> list[np.ndarray]:
    """Ground-truth polygons (pixel coordinates) from one YOLO label file. Empty if none."""
    if not label_path.exists():
        return []
    polygons = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            _, normalized = parse_label_line(line)
            polygons.append(denormalize_coords(normalized, size))
    return polygons


def predict_polygons(
    model: Any,
    image_paths: list[Path],
    conf: float,
    imgsz: int,
    chunk: int = 64,
) -> dict[str, list[np.ndarray]]:
    """Predicted instance polygons in pixel coordinates, keyed by image stem.

    Paths go to the model in chunks. Passing the whole list at once makes Ultralytics stack every
    image into one tensor, which ran out of GPU memory on the full validation split.
    """
    predictions: dict[str, list[np.ndarray]] = {}
    for start in range(0, len(image_paths), chunk):
        batch = image_paths[start:start + chunk]
        results = model.predict(
            source=[str(p) for p in batch],
            imgsz=imgsz,
            conf=conf,
            verbose=False,
            stream=True,
        )
        for result in results:
            stem = Path(result.path).stem
            if result.masks is None:
                predictions[stem] = []
            else:
                predictions[stem] = [np.asarray(xy, dtype=float) for xy in result.masks.xy]
    return predictions


def score_dataset(
    gt_polygons: dict[str, list[np.ndarray]],
    pred_polygons: dict[str, list[np.ndarray]],
    size: int,
    iou_thresholds: list[float],
    methods: tuple[str, ...] = ("hungarian", "greedy"),
) -> dict[str, Any]:
    """Object and pixel scores over all images.

    Returns a dict keyed by "<method>@<iou>" with precision, recall, f1, tp, fp, fn, and size bins.
    Pixel scores (IoU, Dice, precision, recall) are under "pixel", computed from chip-level unions.
    """
    stems = sorted(set(gt_polygons) | set(pred_polygons))
    out: dict[str, Any] = {}
    for method in methods:
        for threshold in iou_thresholds:
            total = Counts()
            for stem in stems:
                gt = [rasterize(p, size) for p in gt_polygons.get(stem, [])]
                pred = [rasterize(p, size) for p in pred_polygons.get(stem, [])]
                total.add(score_chip(gt, pred, threshold, method=method))
            out[f"{method}@{threshold}"] = {
                "precision": total.precision,
                "recall": total.recall,
                "f1": total.f1,
                "tp": total.tp,
                "fp": total.fp,
                "fn": total.fn,
                "by_bin": total.by_bin,
            }

    pixel = {"tp": 0.0, "fp": 0.0, "fn": 0.0}
    for stem in stems:
        gt_union = np.zeros((size, size), dtype=bool)
        for p in gt_polygons.get(stem, []):
            gt_union |= rasterize(p, size)
        pred_union = np.zeros((size, size), dtype=bool)
        for p in pred_polygons.get(stem, []):
            pred_union |= rasterize(p, size)
        counts = pixel_counts(gt_union, pred_union)
        for key in pixel:
            pixel[key] += counts[key]
    out["pixel"] = pixel_scores(pixel["tp"], pixel["fp"], pixel["fn"])
    return out
