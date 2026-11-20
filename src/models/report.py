"""Final Phase 0 evaluation: score the selected checkpoint, save overlays, write report.md.

Object matching uses the same code as the per-epoch callback. Overlay colours:
    green  true positive (prediction matched to a ground-truth object)
    red    false positive (prediction with no match)
    blue   false negative (ground-truth object with no match)
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from omegaconf import DictConfig

from src.models.evaluate import load_gt_polygons, predict_polygons, score_dataset
from src.utils.metrics import iou_matrix, match, rasterize

GATE_F1 = 0.65
COLOURS = {"tp": (0, 200, 0), "fp": (220, 0, 0), "fn": (0, 90, 255)}  # BGR for OpenCV


def evaluate_checkpoint(checkpoint: Path, cfg: DictConfig, split: str = "val") -> tuple[dict[str, Any], dict, dict]:
    """Score one checkpoint on a split. Returns (scores, ground truth, predictions)."""
    from ultralytics import YOLO

    yolo_root = Path(cfg.paths.yolo)
    size = int(cfg.train.imgsz)
    images = sorted((yolo_root / "images" / split).glob("*.png"))
    model = YOLO(str(checkpoint))
    preds = predict_polygons(model, images, float(cfg.eval.conf), size)
    gts = {p.stem: load_gt_polygons(yolo_root / "labels" / split / f"{p.stem}.txt", size) for p in images}
    scores = score_dataset(gts, preds, size, [float(v) for v in cfg.eval.iou_thresholds])
    return scores, gts, preds


def _image_outcomes(gt: list[np.ndarray], pred: list[np.ndarray], size: int, iou_threshold: float) -> dict[str, list[int]]:
    """Indices of matched and unmatched predictions and ground-truth objects in one image."""
    gt_masks = [rasterize(p, size) for p in gt]
    pred_masks = [rasterize(p, size) for p in pred]
    pairs = match(iou_matrix(gt_masks, pred_masks), iou_threshold, "hungarian")
    matched_gt = {g for g, _ in pairs}
    matched_pred = {p for _, p in pairs}
    return {
        "tp": sorted(matched_pred),
        "fp": [p for p in range(len(pred)) if p not in matched_pred],
        "fn": [g for g in range(len(gt)) if g not in matched_gt],
    }


def save_overlays(
    gts: dict[str, list[np.ndarray]],
    preds: dict[str, list[np.ndarray]],
    image_dir: Path,
    out_dir: Path,
    size: int,
    iou_threshold: float,
    per_kind: int,
    seed: int,
) -> dict[str, int]:
    """Draw up to per_kind overlays each for true positives, false positives, and false negatives.

    Images are picked at random (fixed seed). An image with a TP, FP, or FN object can appear in
    more than one list. Returns the number of overlays written per kind.
    """
    candidates: dict[str, list[tuple[str, dict[str, list[int]]]]] = {"tp": [], "fp": [], "fn": []}
    for stem in sorted(set(gts) | set(preds)):
        outcome = _image_outcomes(gts.get(stem, []), preds.get(stem, []), size, iou_threshold)
        for kind in ("tp", "fp", "fn"):
            if outcome[kind]:
                candidates[kind].append((stem, outcome))

    rng = random.Random(seed)
    written: dict[str, int] = {}
    for kind, items in candidates.items():
        chosen = rng.sample(items, min(per_kind, len(items)))
        (out_dir / kind).mkdir(parents=True, exist_ok=True)
        for stem, outcome in chosen:
            image = cv2.imread(str(image_dir / f"{stem}.png"))
            for idx in outcome["tp"]:
                cv2.polylines(image, [np.round(preds[stem][idx]).astype(np.int32)], True, COLOURS["tp"], 2)
            for idx in outcome["fp"]:
                cv2.polylines(image, [np.round(preds[stem][idx]).astype(np.int32)], True, COLOURS["fp"], 2)
            for idx in outcome["fn"]:
                cv2.polylines(image, [np.round(gts[stem][idx]).astype(np.int32)], True, COLOURS["fn"], 2)
            cv2.imwrite(str(out_dir / kind / f"{stem}.png"), image)
        written[kind] = len(chosen)
    return written


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def write_report(
    run_dir: Path,
    scores: dict[str, Any],
    cfg: DictConfig,
    checkpoint: Path,
    overlay_counts: dict[str, int],
    split_counts: dict[str, int],
) -> Path:
    """Write run_dir/report.md with the main table, size strata, epoch history, and the gate result."""
    primary = float(cfg.eval.primary_iou)
    thresholds = [float(v) for v in cfg.eval.iou_thresholds]
    hung = scores[f"hungarian@{primary}"]
    f1_gate = hung["f1"]
    verdict = "PASS" if f1_gate >= GATE_F1 else "FAIL"

    lines = [
        f"# Phase 0 report: {cfg.exp_id}",
        "",
        f"Checkpoint: `{checkpoint}` (selected by object F1 at IoU {primary}).",
        (f"Validation split: {split_counts['images']} chips "
         f"({split_counts['positive']} positive, {split_counts['negative']} negative). "
         f"Prediction confidence {cfg.eval.conf}."),
        "",
        f"## Gate: object F1 at IoU {primary} >= {GATE_F1}",
        "",
        f"**{verdict}.** Hungarian object F1 at IoU {primary} is {_fmt(f1_gate)}.",
        "",
        "## Object metrics",
        "",
        "| Matching | IoU | Precision | Recall | F1 | TP | FP | FN |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for method in ("hungarian", "greedy"):
        for threshold in thresholds:
            row = scores[f"{method}@{threshold}"]
            lines.append(
                f"| {method} | {threshold} | {_fmt(row['precision'])} | {_fmt(row['recall'])} | "
                f"{_fmt(row['f1'])} | {row['tp']} | {row['fp']} | {row['fn']} |"
            )

    pixel = scores["pixel"]
    lines += [
        "",
        "## Pixel metrics (chip-level union of masks)",
        "",
        "| IoU | Dice | Precision | Recall |",
        "|---|---|---|---|",
        f"| {_fmt(pixel['iou'])} | {_fmt(pixel['dice'])} | {_fmt(pixel['precision'])} | {_fmt(pixel['recall'])} |",
        "",
        f"## Size strata (Hungarian, IoU {primary})",
        "",
        "Recall uses ground-truth size. Precision uses predicted size.",
        "",
        "| Size | TP | FN | Recall | FP | Precision |",
        "|---|---|---|---|---|---|",
    ]
    for name, counts in hung["by_bin"].items():
        tp, fn, fp = counts["tp"], counts["fn"], counts["fp"]
        recall = tp / (tp + fn) if tp + fn else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0
        lines.append(f"| {name} | {tp} | {fn} | {_fmt(recall)} | {fp} | {_fmt(precision)} |")

    metrics_csv = run_dir / "metrics.csv"
    if metrics_csv.exists():
        history = pd.read_csv(metrics_csv)
        lines += [
            "",
            "## Validation history (one row per epoch)",
            "",
            "| Epoch | F1 | Precision | Recall | F1 (IoU low) | F1 (greedy) | Pixel IoU |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in history.itertuples(index=False):
            lines.append(
                f"| {int(r.epoch)} | {_fmt(r.f1)} | {_fmt(r.precision)} | {_fmt(r.recall)} | "
                f"{_fmt(r.f1_iou_low)} | {_fmt(r.f1_greedy)} | {_fmt(r.pixel_iou)} |"
            )

    lines += [
        "",
        "## Overlays",
        "",
        (f"Saved under `visualizations/overlays/`: {overlay_counts.get('tp', 0)} true positive, "
         f"{overlay_counts.get('fp', 0)} false positive, {overlay_counts.get('fn', 0)} false negative. "
         "Green is a matched prediction, red an unmatched prediction, blue an unmatched ground-truth object."),
        "",
        "## Caveats",
        "",
        ("- The ground truth has no rooftop class. Rooftop PV is unlabelled, so rooftop-heavy chips can show "
         "false positives that are real panels."),
        "- Validation is mostly Bayern (88% of validation polygons), so results describe that region most.",
        "- Ultralytics default augmentations (mosaic, flips, colour) are on. They were not changed.",
        "",
    ]
    path = run_dir / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def run_report(cfg: DictConfig, run_dir: Path) -> Path:
    """Evaluate run_dir/checkpoints/best_object_f1.pt and write scores.json, overlays, and report.md."""
    checkpoint = run_dir / "checkpoints" / "best_object_f1.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"No best checkpoint at {checkpoint}. Train first.")
    size = int(cfg.train.imgsz)
    primary = float(cfg.eval.primary_iou)

    scores, gts, preds = evaluate_checkpoint(checkpoint, cfg)
    (run_dir / "scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    overlay_counts = save_overlays(
        gts, preds,
        image_dir=Path(cfg.paths.yolo) / "images" / "val",
        out_dir=run_dir / "visualizations" / "overlays",
        size=size,
        iou_threshold=primary,
        per_kind=10,
        seed=int(cfg.seed),
    )
    positive = sum(1 for polys in gts.values() if polys)
    split_counts = {"images": len(gts), "positive": positive, "negative": len(gts) - positive}
    return write_report(run_dir, scores, cfg, checkpoint, overlay_counts, split_counts)
