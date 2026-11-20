"""Pixel and object metrics for chip-level instance segmentation.

Object metrics match predicted and ground-truth masks at a fixed IoU threshold.
The primary method is Hungarian matching (scipy linear_sum_assignment) on the full IoU matrix.
Greedy matching (COCO style: best pairs first) is a secondary column.

Unmatched predictions are false positives. Unmatched ground-truth objects are false negatives.
Size strata use the ground-truth area for true positives and false negatives, and the
prediction area for false positives: small under 1 ha, medium 1 to 5 ha, large over 5 ha.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

PIXEL_HA = 100.0 / 10_000.0  # 10 m x 10 m pixel in hectares
SIZE_BINS_HA = {"small": (0.0, 1.0), "medium": (1.0, 5.0), "large": (5.0, float("inf"))}


def rasterize(vertices_px: np.ndarray, size: int) -> np.ndarray:
    """Binary mask (size x size) of one polygon given pixel vertices with shape (n, 2)."""
    mask = np.zeros((size, size), dtype=np.uint8)
    points = np.round(np.asarray(vertices_px, dtype=float)).astype(np.int32)
    cv2.fillPoly(mask, [points], 1)
    return mask.astype(bool)


def iou_matrix(gt_masks: list[np.ndarray], pred_masks: list[np.ndarray]) -> np.ndarray:
    """IoU between every ground-truth mask (rows) and every prediction (columns)."""
    if not gt_masks or not pred_masks:
        return np.zeros((len(gt_masks), len(pred_masks)))
    gt = np.stack([m.ravel() for m in gt_masks]).astype(np.float32)
    pred = np.stack([m.ravel() for m in pred_masks]).astype(np.float32)
    inter = gt @ pred.T
    union = gt.sum(axis=1)[:, None] + pred.sum(axis=1)[None, :] - inter
    return inter / np.maximum(union, 1.0)


def match(iou: np.ndarray, iou_threshold: float, method: str = "hungarian") -> list[tuple[int, int]]:
    """Return (gt_index, pred_index) pairs whose IoU is at least iou_threshold."""
    if iou.size == 0:
        return []
    if method == "hungarian":
        rows, cols = linear_sum_assignment(-iou)
        pairs = list(zip(rows.tolist(), cols.tolist()))
    elif method == "greedy":
        pairs = []
        used_gt: set[int] = set()
        used_pred: set[int] = set()
        for flat in np.argsort(-iou, axis=None):
            g, p = np.unravel_index(flat, iou.shape)
            if iou[g, p] < iou_threshold:
                break
            if g in used_gt or p in used_pred:
                continue
            pairs.append((int(g), int(p)))
            used_gt.add(int(g))
            used_pred.add(int(p))
    else:
        raise ValueError(f"Unknown matching method: {method}")
    return [(g, p) for g, p in pairs if iou[g, p] >= iou_threshold]


@dataclass
class Counts:
    """Object counts. Keeps per-size-bin true positives, false positives, and false negatives."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    by_bin: dict[str, dict[str, int]] = field(
        default_factory=lambda: {b: {"tp": 0, "fp": 0, "fn": 0} for b in SIZE_BINS_HA}
    )

    def add(self, other: Counts) -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn
        for name in SIZE_BINS_HA:
            for key in ("tp", "fp", "fn"):
                self.by_bin[name][key] += other.by_bin[name][key]

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0


def size_bin(area_ha: float) -> str:
    for name, (low, high) in SIZE_BINS_HA.items():
        if low <= area_ha < high:
            return name
    return "large"


def score_chip(
    gt_masks: list[np.ndarray],
    pred_masks: list[np.ndarray],
    iou_threshold: float,
    method: str = "hungarian",
) -> Counts:
    """Object counts for one chip, with size-bin breakdown."""
    return score_from_iou(gt_masks, pred_masks, iou_matrix(gt_masks, pred_masks), iou_threshold, method)


def score_from_iou(
    gt_masks: list[np.ndarray],
    pred_masks: list[np.ndarray],
    iou: np.ndarray,
    iou_threshold: float,
    method: str = "hungarian",
) -> Counts:
    """Object counts for one chip from a precomputed IoU matrix (rows: ground truth, columns: predictions)."""
    pairs = match(iou, iou_threshold, method)
    matched_gt = {g for g, _ in pairs}
    matched_pred = {p for _, p in pairs}

    counts = Counts(tp=len(pairs), fp=len(pred_masks) - len(matched_pred), fn=len(gt_masks) - len(matched_gt))
    for g, mask in enumerate(gt_masks):
        name = size_bin(float(mask.sum()) * PIXEL_HA)
        key = "tp" if g in matched_gt else "fn"
        counts.by_bin[name][key] += 1
    for p, mask in enumerate(pred_masks):
        if p not in matched_pred:
            counts.by_bin[size_bin(float(mask.sum()) * PIXEL_HA)]["fp"] += 1
    return counts


def pixel_counts(gt_mask: np.ndarray, pred_mask: np.ndarray) -> dict[str, float]:
    """Pixel true positives, false positives, and false negatives for one chip.

    Sum these over chips, then pass the totals to pixel_scores.
    """
    tp = float(np.logical_and(gt_mask, pred_mask).sum())
    fp = float(np.logical_and(~gt_mask, pred_mask).sum())
    fn = float(np.logical_and(gt_mask, ~pred_mask).sum())
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def pixel_scores(tp: float, fp: float, fn: float) -> dict[str, float]:
    """IoU, Dice, precision, and recall from summed pixel counts."""
    union = tp + fp + fn
    return {
        "iou": tp / union if union else 0.0,
        "dice": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
    }
