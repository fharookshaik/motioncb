"""Score a trained checkpoint on a named split, and summarise the scores for result.json.

Used by scripts/run_experiment.py, so every experiment reports the same metrics that the Phase 1 bake-off
reported (Hungarian matching at the primary IoU, plus IoU 0.3, greedy, pixel scores, and size bins).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig

from src.data.experiment_data import label_path_for, read_split_list
from src.models.adapters import build_model
from src.models.evaluate import load_gt_polygons, predict_polygons, score_dataset
from src.models.semantic_train import ChipDataset, evaluate_split

MODEL_SPECS: dict[str, dict[str, str]] = {
    "yolo11s_seg": {"kind": "yolo", "weights": "yolo11s-seg.pt"},
    "yolo11m_seg": {"kind": "yolo", "weights": "yolo11m-seg.pt"},
    "segformer_b0": {"kind": "semantic", "arch": "segformer_b0"},
    "segformer_b1": {"kind": "semantic", "arch": "segformer_b1"},
    "unetpp_convnext_tiny": {"kind": "semantic", "arch": "unetpp_convnext_tiny"},
    "unetpp_efficientnetv2_s": {"kind": "semantic", "arch": "unetpp_efficientnetv2_s"},
}


def model_spec(name: str) -> dict[str, str]:
    if name not in MODEL_SPECS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODEL_SPECS)}")
    return MODEL_SPECS[name]


def score_split(spec: dict[str, str], checkpoint: Path, yolo_root: Path, split: str, cfg: DictConfig) -> dict[str, Any]:
    """Object and pixel scores of one checkpoint on one split list (for example 'test' or 'full_val')."""
    size = int(cfg.train.imgsz)
    thresholds = [float(v) for v in cfg.eval.iou_thresholds]
    if spec["kind"] == "yolo":
        from ultralytics import YOLO

        model = YOLO(str(checkpoint))
        images = read_split_list(yolo_root, split)
        preds = predict_polygons(model, images, float(cfg.eval.conf), size)
        gts = {p.stem: load_gt_polygons(label_path_for(p), size) for p in images}
        return score_dataset(gts, preds, size, thresholds)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = build_model(spec["arch"], pretrained=False)
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"])
    net.to(device)
    scores, _, _ = evaluate_split(net, ChipDataset(yolo_root, split, size, augment=False), device, cfg)
    return scores


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _prf(tp: float, fp: float, fn: float) -> dict[str, float]:
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    return {"precision": precision, "recall": recall, "f1": _ratio(2 * precision * recall, precision + recall)}


def summarise(scores: dict[str, Any], primary_iou: float) -> dict[str, Any]:
    """Flat summary of one scores dict, with per-size-bin precision, recall, and F1 (Hungarian, primary IoU)."""
    primary_key = f"hungarian@{primary_iou}"
    primary = scores[primary_key]
    other_key = next(k for k in scores if k.startswith("hungarian@") and k != primary_key)
    greedy = scores[f"greedy@{primary_iou}"]
    pixel = scores["pixel"]
    bins = {
        name: {"tp": c["tp"], "fp": c["fp"], "fn": c["fn"], **_prf(c["tp"], c["fp"], c["fn"])}
        for name, c in primary["by_bin"].items()
    }
    return {
        "f1_iou05": round(primary["f1"], 6),
        "precision_iou05": round(primary["precision"], 6),
        "recall_iou05": round(primary["recall"], 6),
        "tp": primary["tp"],
        "fp": primary["fp"],
        "fn": primary["fn"],
        "f1_iou03": round(scores[other_key]["f1"], 6),
        "f1_greedy_iou05": round(greedy["f1"], 6),
        "pixel_iou": round(pixel["iou"], 6),
        "pixel_dice": round(pixel["dice"], 6),
        "pixel_precision": round(pixel["precision"], 6),
        "pixel_recall": round(pixel["recall"], 6),
        "size_bins": bins,
    }
