"""Oracle diagnostic for the connected-component instance step (runbook T1.1). CPU only.

For each chip of the validation and test splits:
    1. Rasterize the ground-truth union of all polygons in the chip into a perfect probability map (1 inside, 0 outside).
    2. Run the Phase 1 instance step on it (src/models/semantic_train.probability_to_polygons, threshold 0.5,
       fragments under chips.min_fragment_px pixels dropped).
    3. Score the instances against the ground-truth instances with the same object metrics as the bake-off.

The result is the best F1 that connected components can reach with perfect pixel masks. Any gap between this
and the semantic models in the bake-off comes from the instance step, not from the masks.

Writes experiments/phase1_bakeoff/instance_oracle.md and instance_oracle.json (read only from data/yolo_p1).

    uv run python scripts/instance_oracle.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.models.evaluate import load_gt_polygons, score_dataset
from src.models.semantic_train import probability_to_polygons
from src.utils.metrics import rasterize

YOLO_ROOT = REPO / "data" / "yolo_p1"
OUT_DIR = REPO / "experiments" / "phase1_bakeoff"
SIZE = 512
THRESHOLD = 0.5
IOU_THRESHOLDS = [0.3, 0.5]


def oracle_split(split: str, min_pixels: int) -> dict:
    images = sorted((YOLO_ROOT / "images" / split).glob("*.png"))
    gts: dict[str, list[np.ndarray]] = {}
    preds: dict[str, list[np.ndarray]] = {}
    for path in images:
        polygons = load_gt_polygons(YOLO_ROOT / "labels" / split / f"{path.stem}.txt", SIZE)
        gts[path.stem] = polygons
        if not polygons:
            preds[path.stem] = []
            continue
        union = np.zeros((SIZE, SIZE), dtype=np.float32)
        for polygon in polygons:
            union = np.maximum(union, rasterize(polygon, SIZE).astype(np.float32))
        preds[path.stem] = probability_to_polygons(union, THRESHOLD, min_pixels)
    scores = score_dataset(gts, preds, SIZE, IOU_THRESHOLDS)
    primary = scores["hungarian@0.5"]
    return {
        "chips": len(images),
        "ground_truth_instances": int(sum(len(v) for v in gts.values())),
        "predicted_instances": int(sum(len(v) for v in preds.values())),
        "f1_iou05": round(primary["f1"], 4),
        "precision_iou05": round(primary["precision"], 4),
        "recall_iou05": round(primary["recall"], 4),
        "f1_iou03": round(scores["hungarian@0.3"]["f1"], 4),
        "f1_greedy_iou05": round(scores["greedy@0.5"]["f1"], 4),
        "pixel_iou": round(scores["pixel"]["iou"], 4),
    }


def main() -> int:
    cfg = OmegaConf.load(REPO / "configs" / "phase0_baseline.yaml")
    min_pixels = int(cfg.chips.min_fragment_px)
    results = {split: oracle_split(split, min_pixels) for split in ("val", "test")}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "instance_oracle.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "# Instance oracle (T1.1): connected components on perfect ground-truth masks",
        "",
        ("Each chip's ground-truth union is the probability map (1 inside, 0 outside). The Phase 1 instance step "
        f"(threshold {THRESHOLD}, fragments under {min_pixels} px dropped) splits it into instances. Scores use the "
        "bake-off metrics: Hungarian matching at IoU 0.5 (primary), IoU 0.3, and greedy."),
        "",
        "| split | chips | GT instances | predicted instances | F1@0.5 | recall@0.5 | precision@0.5 | F1@0.3 | greedy F1@0.5 | pixel IoU |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for split in ("val", "test"):
        r = results[split]
        lines.append(
            f"| {split} | {r['chips']} | {r['ground_truth_instances']} | {r['predicted_instances']} | "
            f"{r['f1_iou05']} | {r['recall_iou05']} | {r['precision_iou05']} | {r['f1_iou03']} | "
            f"{r['f1_greedy_iou05']} | {r['pixel_iou']} |"
        )
    lines += [
        "",
        ("Reading: this is the ceiling of the connected-component step. Recall well below 1 with perfect masks means "
        "touching installations merge into one component."),
    ]
    (OUT_DIR / "instance_oracle.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
