"""Rasterize YOLO-seg polygon labels into binary semantic masks (Phase 1, Task 15).

The YOLO label files hold normalized polygon vertices. Each file becomes one uint8 mask of shape
(size, size), with 1 inside any ground-truth polygon and 0 elsewhere.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.models.evaluate import load_gt_polygons
from src.utils.metrics import rasterize


def mask_from_polygons(polygons: list[np.ndarray], size: int) -> np.ndarray:
    """Union of pixel-coordinate polygons as a uint8 mask (size, size)."""
    mask = np.zeros((size, size), dtype=np.uint8)
    for polygon in polygons:
        mask |= rasterize(polygon, size).astype(np.uint8)
    return mask


def mask_from_label_file(label_path: Path, size: int) -> np.ndarray:
    """Semantic mask for one chip. An empty or missing label file gives an all-zero mask."""
    return mask_from_polygons(load_gt_polygons(label_path, size), size)
