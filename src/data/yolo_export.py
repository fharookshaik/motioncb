"""Export master chips and labels to the YOLO segmentation layout.

Each chip becomes a PNG image (the GeoTIFF stays the master copy). Each positive polygon
becomes one label line: class index, then the normalized polygon vertices, all in chip pixels
(x right, y down, divided by the chip size). Negative chips get an empty label file.

Layout written under cfg.paths.yolo:
    images/{train,val}/<chip_id>.png
    labels/{train,val}/<chip_id>.txt
    dataset.yaml

Polygon holes are ignored. Each part of a MultiPolygon gets its own line.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from shapely.geometry.base import BaseGeometry

CLASS_NAMES = {0: "gmpv"}
SPLITS = ("train", "val", "test")


def normalize_coords(pixels_xy: np.ndarray, size: int) -> np.ndarray:
    """Pixel (x, y) coordinates to normalized coordinates in [0, 1], clipped to the chip."""
    return np.clip(np.asarray(pixels_xy, dtype=float) / float(size), 0.0, 1.0)


def denormalize_coords(normalized_xy: np.ndarray, size: int) -> np.ndarray:
    """Normalized coordinates back to chip pixels."""
    return np.asarray(normalized_xy, dtype=float) * float(size)


def polygon_to_label_lines(
    geom: BaseGeometry,
    transform: rasterio.Affine,
    size: int,
    class_id: int = 0,
    min_points: int = 3,
) -> list[str]:
    """Return one YOLO-seg line per polygon part.

    Args:
        geom: polygon or multipolygon in the same CRS as the chip.
        transform: chip GeoTIFF transform (pixel to map). Pixels are square and north-up.
        size: chip size in pixels.
        class_id: YOLO class index.
        min_points: parts with fewer vertices are skipped.
    """
    parts = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
    lines: list[str] = []
    for part in parts:
        if part.is_empty or part.geom_type != "Polygon":
            continue
        ring = np.asarray(part.exterior.coords)[:-1]  # drop the repeated closing vertex
        cols = (ring[:, 0] - transform.c) / transform.a
        rows = (ring[:, 1] - transform.f) / transform.e
        if len(ring) < min_points:
            continue
        normalized = normalize_coords(np.column_stack([cols, rows]), size)
        values = " ".join(f"{v:.6f}" for v in normalized.ravel())
        lines.append(f"{class_id} {values}")
    return lines


def parse_label_line(line: str) -> tuple[int, np.ndarray]:
    """Parse one YOLO-seg line into (class_id, normalized vertices with shape (n, 2))."""
    numbers = line.split()
    class_id = int(numbers[0])
    values = np.array([float(v) for v in numbers[1:]])
    return class_id, values.reshape(-1, 2)


def export_chips(
    chips_root: Path,
    yolo_root: Path,
    size: int,
) -> dict[str, dict[str, int]]:
    """Write PNG images, label files, and dataset.yaml for every kept chip.

    Reads chips_root/chips_index.parquet (rows with keep=True) and each tile's
    chip_labels.parquet, which holds labels in the tile CRS, the same CRS as the chip GeoTIFF.

    Returns counts per split: images, positive chips, label lines.
    """
    index = pd.read_parquet(chips_root / "chips_index.parquet")
    index = index[index["keep"].astype(bool)]
    counts = {split: {"images": 0, "positive_chips": 0, "label_lines": 0} for split in SPLITS}
    for split in SPLITS:
        (yolo_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    for tile, group in index.groupby("tile"):
        label_path = chips_root / tile / "chip_labels.parquet"
        geoms_by_chip: dict[str, list[BaseGeometry]] = {}
        if label_path.exists():
            labels = gpd.read_parquet(label_path)
            for chip_id, geom in zip(labels["chip_id"], labels.geometry):
                geoms_by_chip.setdefault(str(chip_id), []).append(geom)

        for row in group.itertuples(index=False):
            chip_id = str(row.chip_id)
            split = str(row.split)
            with rasterio.open(chips_root / tile / f"{chip_id}.tif") as src:
                rgb = src.read()  # (3, H, W) uint8
                transform = src.transform
            Image.fromarray(np.transpose(rgb, (1, 2, 0)), mode="RGB").save(
                yolo_root / "images" / split / f"{chip_id}.png"
            )
            lines: list[str] = []
            for geom in geoms_by_chip.get(chip_id, []):
                lines.extend(polygon_to_label_lines(geom, transform, size))
            text = "\n".join(lines) + ("\n" if lines else "")
            (yolo_root / "labels" / split / f"{chip_id}.txt").write_text(text, encoding="utf-8")

            counts[split]["images"] += 1
            counts[split]["positive_chips"] += int(bool(lines))
            counts[split]["label_lines"] += len(lines)

    dataset = {
        "path": str(yolo_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": CLASS_NAMES,
    }
    (yolo_root / "dataset.yaml").write_text(
        OmegaConf.to_yaml(OmegaConf.create(dataset)), encoding="utf-8"
    )
    return counts


def export_from_config(cfg: DictConfig) -> dict[str, dict[str, int]]:
    """Run export_chips with the paths and chip size from the Hydra config."""
    return export_chips(Path(cfg.paths.chips), Path(cfg.paths.yolo), int(cfg.chips.size_px))
