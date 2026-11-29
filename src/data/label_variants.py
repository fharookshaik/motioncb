"""Training-label variants for Phase 3 (runbook E1 minimum area, E2 points only, E3 learning curves).

Only training labels change. Evaluation (full validation and test) always reads labels/all, the standard
0.25 ha ground truth.

    E1 min_area_ha: training and validation-subset polygons with a full-polygon area below this value (gmpv_splits
                    area_ha, hectares) are dropped from the label files.
    E2 points:      each training polygon becomes one circle of 24 vertices at its representative point. The radius is
                    sqrt(median_training_area / pi), so the circle has the median training area. The circle is clipped
                    to every training chip that contains the point.
    E3 learning_fraction: keep a seeded random fraction of the training positive chips, and the same fraction of
                    the training negative chips. Validation and test lists do not change.

Variant folders written next to the standard ones (see apply_variant):
    images/train_v, labels/train_v   training list when labels change (hard links to images/all)
    images/val_v,   labels/val_v     validation subset when min_area_ha is set
    train.txt, val.txt               rewritten to point at the variant folders
    variant.json                     the variant and the counts it produced (written last; marks the variant as applied)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from shapely.geometry import Polygon, box

from src.data.experiment_data import label_path_for, link_or_copy
from src.data.yolo_export import polygon_to_label_lines

CIRCLE_VERTICES = 24  # E2
POSITIVES_CRS = "EPSG:3035"
VARIANT_FILE = "variant.json"


@dataclass(frozen=True)
class LabelVariant:
    min_area_ha: float | None = None
    points: bool = False
    learning_fraction: float = 1.0
    seed: int = 42

    def __post_init__(self) -> None:
        if self.min_area_ha is not None and not self.min_area_ha > 0:
            raise ValueError(f"min_area_ha must be positive, got {self.min_area_ha}")
        if not 0 < self.learning_fraction <= 1:
            raise ValueError(f"learning_fraction must be in (0, 1], got {self.learning_fraction}")

    @property
    def changes_labels(self) -> bool:
        return self.min_area_ha is not None or self.points

    @property
    def changes_train_list(self) -> bool:
        return self.learning_fraction < 1.0

    @property
    def is_standard(self) -> bool:
        return not (self.changes_labels or self.changes_train_list)

    def describe(self) -> dict[str, Any]:
        return {
            "min_area_ha": self.min_area_ha,
            "points": self.points,
            "learning_fraction": self.learning_fraction,
            "seed": self.seed,
        }


def variant_from_cfg(node: Any) -> LabelVariant:
    """LabelVariant from the `variant` block of protocol_p2.yaml (a DictConfig or a plain dict)."""
    min_area = node.get("min_area_ha")
    return LabelVariant(
        min_area_ha=None if min_area is None else float(min_area),
        points=bool(node.get("points", False)),
        learning_fraction=float(node.get("learning_fraction", 1.0)),
    )


def learning_subset(chips: pd.DataFrame, fraction: float, seed: int) -> list[str]:
    """Seeded random subset of training chips that keeps the positive and negative ratio.

    chips has the columns chip_id and kind ("positive" or other). A fraction of 1 keeps every chip.
    """
    ids = chips[["chip_id", "kind"]].copy()
    ids["chip_id"] = ids["chip_id"].astype(str)
    if fraction >= 1:
        return sorted(ids["chip_id"])
    rng = np.random.default_rng(seed)
    positives = sorted(ids.loc[ids["kind"] == "positive", "chip_id"])
    negatives = sorted(ids.loc[ids["kind"] != "positive", "chip_id"])
    n_pos = round(fraction * len(positives))
    n_neg = round(fraction * len(negatives))
    chosen_pos = rng.choice(np.array(positives, dtype=object), size=n_pos, replace=False)
    chosen_neg = rng.choice(np.array(negatives, dtype=object), size=n_neg, replace=False)
    return sorted(str(c) for c in list(chosen_pos) + list(chosen_neg))


def median_training_area_m2(splits: pd.DataFrame) -> float:
    """Median full-polygon area of the training polygons, in square metres (splits has split and area_ha)."""
    train = splits.loc[splits["split"].astype(str) == "train", "area_ha"].astype(float)
    if train.empty:
        raise ValueError("no training polygons in gmpv_splits")
    return float(train.median() * 10_000.0)


def circle_polygon(x: float, y: float, radius: float, vertices: int = CIRCLE_VERTICES) -> Polygon:
    """Regular polygon with `vertices` corners on a circle around (x, y)."""
    angles = np.linspace(0.0, 2.0 * math.pi, vertices, endpoint=False)
    coords = [(x + radius * math.cos(a), y + radius * math.sin(a)) for a in angles]
    return Polygon(coords)


def chip_box_from_transform(transform: rasterio.Affine, size: int) -> Polygon:
    """Footprint of a north-up chip in its own CRS."""
    x_min = transform.c
    y_max = transform.f
    x_max = x_min + transform.a * size
    y_min = y_max + transform.e * size
    return box(min(x_min, x_max), min(y_min, y_max), max(x_min, x_max), max(y_min, y_max))


def representative_points(polygons: gpd.GeoDataFrame, crs: str) -> pd.DataFrame:
    """One representative point per polygon (area_id, x, y) in `crs`. Polygons are in EPSG:3035."""
    points = gpd.GeoSeries(polygons.geometry.representative_point().to_numpy(), crs=POSITIVES_CRS)
    if crs != POSITIVES_CRS:
        points = points.to_crs(crs)
    return pd.DataFrame(
        {
            "area_id": polygons["area_id"].astype(int).to_numpy(),
            "x": points.x.to_numpy(),
            "y": points.y.to_numpy(),
        }
    )


@dataclass
class LabelSource:
    """Everything needed to rewrite labels for a chip: tile label files, chip size, areas, and polygon points."""

    chips_root: Path
    size: int
    area_ha: dict[int, float]
    polygons: gpd.GeoDataFrame
    radius_m: float | None = None
    _tile_labels: dict[str, gpd.GeoDataFrame] | None = None
    _points: dict[str, pd.DataFrame] | None = None

    def tile_labels(self, tile: str) -> gpd.GeoDataFrame:
        if self._tile_labels is None:
            self._tile_labels = {}
        if tile not in self._tile_labels:
            path = self.chips_root / tile / "chip_labels.parquet"
            self._tile_labels[tile] = gpd.read_parquet(path) if path.exists() else gpd.GeoDataFrame(
                {"chip_id": [], "area_id": [], "geometry": []}, geometry="geometry"
            )
        return self._tile_labels[tile]

    def points_in(self, crs: str) -> pd.DataFrame:
        if self._points is None:
            self._points = {}
        if crs not in self._points:
            self._points[crs] = representative_points(self.polygons, crs)
        return self._points[crs]


def load_label_source(chips_root: Path, processed: Path, size: int) -> LabelSource:
    """Read the polygon table, the area of every polygon, and the E2 radius from the processed folder (read only).

    The E2 radius is sqrt(median training polygon area / pi), in metres.
    """
    splits = pd.read_parquet(processed / "gmpv_splits.parquet")
    polygons = gpd.read_parquet(processed / "gmpv_positives.parquet")[["area_id", "geometry"]]
    radius = math.sqrt(median_training_area_m2(splits) / math.pi)
    return LabelSource(
        chips_root=chips_root,
        size=size,
        area_ha={int(a): float(h) for a, h in zip(splits["area_id"], splits["area_ha"])},
        polygons=polygons,
        radius_m=radius,
    )


def _keep_area(area_id: int, source: LabelSource, min_area_ha: float | None) -> bool:
    if min_area_ha is None:
        return True
    if area_id not in source.area_ha:
        raise KeyError(f"area_id {area_id} has no area in gmpv_splits")
    return source.area_ha[area_id] >= min_area_ha


def chip_label_lines(
    chip_id: str,
    tile: str,
    transform: rasterio.Affine,
    crs: str,
    source: LabelSource,
    min_area_ha: float | None,
    points: bool,
) -> list[str]:
    """YOLO-seg lines for one chip under a variant.

    points=False: the Phase 1 clipped fragments of the chip, minus the polygons below min_area_ha.
    points=True:  one circle per polygon whose representative point lies in the chip (clipped to the chip).
    """
    if not points:
        labels = source.tile_labels(tile)
        rows = labels[labels["chip_id"].astype(str) == chip_id]
        lines: list[str] = []
        for area_id, geom in zip(rows["area_id"], rows.geometry):
            if _keep_area(int(area_id), source, min_area_ha):
                lines.extend(polygon_to_label_lines(geom, transform, source.size))
        return lines

    if source.radius_m is None:
        raise ValueError("points mode needs radius_m (the radius of the median training polygon)")
    footprint = chip_box_from_transform(transform, source.size)
    pts = source.points_in(str(crs))
    minx, miny, maxx, maxy = footprint.bounds
    inside = pts[(pts["x"] >= minx) & (pts["x"] < maxx) & (pts["y"] >= miny) & (pts["y"] < maxy)]
    lines = []
    for area_id, x, y in zip(inside["area_id"], inside["x"], inside["y"]):
        if not _keep_area(int(area_id), source, min_area_ha):
            continue
        clipped = circle_polygon(float(x), float(y), source.radius_m).intersection(footprint)
        if clipped.is_empty:
            continue
        lines.extend(polygon_to_label_lines(clipped, transform, source.size))
    return lines


def write_variant_labels(
    entries: pd.DataFrame,
    out_dir: Path,
    source: LabelSource,
    min_area_ha: float | None,
    points: bool,
) -> dict[str, int]:
    """Write one label file per chip in entries (columns chip_id, tile). Returns chips, lines, and positive chips."""
    out_dir.mkdir(parents=True, exist_ok=True)
    chips = polygons_written = positive_chips = 0
    for row in entries.sort_values("tile").itertuples(index=False):
        chip_id, tile = str(row.chip_id), str(row.tile)
        with rasterio.open(source.chips_root / tile / f"{chip_id}.tif") as src:
            transform, crs = src.transform, src.crs.to_string()
        lines = chip_label_lines(chip_id, tile, transform, crs, source, min_area_ha, points)
        text = "\n".join(lines) + ("\n" if lines else "")
        (out_dir / f"{chip_id}.txt").write_text(text, encoding="utf-8")
        chips += 1
        polygons_written += len(lines)
        positive_chips += int(bool(lines))
    return {"chips": chips, "label_lines": polygons_written, "positive_chips": positive_chips}


def _read_list(path: Path) -> list[str]:
    return [Path(line.strip()).stem for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_list(path: Path, paths: list[Path]) -> None:
    path.write_text("\n".join(str(p) for p in paths) + "\n", encoding="utf-8")


def apply_variant(
    yolo_root: Path,
    variant: LabelVariant,
    index: pd.DataFrame,
    source: LabelSource,
) -> dict[str, Any]:
    """Apply a variant to a standard experiment dataset folder (built by build_exp_dataset).

    index needs chip_id, tile, kind. Reads train.txt and val.txt (standard), writes the variant folders and rewrites
    the lists. Writes variant.json last, so a crash part way leaves the variant unapplied and it is run again.
    """
    images_all = yolo_root / "images" / "all"
    info = index.assign(chip_id=index["chip_id"].astype(str)).set_index("chip_id")
    train_ids = _read_list(yolo_root / "train.txt")
    val_ids = _read_list(yolo_root / "val.txt")

    if variant.changes_train_list:
        frame = info.loc[train_ids].reset_index()[["chip_id", "kind"]]
        train_ids = learning_subset(frame, variant.learning_fraction, variant.seed)
        _write_list(yolo_root / "train.txt", [images_all / f"{c}.png" for c in train_ids])

    report: dict[str, Any] = {"variant": variant.describe(), "train_chips": len(train_ids), "val_chips": len(val_ids)}
    if variant.changes_labels:
        train_entries = info.loc[train_ids, ["tile"]].reset_index()
        for chip_id in train_ids:
            link_or_copy(images_all / f"{chip_id}.png", yolo_root / "images" / "train_v" / f"{chip_id}.png")
        report["train_labels"] = write_variant_labels(
            train_entries, yolo_root / "labels" / "train_v", source, variant.min_area_ha, variant.points
        )
        _write_list(yolo_root / "train.txt", [yolo_root / "images" / "train_v" / f"{c}.png" for c in train_ids])

    if variant.min_area_ha is not None:
        val_entries = info.loc[val_ids, ["tile"]].reset_index()
        for chip_id in val_ids:
            link_or_copy(images_all / f"{chip_id}.png", yolo_root / "images" / "val_v" / f"{chip_id}.png")
        report["val_labels"] = write_variant_labels(
            val_entries, yolo_root / "labels" / "val_v", source, variant.min_area_ha, points=False
        )
        _write_list(yolo_root / "val.txt", [yolo_root / "images" / "val_v" / f"{c}.png" for c in val_ids])

    report["train_polygons"] = label_lines_in_list(yolo_root / "train.txt")
    report["val_polygons"] = label_lines_in_list(yolo_root / "val.txt")
    report["radius_m"] = source.radius_m
    (yolo_root / VARIANT_FILE).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def label_lines_in_list(list_path: Path) -> int:
    """Polygon lines in the label files of a dataset list (uses label_path_for to find each label)."""
    total = 0
    for line in list_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        label = label_path_for(Path(line.strip()))
        if label.exists():
            total += sum(1 for row in label.read_text(encoding="utf-8").splitlines() if row.strip())
    return total
