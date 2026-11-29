"""Training-label variants (E1 minimum area, E2 points, E3 learning fraction) on synthetic chips only."""

from __future__ import annotations

import json
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import Affine
from shapely.geometry import box

from src.data.label_variants import (
    LabelSource,
    LabelVariant,
    apply_variant,
    chip_label_lines,
    circle_polygon,
    learning_subset,
    median_training_area_m2,
    write_variant_labels,
)

SIZE = 16
PIXEL = 10.0
X0, Y0 = 4_000_000.0, 3_000_000.0  # chip upper-left corner, EPSG:3035 (tile CRS in these tests)
CHIP_EXTENT = SIZE * PIXEL  # 160 m


def _write_chip(path: Path) -> rasterio.Affine:
    transform = Affine(PIXEL, 0.0, X0, 0.0, -PIXEL, Y0)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path, "w", driver="GTiff", height=SIZE, width=SIZE, count=3, dtype="uint8",
        crs="EPSG:3035", transform=transform,
    ) as dst:
        dst.write(np.zeros((3, SIZE, SIZE), dtype=np.uint8))
    return transform


def _square(x_min: float, y_min: float, side: float):
    return box(x_min, y_min, x_min + side, y_min + side)


@pytest.fixture()
def synthetic(tmp_path: Path) -> dict:
    """One tile T with one chip C1 holding a 0.36 ha and a 1.0 ha fragment, plus a polygon whose point is off-chip."""
    chips_root = tmp_path / "chips"
    _write_chip(chips_root / "T" / "C1.tif")
    small = _square(X0 + 20, Y0 - 80, 60)  # 3600 m2 = 0.36 ha, representative point (X0+50, Y0-50)
    large = _square(X0 + 30, Y0 - 150, 100)  # 10000 m2 = 1.0 ha, representative point (X0+80, Y0-100)
    labels = gpd.GeoDataFrame(
        {"chip_id": ["C1", "C1"], "area_id": [1, 2], "geometry": [small, large]}, crs="EPSG:3035"
    )
    labels.to_parquet(chips_root / "T" / "chip_labels.parquet", index=False)

    off_chip = _square(X0 + 900, Y0 - 900, 100)  # full polygon far from C1, point outside the chip
    polygons = gpd.GeoDataFrame(
        {
            "area_id": [1, 2, 3],
            "geometry": [small, large, off_chip],
        },
        crs="EPSG:3035",
    )
    source = LabelSource(
        chips_root=chips_root,
        size=SIZE,
        area_ha={1: 0.36, 2: 1.0, 3: 0.5},
        polygons=polygons,
        radius_m=10.0,
    )
    return {"chips_root": chips_root, "source": source, "tif": chips_root / "T" / "C1.tif"}


def _transform_of(path: Path) -> rasterio.Affine:
    with rasterio.open(path) as src:
        return src.transform


def test_learning_subset_keeps_ratio_and_is_repeatable() -> None:
    chips = pd.DataFrame(
        {"chip_id": [f"p{n}" for n in range(200)] + [f"n{n}" for n in range(300)],
         "kind": ["positive"] * 200 + ["negative"] * 300}
    )
    first = learning_subset(chips, 0.25, seed=42)
    assert first == learning_subset(chips, 0.25, seed=42)
    assert sum(c.startswith("p") for c in first) == 50
    assert sum(c.startswith("n") for c in first) == 75
    assert learning_subset(chips, 1.0, seed=42) == sorted(chips["chip_id"])


def test_variant_validation_and_flags() -> None:
    standard = LabelVariant()
    assert standard.is_standard and not standard.changes_labels and not standard.changes_train_list
    assert LabelVariant(min_area_ha=0.5).changes_labels
    assert LabelVariant(points=True).changes_labels
    assert LabelVariant(learning_fraction=0.25).changes_train_list
    with pytest.raises(ValueError):
        LabelVariant(min_area_ha=0.0)
    with pytest.raises(ValueError):
        LabelVariant(learning_fraction=0.0)
    with pytest.raises(ValueError):
        LabelVariant(learning_fraction=1.5)


def test_median_training_area_uses_only_train_polygons() -> None:
    splits = pd.DataFrame({"split": ["train", "train", "train", "val"], "area_ha": [0.2, 0.4, 0.6, 50.0]})
    assert median_training_area_m2(splits) == pytest.approx(4000.0)


def test_circle_has_24_vertices_and_the_radius() -> None:
    circle = circle_polygon(100.0, 200.0, 10.0)
    assert len(circle.exterior.coords) - 1 == 24
    assert circle.area == pytest.approx(24 / 2 * 10.0**2 * math.sin(2 * math.pi / 24), rel=1e-6)
    assert circle.centroid.x == pytest.approx(100.0, abs=1e-6)


def test_min_area_drops_small_fragments_only(synthetic: dict) -> None:
    transform = _transform_of(synthetic["tif"])
    source = synthetic["source"]
    standard = chip_label_lines("C1", "T", transform, "EPSG:3035", source, None, points=False)
    filtered = chip_label_lines("C1", "T", transform, "EPSG:3035", source, 0.5, points=False)
    assert len(standard) == 2
    assert len(filtered) == 1
    assert filtered[0].startswith("0 ")


def test_points_mode_one_circle_per_polygon_inside_the_chip(synthetic: dict) -> None:
    transform = _transform_of(synthetic["tif"])
    source = synthetic["source"]
    lines = chip_label_lines("C1", "T", transform, "EPSG:3035", source, None, points=True)
    # polygons 1 and 2 have representative points inside C1. Polygon 3 is outside, so it has no circle.
    assert len(lines) == 2
    values = np.array([float(v) for v in lines[0].split()[1:]]).reshape(-1, 2)
    assert len(values) >= 3
    assert np.all((values >= 0) & (values <= 1))


def test_points_mode_respects_min_area(synthetic: dict) -> None:
    transform = _transform_of(synthetic["tif"])
    lines = chip_label_lines("C1", "T", transform, "EPSG:3035", synthetic["source"], 0.5, points=True)
    assert len(lines) == 1


def test_write_variant_labels_writes_one_file_per_chip(synthetic: dict, tmp_path: Path) -> None:
    entries = pd.DataFrame({"chip_id": ["C1"], "tile": ["T"]})
    out = tmp_path / "labels_v"
    counts = write_variant_labels(entries, out, synthetic["source"], min_area_ha=0.5, points=False)
    assert counts == {"chips": 1, "label_lines": 1, "positive_chips": 1}
    assert len((out / "C1.txt").read_text(encoding="utf-8").strip().splitlines()) == 1


def _dataset(root: Path, chip_ids: list[str]) -> None:
    (root / "images" / "all").mkdir(parents=True, exist_ok=True)
    for chip in chip_ids:
        (root / "images" / "all" / f"{chip}.png").write_bytes(b"png")
    (root / "train.txt").write_text("\n".join(str(root / "images" / "all" / f"{c}.png") for c in chip_ids) + "\n")
    (root / "val.txt").write_text("\n".join(str(root / "images" / "all" / f"{c}.png") for c in chip_ids) + "\n")


def test_apply_min_area_writes_variant_folders_and_rewrites_lists(synthetic: dict, tmp_path: Path) -> None:
    root = tmp_path / "exp"
    _dataset(root, ["C1"])
    index = pd.DataFrame({"chip_id": ["C1"], "tile": ["T"], "kind": ["positive"]})
    report = apply_variant(root, LabelVariant(min_area_ha=0.5), index, synthetic["source"])
    assert (root / "labels" / "train_v" / "C1.txt").exists()
    assert (root / "labels" / "val_v" / "C1.txt").exists()
    assert Path((root / "train.txt").read_text().strip()).parent.name == "train_v"
    assert report["train_polygons"] == 1
    assert json.loads((root / "variant.json").read_text())["variant"]["min_area_ha"] == 0.5


def test_apply_learning_fraction_keeps_standard_labels(synthetic: dict, tmp_path: Path) -> None:
    root = tmp_path / "exp"
    chips = [f"p{n}" for n in range(8)]
    _dataset(root, chips)
    index = pd.DataFrame({"chip_id": chips, "tile": "T", "kind": ["positive"] * 4 + ["negative"] * 4})
    report = apply_variant(root, LabelVariant(learning_fraction=0.5), index, synthetic["source"])
    assert report["train_chips"] == 4
    assert not (root / "labels" / "train_v").exists()
    assert len((root / "train.txt").read_text().strip().splitlines()) == 4
    assert len((root / "val.txt").read_text().strip().splitlines()) == 8


def test_synthetic_source_areas_match_polygons(synthetic: dict) -> None:
    source: LabelSource = synthetic["source"]
    assert set(source.area_ha) == {int(a) for a in source.polygons["area_id"]}
