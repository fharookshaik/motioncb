"""YOLO-seg export: coordinate normalization, label lines, and the file layout."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.transform import from_origin
from shapely.geometry import MultiPolygon, box

from src.data.yolo_export import (
    denormalize_coords,
    export_chips,
    normalize_coords,
    parse_label_line,
    polygon_to_label_lines,
)

CRS = "EPSG:32632"
SIZE = 512
TRANSFORM = from_origin(600_000.0, 5_400_000.0, 10.0, 10.0)


def test_normalize_then_denormalize_round_trips() -> None:
    pixels = np.array([[0.0, 0.0], [100.5, 200.25], [512.0, 511.0]])
    back = denormalize_coords(normalize_coords(pixels, SIZE), SIZE)
    np.testing.assert_allclose(back, pixels, atol=1e-3)


def test_normalize_clips_to_chip() -> None:
    out = normalize_coords(np.array([[-5.0, 600.0]]), SIZE)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_square_becomes_expected_label_line() -> None:
    # Pixels x 100..200 and rows 100..200 (10 m pixels, north-up grid).
    square = box(601_000.0, 5_398_000.0, 602_000.0, 5_399_000.0)
    lines = polygon_to_label_lines(square, TRANSFORM, SIZE)
    assert len(lines) == 1
    class_id, coords = parse_label_line(lines[0])
    assert class_id == 0
    pixels = denormalize_coords(coords, SIZE)
    assert set(map(tuple, np.round(pixels).astype(int))) == {
        (100, 100), (200, 100), (200, 200), (100, 200)
    }


def test_multipolygon_gives_one_line_per_part() -> None:
    parts = MultiPolygon([box(601_000, 5_398_000, 601_500, 5_398_500), box(603_000, 5_398_000, 603_500, 5_398_500)])
    assert len(polygon_to_label_lines(parts, TRANSFORM, SIZE)) == 2


def _write_chip(path: Path) -> None:
    data = np.full((3, SIZE, SIZE), 80, dtype=np.uint8)
    with rasterio.open(
        path, "w", driver="GTiff", dtype="uint8", count=3, height=SIZE, width=SIZE,
        crs=CRS, transform=TRANSFORM,
    ) as dst:
        dst.write(data)


def test_export_writes_images_labels_and_dataset_yaml(tmp_path: Path) -> None:
    chips = tmp_path / "chips"
    tile_dir = chips / "TEST"
    tile_dir.mkdir(parents=True)
    _write_chip(tile_dir / "TEST_positive_00000.tif")
    _write_chip(tile_dir / "TEST_negative_00000.tif")
    _write_chip(tile_dir / "TEST_negative_00001.tif")

    index = pd.DataFrame(
        {
            "chip_id": ["TEST_positive_00000", "TEST_negative_00000", "TEST_negative_00001"],
            "tile": ["TEST", "TEST", "TEST"],
            "kind": ["positive", "negative", "negative"],
            "split": ["train", "val", "train"],
            "keep": [True, True, False],
        }
    )
    index.to_parquet(chips / "chips_index.parquet", index=False)
    labels = gpd.GeoDataFrame(
        {"chip_id": ["TEST_positive_00000"], "area_id": [7]},
        geometry=[box(601_000.0, 5_398_000.0, 602_000.0, 5_399_000.0)],
        crs=CRS,
    )
    labels.to_parquet(tile_dir / "chip_labels.parquet", index=False)

    yolo = tmp_path / "yolo"
    counts = export_chips(chips, yolo, SIZE)

    assert counts["train"] == {"images": 1, "positive_chips": 1, "label_lines": 1}
    assert counts["val"] == {"images": 1, "positive_chips": 0, "label_lines": 0}
    assert (yolo / "images" / "train" / "TEST_positive_00000.png").exists()
    assert not (yolo / "images" / "train" / "TEST_negative_00001.png").exists()  # keep=False

    positive_label = (yolo / "labels" / "train" / "TEST_positive_00000.txt").read_text()
    assert positive_label.startswith("0 ") and positive_label.count("\n") == 1
    assert (yolo / "labels" / "val" / "TEST_negative_00000.txt").read_text() == ""

    dataset = yaml.safe_load((yolo / "dataset.yaml").read_text())
    assert dataset["names"] == {0: "gmpv"}
    for key in ("train", "val"):
        assert (Path(dataset["path"]) / dataset[key]).is_dir()
