"""Unit tests for chip geometry, sampling, labels, and leakage checks (synthetic grids)."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from src.data.chips import (
    TileGrid,
    check_free_space,
    chip_split,
    clip_labels,
    finalize_index,
    owner_tiles,
    positive_offsets,
    sample_negative_offsets,
    stretch_to_uint8,
)

CRS = "EPSG:32632"


def _grid(rows: int = 1200, cols: int = 1200) -> TileGrid:
    return TileGrid(x0=600_000.0, y0=5_400_000.0, rows=rows, cols=cols, crs=CRS)


def test_stretch_maps_reflectance_range_to_uint8() -> None:
    dn = np.array([[[0, 1000, 2000, 9000]]], dtype=np.uint16)  # 0, 0.1, 0.2, 0.9 reflectance
    out = stretch_to_uint8(dn, max_reflectance=0.20)
    assert out.dtype == np.uint8
    assert out.flatten().tolist() == [0, 128, 255, 255]


def test_positive_chip_is_centred_on_point_with_jitter_bounds() -> None:
    grid = _grid()
    centre = np.array([[600_000.0 + 600 * 10, 5_400_000.0 - 600 * 10]])  # pixel (600, 600)
    rng = np.random.default_rng(0)
    offsets = positive_offsets(centre, grid, chip=512, jitter_px=128, rng=rng)
    col, row = offsets[0]
    assert abs((col + 256) - 600) <= 128
    assert abs((row + 256) - 600) <= 128


def test_positive_chip_is_clamped_inside_tile() -> None:
    grid = _grid()
    corner = np.array([[600_000.0 + 5 * 10, 5_400_000.0 - 5 * 10]])  # near top-left
    offsets = positive_offsets(corner, grid, chip=512, jitter_px=0, rng=np.random.default_rng(0))
    assert offsets[0].tolist() == [0, 0]


def test_negative_windows_lie_fully_inside_zone() -> None:
    grid = _grid()
    zone = box(600_000.0, 5_300_000.0, 600_000.0 + 6000.0, 5_400_000.0)  # west part of tile
    offsets = sample_negative_offsets(
        grid, chip=256, n=20, zone=zone, rng=np.random.default_rng(1)
    )
    assert len(offsets) == 20
    for col, row in offsets.tolist():
        assert zone.contains(grid.chip_box(col, row, 256))


def test_clip_labels_keeps_inside_fragments_and_drops_slivers() -> None:
    chip = box(0, 0, 5120, 5120)  # one 512 px chip at 10 m
    polygons = gpd.GeoDataFrame(
        {"area_id": [1, 2, 3]},
        geometry=[
            box(1000, 1000, 2000, 2000),  # fully inside
            box(5100, 1000, 6000, 2000),  # crosses the right edge, 2000 m2 inside
            box(5110, 1000, 5130, 1020),  # tiny sliver (200 m2 inside), below 10 px
        ],
        crs=CRS,
    )
    clipped = clip_labels(polygons, [chip], min_fragment_px=10)
    kept_ids = sorted(area_id for _, area_id, _ in clipped)
    assert kept_ids == [1, 2]


def test_train_chips_overlapping_val_are_dropped() -> None:
    grid = _grid()
    val_chip = grid.chip_box(0, 0, 512)
    train_overlap = grid.chip_box(256, 256, 512)
    train_clear = grid.chip_box(900, 900, 256)

    index = pd.DataFrame(
        {
            "chip_id": ["val", "train_overlap", "train_clear"],
            "tile": ["T", "T", "T"],
            "split": ["val", "train", "train"],
            "col_off": [0, 256, 900],
            "row_off": [0, 256, 900],
            "size_px": [512, 512, 256],
            "keep": [True, True, True],
        }
    )
    assert val_chip.intersects(train_overlap) and not val_chip.intersects(train_clear)
    result = finalize_index(index, {"T": grid})
    assert result.set_index("chip_id")["keep"].to_dict() == {
        "val": True,
        "train_overlap": False,
        "train_clear": True,
    }


def test_free_space_guard_stops_below_threshold(tmp_path) -> None:
    free_gb = check_free_space(tmp_path, min_free_gb=0.0)
    assert free_gb > 0
    with pytest.raises(RuntimeError, match="below chips.min_free_gb"):
        check_free_space(tmp_path, min_free_gb=1e9)


def test_owner_tiles_gives_each_overlap_point_one_owner() -> None:
    # Two footprints overlap between x=10 and x=12. Centres are (6, 5) and (16, 5).
    footprints = {"left": box(0, 0, 12, 10), "right": box(10, 0, 22, 10)}
    polygons = gpd.GeoDataFrame(
        {"area_id": [1, 2, 3, 4]},
        geometry=[
            box(1, 4, 2, 5),        # only in left
            box(10.5, 4, 11, 5),    # overlap, nearer to left centre
            box(11.4, 4, 11.6, 5),  # overlap, nearer to right centre
            box(30, 0, 31, 1),      # outside both footprints
        ],
    )
    assert owner_tiles(polygons, footprints) == {1: "left", 2: "left", 3: "right"}

def test_chip_split_priority_is_test_then_val_then_train() -> None:
    val, test = {"Niedersachsen"}, {"Sachsen-Anhalt"}
    assert chip_split("positive", ["train", "test"], None, val, test) == "test"
    assert chip_split("positive", ["val", "train"], None, val, test) == "val"
    assert chip_split("positive", ["train"], None, val, test) == "train"
    assert chip_split("negative", [], "Sachsen-Anhalt", val, test) == "test"
    assert chip_split("negative", [], "Niedersachsen", val, test) == "val"
    assert chip_split("negative", [], "Bayern", val, test) == "train"


def test_leakage_check_drops_train_and_val_chips_that_overlap_test() -> None:
    grid = _grid()
    index = pd.DataFrame(
        {
            "chip_id": ["test_chip", "val_overlap_test", "train_overlap_test", "val_clear", "train_clear"],
            "tile": ["T"] * 5,
            "split": ["test", "val", "train", "val", "train"],
            "col_off": [0, 256, 256, 900, 1100],
            "row_off": [0, 256, 256, 900, 1100],
            "size_px": [512, 512, 512, 100, 100],
            "keep": [True] * 5,
        }
    )
    result = finalize_index(index, {"T": grid}).set_index("chip_id")["keep"].to_dict()
    assert result == {
        "test_chip": True,
        "val_overlap_test": False,
        "train_overlap_test": False,
        "val_clear": True,
        "train_clear": True,
    }