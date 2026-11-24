"""Tests for cloud masking, median compositing, and block layout (no network)."""

from types import SimpleNamespace

import numpy as np

from src.data.composites import (
    OUTPUT_SCALE,
    block_windows,
    composite_block,
    scenes_for_tile,
    tile_of,
    valid_mask,
)

VEGETATION, WATER, CLOUD = 4, 6, 9


def _item(item_id: str, cloud: float, when: str):  # type: ignore[no-untyped-def]
    from datetime import datetime

    return SimpleNamespace(
        id=item_id,
        properties={"eo:cloud_cover": cloud},
        datetime=datetime.fromisoformat(when),
    )


def test_tile_code_is_parsed_from_scene_id() -> None:
    item = _item("S2B_MSIL2A_20240731T100559_R022_T32UQV_20240731T125141", 1, "2024-07-31")
    assert tile_of(item) == "32UQV"


def test_scenes_filtered_by_tile_and_cloud_and_sorted_by_time() -> None:
    items = [
        _item("S2A_MSIL2A_20240801_R022_T32UQV_x", 5, "2024-08-01"),
        _item("S2A_MSIL2A_20240701_R022_T32UQV_x", 90, "2024-07-01"),
        _item("S2A_MSIL2A_20240601_R022_T32UQV_x", 10, "2024-06-01"),
        _item("S2A_MSIL2A_20240701_R022_T32UPU_x", 1, "2024-07-01"),
    ]
    kept = scenes_for_tile(items, "32UQV", max_cloud_pct=50.0)
    assert [i.datetime.month for i in kept] == [6, 8]


def test_same_timestamp_duplicates_keep_newer_baseline() -> None:
    old = _item("S2A_MSIL2A_20240701T100000_R022_T32UQV_old", 5, "2024-07-01T10:00:00")
    old.properties["s2:processing_baseline"] = "04.00"
    new = _item("S2A_MSIL2A_20240701T100000_R022_T32UQV_new", 9, "2024-07-01T10:00:00")
    new.properties["s2:processing_baseline"] = "05.11"
    kept = scenes_for_tile([old, new], "32UQV", max_cloud_pct=50.0)
    assert [i.id for i in kept] == [new.id]


def test_block_windows_cover_raster_exactly() -> None:
    windows = block_windows((10980, 10980), 2048)
    covered = np.zeros((10980, 10980), dtype=np.int32)
    for w in windows:
        covered[w.row_off : w.row_off + w.height, w.col_off : w.col_off + w.width] += 1
    assert (covered == 1).all()
    assert len(windows) == 36


def test_valid_mask_rejects_cloud_water_and_nodata_classes() -> None:
    raw = np.full((1, 3, 1, 4), 1000, dtype=np.uint16)
    raw[0, :, 0, 3] = 0  # no data at the last pixel
    scl = np.array([[[VEGETATION, WATER, CLOUD, VEGETATION]]], dtype=np.uint8)
    mask = valid_mask(scl, raw, keep_classes=[4, 5, 6, 7])
    assert mask[0, 0].tolist() == [True, True, False, False]


def test_median_ignores_masked_scenes_and_applies_offset() -> None:
    # Three scenes, one pixel. Scene 2 is cloudy and must be ignored.
    # Digital numbers with offset -1000 give reflectance 0.2 (scene 1) and 0.4 (scene 3).
    raw = np.zeros((3, 3, 1, 1), dtype=np.uint16)
    raw[0, :, 0, 0] = 3000  # 3000 - 1000 = 2000 = 0.2 reflectance
    raw[1, :, 0, 0] = 9000  # cloud: masked out
    raw[2, :, 0, 0] = 5000  # 5000 - 1000 = 4000 = 0.4 reflectance
    scl = np.array([[[VEGETATION]], [[CLOUD]], [[VEGETATION]]], dtype=np.uint8)
    offsets = np.array([-1000, -1000, -1000], dtype=np.int32)

    out = composite_block(raw, scl, offsets, keep_classes=[4, 5, 6, 7])
    assert out.shape == (3, 1, 1)
    # median of 2000 and 4000 = 3000 (reflectance 0.3, stored x 10000)
    assert out[:, 0, 0].tolist() == [3000, 3000, 3000]


def test_pixel_with_no_valid_scene_is_zero() -> None:
    raw = np.full((2, 3, 1, 1), 1500, dtype=np.uint16)
    scl = np.array([[[CLOUD]], [[CLOUD]]], dtype=np.uint8)
    offsets = np.array([-1000, -1000], dtype=np.int32)
    out = composite_block(raw, scl, offsets, keep_classes=[4, 5, 6, 7])
    assert (out == 0).all()


def test_output_is_clipped_to_valid_range() -> None:
    raw = np.full((1, 3, 1, 1), 60_000, dtype=np.uint16)  # far above 1.0 reflectance
    scl = np.array([[[VEGETATION]]], dtype=np.uint8)
    offsets = np.array([0], dtype=np.int32)
    out = composite_block(raw, scl, offsets, keep_classes=[4])
    assert out.max() == OUTPUT_SCALE


def test_single_band_composite_matches_rgb_band_for_band() -> None:
    # The NIR-only build uses one band. Its median must equal the same band from an RGB build.
    rng = np.random.default_rng(0)
    raw = rng.integers(1000, 5000, size=(5, 3, 8, 8), dtype=np.uint16)
    scl = rng.choice([VEGETATION, CLOUD], size=(5, 8, 8)).astype(np.uint8)
    offsets = np.full(5, -1000, dtype=np.int32)
    rgb = composite_block(raw, scl, offsets, keep_classes=[4])
    single = composite_block(raw[:, 2:3], scl, offsets, keep_classes=[4])
    assert single.shape == (1, 8, 8)
    assert np.array_equal(single[0], rgb[2])
