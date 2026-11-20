"""Tests for Sentinel-2 helpers. Network tests run only when RUN_NETWORK_TESTS=1."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from src.data.stac import reflectance_offset, rgb_preview, sort_by_cloud_cover


def _item(item_id: str, baseline: str | None, cloud: float | None):  # type: ignore[no-untyped-def]
    props: dict[str, object] = {}
    if baseline is not None:
        props["s2:processing_baseline"] = baseline
    if cloud is not None:
        props["eo:cloud_cover"] = cloud
    return SimpleNamespace(id=item_id, properties=props)


def test_offset_is_minus_1000_from_baseline_04_onward() -> None:
    assert reflectance_offset(_item("a", "05.11", 1)) == -1000
    assert reflectance_offset(_item("b", "04.00", 1)) == -1000
    assert reflectance_offset(_item("c", "03.01", 1)) == 0


def test_missing_baseline_raises() -> None:
    with pytest.raises(ValueError, match="processing_baseline"):
        reflectance_offset(_item("d", None, 1))


def test_scenes_sorted_by_cloud_cover() -> None:
    items = [_item("x", "05.11", 40.0), _item("y", "05.11", 2.0), _item("z", "05.11", 15.0)]
    assert [i.id for i in sort_by_cloud_cover(items)] == ["y", "z", "x"]


def test_rgb_preview_shape_and_range() -> None:
    rng = np.random.default_rng(1)
    reflectance = rng.uniform(0.0, 0.4, size=(3, 32, 48)).astype(np.float32)
    preview = rgb_preview(reflectance)
    assert preview.shape == (32, 48, 3)
    assert preview.dtype == np.uint8
    assert preview.min() == 0 and preview.max() == 255


def test_rgb_preview_rejects_wrong_band_count() -> None:
    with pytest.raises(ValueError):
        rgb_preview(np.zeros((4, 8, 8), dtype=np.float32))


@pytest.mark.skipif(os.environ.get("RUN_NETWORK_TESTS") != "1", reason="needs network")
def test_search_finds_scenes_over_a_known_solar_park_area() -> None:
    from src.data.stac import open_catalog, search_scenes

    items = search_scenes(
        open_catalog(),
        bbox_wgs84=(11.5, 48.0, 11.52, 48.02),
        start="2024-06-01",
        end="2024-08-31",
        max_cloud_pct=50.0,
    )
    assert items, "expected at least one Sentinel-2 L2A scene"
    assert all(item.properties["eo:cloud_cover"] < 50.0 for item in items)
