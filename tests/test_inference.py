"""National inference (N1): windows, stretch and channel order, seam-free stitching, tile merge. Synthetic data only."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine
from shapely.geometry import box

from src.models.inference import (
    components_to_polygons,
    merge_tiles,
    paint_instances,
    predict_tile,
    stretch_window,
    window_origins,
)

PIXEL = 10.0


def _rect_xy(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def test_window_origins_cover_the_tile_with_overlap() -> None:
    origins = window_origins(1024, 1024)
    starts = sorted({r for r, _ in origins})
    assert starts == [0, 384, 512]
    assert len(origins) == 9
    assert window_origins(512, 512) == [(0, 0)]
    assert window_origins(10980, 10980)[-1] == (10980 - 512, 10980 - 512)


def test_stretch_is_bgr_and_uses_the_chip_stretch() -> None:
    dn = np.zeros((3, 4, 4), dtype=np.uint16)
    dn[0] = 2000  # red reflectance 0.2, which maps to 255 with a 0.20 stretch
    out = stretch_window(dn, 0.20)
    assert out.shape == (4, 4, 3)
    assert out.dtype == np.uint8
    assert int(out[0, 0, 2]) == 255  # BGR: red is the third channel
    assert int(out[0, 0, 0]) == 0


def test_rectangle_across_two_windows_is_one_polygon() -> None:
    """Window A (origin col 0) and window B (origin col 384) both see part of one site. The union must join them."""
    conf_map = np.zeros((1024, 1024), dtype=np.float32)
    # Global x 300 to 420 in pixels. Window A sees local x 300 to 420. Window B (col 384) sees local x 0 to 36.
    paint_instances(conf_map, 0, 0, [(_rect_xy(300, 100, 420, 200), 0.6)])
    paint_instances(conf_map, 0, 384, [(_rect_xy(0, 100, 36, 200), 0.9)])
    transform = Affine(PIXEL, 0.0, 0.0, 0.0, -PIXEL, 1024 * PIXEL)
    gdf = components_to_polygons(conf_map, transform, "EPSG:32632", min_pixels=10, tile="T")
    assert len(gdf) == 1
    assert gdf["conf"].iloc[0] == pytest.approx(0.9, abs=1e-6)
    minx, _, maxx, _ = gdf.geometry.iloc[0].bounds
    assert minx == pytest.approx(300 * PIXEL, abs=PIXEL)
    assert maxx == pytest.approx(420 * PIXEL, abs=PIXEL)


def test_small_components_are_dropped() -> None:
    conf_map = np.zeros((64, 64), dtype=np.float32)
    paint_instances(conf_map, 0, 0, [(_rect_xy(2, 2, 5, 5), 0.8)], size=64)  # about 9 pixels, below min_pixels 10
    paint_instances(conf_map, 0, 0, [(_rect_xy(20, 20, 40, 40), 0.7)], size=64)  # about 400 pixels
    transform = Affine(PIXEL, 0.0, 0.0, 0.0, -PIXEL, 64 * PIXEL)
    gdf = components_to_polygons(conf_map, transform, "EPSG:32632", min_pixels=10, tile="T")
    assert len(gdf) == 1
    assert gdf["conf"].iloc[0] == pytest.approx(0.7, abs=1e-6)


def test_overlap_between_tiles_keeps_one_copy() -> None:
    footprints = {"A": box(0, 0, 100, 100), "B": box(50, 0, 150, 100)}
    frame_a = gpd.GeoDataFrame(
        {"tile": ["A", "A"], "conf": [0.7, 0.6], "n_pixels": [50, 50],
         "geometry": [box(70, 40, 80, 50), box(5, 5, 10, 10)]},
        geometry="geometry", crs="EPSG:3035",
    )
    frame_b = gpd.GeoDataFrame(
        {"tile": ["B", "B"], "conf": [0.7, 0.8], "n_pixels": [50, 50],
         "geometry": [box(70, 40, 80, 50), box(120, 40, 130, 50)]},
        geometry="geometry", crs="EPSG:3035",
    )
    merged = merge_tiles([frame_a, frame_b], footprints)
    assert len(merged) == 3  # the shared site once, plus one A-only and one B-only detection
    assert sorted(merged["tile"]) == ["A", "A", "B"]


def test_centroid_outside_all_footprints_keeps_own_tile() -> None:
    footprints = {"A": box(0, 0, 100, 100)}
    frame = gpd.GeoDataFrame(
        {"tile": ["Z"], "conf": [0.5], "n_pixels": [20], "geometry": [box(300, 300, 310, 310)]},
        geometry="geometry", crs="EPSG:3035",
    )
    assert list(merge_tiles([frame], footprints)["tile"]) == ["Z"]


class _Tensor:
    """Minimal stand-in for a torch tensor: cpu() and numpy() as the inference code uses them."""

    def __init__(self, values: list[float]) -> None:
        self._values = np.array(values, dtype=np.float32)

    def cpu(self) -> _Tensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._values


class _FakeModel:
    """Returns one fixed instance per input window: a 50 px square at local (100, 100), confidence 0.5."""

    def __init__(self) -> None:
        self.shapes_seen: list[tuple[int, ...]] = []

    def predict(self, source: list[np.ndarray], **_: object) -> list[SimpleNamespace]:
        out = []
        for arr in source:
            self.shapes_seen.append(arr.shape)
            square = _rect_xy(100, 100, 150, 150)
            out.append(SimpleNamespace(masks=SimpleNamespace(xy=[square]), boxes=SimpleNamespace(conf=_Tensor([0.5]))))
        return out


def test_predict_tile_end_to_end_on_a_synthetic_composite(tmp_path: Path) -> None:
    path = tmp_path / "TST_2024_summer.tif"
    transform = Affine(PIXEL, 0.0, 600_000.0, 0.0, -PIXEL, 5_700_000.0)
    with rasterio.open(path, "w", driver="GTiff", height=1024, width=1024, count=3, dtype="uint16",
                       crs="EPSG:32632", transform=transform, nodata=0) as dst:
        dst.write(np.full((3, 1024, 1024), 800, dtype=np.uint16))
    model = _FakeModel()
    gdf = predict_tile(path, model, conf=0.25, max_reflectance=0.2, min_fragment_px=10, batch=4)
    # 9 windows, each with one 50 px square at local (100, 100). The squares are 284 px apart, so none touch.
    assert len(gdf) == 9
    assert set(model.shapes_seen) == {(512, 512, 3)}
    assert all(abs(c - 0.5) < 1e-6 for c in gdf["conf"])
    assert set(gdf["tile"]) == {"TST"}
