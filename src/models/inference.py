"""National inference on composite tiles (runbook N1): sliding windows, one stitched tile map, polygons, merge.

Per tile:
  1. Slide 512 px windows over the composite with stride 384 (128 px overlap). The last window of each row and column
     ends at the tile edge. Windows with no data (all bands zero) are skipped.
  2. Stretch each window the same way as the training chips (chips.stretch_to_uint8 with
     chips.stretch_max_reflectance). The model reads BGR arrays, as cv2 reads the training PNGs, so channels are
     reversed. The chip PNGs are written in RGB order and read back as BGR, so this matches training.
  3. Paint each predicted instance polygon into one tile-level confidence map, taking the maximum where windows overlap.
  4. Connected components (8-connectivity) of the union of all instances give the detections. Their polygons come from
     the raster. A component smaller than chips.min_fragment_px pixels of area is dropped. Confidence is the maximum
     confidence painted into the component. Because the union is taken over the whole tile, a site that spans two
     windows becomes one polygon.
  5. Write one GeoParquet per tile in the tile CRS, converted to EPSG:3035 for the merged output.

Merge: tiles overlap by a few kilometres. A detection is kept only from the tile (sorted name) that contains its
centroid. A centroid in no footprint is kept from its own tile.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize, shapes
from rasterio.windows import Window
from scipy import ndimage
from shapely.geometry import Polygon, shape

from src.data.chips import TileGrid, read_grid, stretch_to_uint8

WINDOW = 512
STRIDE = int(os.environ.get("MOTIONCB_STRIDE", "384"))  # 384 = runbook N1; 512 = fallback (no overlap)
OUTPUT_CRS = "EPSG:3035"
COLUMNS = ["tile", "conf", "n_pixels", "geometry"]


def window_origins(height: int, width: int, size: int = WINDOW, stride: int = STRIDE) -> list[tuple[int, int]]:
    """Top-left (row, col) of every window. Windows cover the tile, and the last one in each direction ends at the edge."""

    def starts(length: int) -> list[int]:
        if length <= size:
            return [0]
        values = list(range(0, length - size + 1, stride))
        if values[-1] != length - size:
            values.append(length - size)
        return values

    return [(r, c) for r in starts(height) for c in starts(width)]


def stretch_window(dn: np.ndarray, max_reflectance: float) -> np.ndarray:
    """(3, H, W) digital numbers to an (H, W, 3) BGR uint8 array, the layout cv2 gives for the training PNGs."""
    rgb = stretch_to_uint8(dn, max_reflectance)
    return np.ascontiguousarray(np.transpose(rgb, (1, 2, 0))[..., ::-1])


def paint_instances(
    conf_map: np.ndarray,
    row0: int,
    col0: int,
    instances: list[tuple[np.ndarray, float]],
    size: int = WINDOW,
) -> None:
    """Max-merge the instance polygons of one window into the tile confidence map.

    instances: (xy, confidence) pairs with xy in window pixel coordinates (x right, y down).
    """
    window_map = np.zeros((size, size), dtype=np.float32)
    for xy, conf in instances:
        if len(xy) < 3:
            continue
        polygon = Polygon(xy)
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if polygon.is_empty:
            continue
        mask = rasterize([(polygon, float(conf))], out_shape=(size, size), fill=0.0, dtype="float32")
        np.maximum(window_map, mask, out=window_map)
    target = conf_map[row0:row0 + size, col0:col0 + size]
    np.maximum(target, window_map, out=target)


def components_to_polygons(
    conf_map: np.ndarray,
    transform: rasterio.Affine,
    crs: Any,
    min_pixels: int,
    tile: str,
) -> gpd.GeoDataFrame:
    """Connected components (8-connectivity) of the painted map, as polygons with their maximum confidence.

    min_pixels is the smallest component area in pixels (chips.min_fragment_px, the same rule as the chip labels).
    """
    union = conf_map > 0
    labels, count = ndimage.label(union, structure=np.ones((3, 3), dtype=int))
    if count == 0:
        return gpd.GeoDataFrame({c: [] for c in COLUMNS}, geometry="geometry", crs=crs)
    ids = np.arange(1, count + 1)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    max_conf = ndimage.maximum(conf_map, labels, index=ids)
    keep_ids = ids[sizes >= min_pixels]
    if keep_ids.size == 0:
        return gpd.GeoDataFrame({c: [] for c in COLUMNS}, geometry="geometry", crs=crs)
    keep_mask = np.isin(labels, keep_ids)
    rows = []
    for geom, value in shapes(labels.astype(np.int32), mask=keep_mask, transform=transform, connectivity=8):
        idx = int(value) - 1
        rows.append({"tile": tile, "conf": float(max_conf[idx]), "n_pixels": int(sizes[idx]), "geometry": shape(geom)})
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=crs) if rows else gpd.GeoDataFrame(
        {c: [] for c in COLUMNS}, geometry="geometry", crs=crs)


def predict_arrays(model: Any, arrays: list[np.ndarray], conf: float, imgsz: int) -> list[list[tuple[np.ndarray, float]]]:
    """Instance polygons (window pixel coordinates) and confidences for each array, in input order."""
    results = model.predict(source=arrays, imgsz=imgsz, conf=conf, verbose=False, stream=True)
    out: list[list[tuple[np.ndarray, float]]] = []
    for result in results:
        if result.masks is None or result.boxes is None:
            out.append([])
            continue
        scores = result.boxes.conf.cpu().numpy()
        out.append([(np.asarray(xy, dtype=float), float(score)) for xy, score in zip(result.masks.xy, scores)])
    return out


def predict_tile(
    composite: Path,
    model: Any,
    conf: float,
    max_reflectance: float,
    min_fragment_px: int,
    imgsz: int = WINDOW,
    batch: int = 64,
) -> gpd.GeoDataFrame:
    """Detections of one composite tile as a GeoDataFrame in the tile CRS."""
    tile = composite.name.split("_")[0]
    with rasterio.open(composite) as src:
        height, width = src.height, src.width
        transform, crs = src.transform, src.crs
        conf_map = np.zeros((height, width), dtype=np.float32)
        pending: list[tuple[int, int, np.ndarray]] = []

        def flush() -> None:
            if not pending:
                return
            results = predict_arrays(model, [arr for _, _, arr in pending], conf, imgsz)
            for (row, col, _), instances in zip(pending, results):
                paint_instances(conf_map, row, col, instances, WINDOW)
            pending.clear()

        for row, col in window_origins(height, width):
            dn = src.read(window=Window(col, row, WINDOW, WINDOW))
            if not dn.any():
                continue
            pending.append((row, col, stretch_window(dn, max_reflectance)))
            if len(pending) >= batch:
                flush()
        flush()
    return components_to_polygons(conf_map, transform, crs, min_fragment_px, tile)


def footprints_3035(composites_dir: Path) -> dict[str, Any]:
    """Tile footprint in EPSG:3035 for every composite in a folder (used by the merge)."""
    out: dict[str, Any] = {}
    for path in sorted(composites_dir.glob("*_2024_summer.tif")):
        grid: TileGrid = read_grid(path)
        footprint = gpd.GeoSeries([grid.footprint()], crs=grid.crs).to_crs(OUTPUT_CRS).iloc[0]
        out[path.name.split("_")[0]] = footprint
    return out


def merge_tiles(frames: list[gpd.GeoDataFrame], footprints: dict[str, Any]) -> gpd.GeoDataFrame:
    """Merge per-tile detections (already in EPSG:3035) and keep each one once.

    A detection is kept from the first tile (sorted by name) whose footprint contains its centroid. A detection
    whose centroid lies in no footprint is kept from its own tile.
    """
    if not frames:
        return gpd.GeoDataFrame({c: [] for c in COLUMNS}, geometry="geometry", crs=OUTPUT_CRS)
    merged = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), geometry="geometry", crs=OUTPUT_CRS)
    own_tile = merged["tile"].astype(str).to_numpy()
    centroids = merged.geometry.centroid
    owner: list[str | None] = [None] * len(merged)
    for tile in sorted(footprints):
        inside = centroids.within(footprints[tile]).to_numpy()
        for i in np.flatnonzero(inside):
            if owner[i] is None:
                owner[i] = tile
    resolved = np.array([own_tile[i] if o is None else o for i, o in enumerate(owner)], dtype=object)
    return merged[own_tile == resolved].reset_index(drop=True)


def read_tile_outputs(paths: list[Path]) -> list[gpd.GeoDataFrame]:
    """Read GeoParquet detections for merge_tiles, converted to EPSG:3035."""
    frames = []
    for path in paths:
        frame = gpd.read_parquet(path)
        if frame.crs is not None and frame.crs.to_string() != OUTPUT_CRS:
            frame = frame.to_crs(OUTPUT_CRS)
        frames.append(frame)
    return frames
