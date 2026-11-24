"""Cloud-masked summer median composites, one GeoTIFF per Sentinel-2 MGRS tile.

A tile is about 110 km by 110 km, 10980 by 10980 pixels at 10 m. Loading a whole tile for
many scenes would need tens of gigabytes of RAM, so the tile is processed in square blocks.
Each block is loaded, masked, reduced with a median over time, and written to the output
GeoTIFF before the next block starts.

Masking uses the Scene Classification Layer (SCL). Only the classes in
``composite.scl_keep`` are valid. Pixels with raw value 0 (no data) are also invalid.

Output values are reflectance x 10000 stored as uint16. Zero means no valid observation.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pystac
import rasterio
from omegaconf import DictConfig
from rasterio.windows import Window

from src.data.prepare_gt import load_germany_outline
from src.data.stac import COLLECTION, open_catalog

TILE_RE = re.compile(r"_T(\d{2}[A-Z]{3})_")
OUTPUT_SCALE = 10_000
BLOCK_PX = 2048
LOAD_ATTEMPTS = 5  # per block: transient storage errors are retried after a token refresh
SIGN_REFRESH_SECONDS = 20 * 60  # signed Sentinel-2 URLs expire 45 min after issue
GERMANY_BBOX = (5.8, 47.2, 15.1, 55.1)  # lon/lat, covers all of Germany with margin

# GDAL gives up after the first failed HTTP request unless retries are set. Under heavy
# parallel reads, blob storage returns transient errors, so retry them.
for _key, _value in {
    "GDAL_HTTP_MAX_RETRY": "6",
    "GDAL_HTTP_RETRY_DELAY": "3",
    "GDAL_HTTP_TIMEOUT": "120",
}.items():
    os.environ.setdefault(_key, _value)


def tile_of(item: pystac.Item) -> str:
    """Return the MGRS tile code of a Sentinel-2 item, e.g. '32UQV'."""
    match = TILE_RE.search(item.id)
    if match is None:
        raise ValueError(f"Cannot read MGRS tile from scene id {item.id}")
    return match.group(1)


def scenes_for_tile(
    items: Sequence[pystac.Item], tile: str, max_cloud_pct: float
) -> list[pystac.Item]:
    """Keep scenes from one tile below the cloud threshold, sorted by acquisition time.

    Scenes with the same acquisition timestamp are duplicates (for example a reprocessed
    granule). Odc merges same-timestamp scenes into one time step, which breaks the
    per-scene offset. The duplicate with the newer processing baseline is kept, then the
    one with less cloud.
    """
    selected = [
        item
        for item in items
        if tile_of(item) == tile and float(item.properties.get("eo:cloud_cover", 100.0)) < max_cloud_pct
    ]
    best: dict[object, pystac.Item] = {}
    for item in selected:
        key = item.datetime
        current = best.get(key)
        if current is None or _duplicate_rank(item) > _duplicate_rank(current):
            best[key] = item
    return sorted(best.values(), key=lambda item: item.datetime)


def _duplicate_rank(item: pystac.Item) -> tuple[float, float]:
    """Higher is better: newer processing baseline first, then lower cloud cover."""
    baseline = float(item.properties.get("s2:processing_baseline", 0.0))
    cloud = float(item.properties.get("eo:cloud_cover", 100.0))
    return (baseline, -cloud)


def tile_grid(item: pystac.Item) -> tuple[tuple[float, ...], tuple[int, int], int]:
    """Return (transform, (rows, cols), EPSG) for the tile grid, from the B04 asset."""
    extra = item.assets["B04"].extra_fields
    transform = tuple(extra["proj:transform"])
    shape = tuple(extra["proj:shape"])
    epsg = int(item.properties["proj:code"].split(":")[1])
    return transform, (int(shape[0]), int(shape[1])), epsg


def block_windows(shape: tuple[int, int], block: int) -> list[Window]:
    """Split a raster of shape (rows, cols) into square windows of at most block pixels."""
    rows, cols = shape
    windows = []
    for row in range(0, rows, block):
        for col in range(0, cols, block):
            windows.append(
                Window(col, row, min(block, cols - col), min(block, rows - row))
            )
    return windows


def valid_mask(scl: np.ndarray, raw_rgb: np.ndarray, keep_classes: Sequence[int]) -> np.ndarray:
    """Return a boolean mask (time, y, x) that is True where a pixel can be used.

    A pixel is valid when its SCL class is in keep_classes and all three raw bands are
    non-zero (zero is no data).
    """
    keep = np.isin(scl, np.asarray(keep_classes, dtype=scl.dtype))
    has_data = np.all(raw_rgb > 0, axis=1)
    return keep & has_data


def composite_block(
    raw_rgb: np.ndarray,
    scl: np.ndarray,
    offsets: np.ndarray,
    keep_classes: Sequence[int],
) -> np.ndarray:
    """Median composite of one block.

    Invalid observations are set to +inf and sorted to the end of the time axis. The median of
    the n valid values is then the mean of sorted positions (n-1)//2 and n//2. This is
    faster than np.nanmedian on large blocks and gives the same result.

    Args:
        raw_rgb: (time, bands, y, x) uint16 digital numbers. Bands are in the order given
            by composite.bands (RGB by default, or e.g. only B08 for the NIR composite).
        scl: (time, y, x) SCL class codes.
        offsets: (time,) processing-baseline offset per scene (0 or -1000).
        keep_classes: SCL classes treated as valid.

    Returns:
        (bands, y, x) uint16 array of reflectance x 10000. Pixels with no valid observation are 0.
    """
    valid = valid_mask(scl, raw_rgb, keep_classes)  # (time, y, x)
    count = valid.sum(axis=0)  # (y, x)
    steps, bands, rows, cols = raw_rgb.shape

    corrected = raw_rgb.astype(np.float32)
    corrected += offsets.astype(np.float32)[:, None, None, None]
    corrected = np.where(valid[:, None], corrected, np.inf).astype(np.float32)
    corrected.sort(axis=0)

    lower = np.clip((count - 1) // 2, 0, steps - 1)
    upper = np.clip(count // 2, 0, steps - 1)
    lower_idx = np.broadcast_to(lower[None, None], (1, bands, rows, cols))
    upper_idx = np.broadcast_to(upper[None, None], (1, bands, rows, cols))
    median = (
        np.take_along_axis(corrected, lower_idx, axis=0)[0]
        + np.take_along_axis(corrected, upper_idx, axis=0)[0]
    ) / 2.0
    median = np.where(count[None] > 0, median, 0.0)
    return np.clip(np.rint(median), 0, OUTPUT_SCALE).astype(np.uint16)


def write_tile_composite(
    out_path: Path,
    grid: tuple[tuple[float, ...], tuple[int, int], int],
    n_bands: int = 3,
) -> rasterio.io.DatasetWriter:
    """Create an empty tiled, compressed GeoTIFF for a tile composite."""
    transform, (rows, cols), epsg = grid
    out_path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "dtype": "uint16",
        "count": n_bands,
        "height": rows,
        "width": cols,
        "crs": f"EPSG:{epsg}",
        "transform": rasterio.Affine(*transform[:6]),
        "nodata": 0,
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "compress": "deflate",
        "predictor": 2,
        "BIGTIFF": "IF_SAFER",
    }
    return rasterio.open(out_path, "w", **profile)


RGB_BANDS = ("B04", "B03", "B02")


def load_block(
    items: Sequence[pystac.Item],
    grid: tuple[tuple[float, ...], tuple[int, int], int],
    window: Window,
    io_threads: int = 1,
    bands: Sequence[str] = RGB_BANDS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the given bands and SCL for one window of the tile grid.

    io_threads sets how many threads odc uses to read COG chunks in parallel. Reading
    is network-bound, so many threads raise throughput. Returns (raw_bands, scl, offsets)
    where raw_bands has shape (time, len(bands), y, x).
    """
    import odc.stac

    from src.data.stac import reflectance_offset

    transform, _, epsg = grid
    x_left = transform[2] + window.col_off * 10.0
    x_right = x_left + window.width * 10.0
    y_top = transform[5] - window.row_off * 10.0
    y_bottom = y_top - window.height * 10.0

    ordered = sorted(items, key=lambda item: item.datetime)
    ds = odc.stac.load(
        ordered,
        bands=[*bands, "SCL"],
        crs=f"EPSG:{epsg}",
        resolution=10,
        x=(x_left, x_right),
        y=(y_bottom, y_top),
        groupby="time",
        resampling="nearest",
        pool=max(1, io_threads),
    )
    if ds.sizes["time"] != len(ordered):
        raise RuntimeError(
            f"Loaded {ds.sizes['time']} time steps for {len(ordered)} scenes. "
            "Scenes with identical timestamps cannot be matched to offsets."
        )
    raw_bands = np.stack([ds[band].values for band in bands], axis=1)
    raw_bands = np.nan_to_num(raw_bands, nan=0.0).astype(np.uint16)  # odc uses NaN for no data
    scl = np.nan_to_num(ds["SCL"].values, nan=0.0).astype(np.uint8)
    offsets = np.array([reflectance_offset(item) for item in ordered], dtype=np.int32)
    expected = (window.height, window.width)
    if raw_bands.shape[-2:] != expected:
        raise RuntimeError(f"Block shape {raw_bands.shape[-2:]} does not match window {expected}")
    return raw_bands, scl, offsets


def _load_block_with_retry(
    scenes: Sequence[pystac.Item],
    grid: tuple[tuple[float, ...], tuple[int, int], int],
    window: Window,
    io_threads: int,
    tile: str,
    max_cloud_pct: float,
    refresh: Callable[[], Sequence[pystac.Item]] | None,
    bands: Sequence[str] = RGB_BANDS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Sequence[pystac.Item]]:
    """Load one block. After a failure, clear the cached signing token, re-fetch scene URLs, and retry.

    Blob storage rejects some reads with HTTP 403 while the cached token is still in its
    validity window. A fresh token request is the only reliable fix. Returns the scenes that
    were used, so the caller keeps the refreshed list for the next blocks.
    """
    from planetary_computer.sas import TOKEN_CACHE

    attempt = 1
    while True:
        try:
            raw_bands, scl, offsets = load_block(
                scenes, grid, window, io_threads=io_threads, bands=bands
            )
            return raw_bands, scl, offsets, scenes
        except Exception:
            if refresh is None or attempt >= LOAD_ATTEMPTS:
                raise
            attempt += 1
            time.sleep(15.0 * attempt)
            TOKEN_CACHE.clear()
            scenes = scenes_for_tile(refresh(), tile, max_cloud_pct)


def build_tile_composite(
    items: Sequence[pystac.Item],
    tile: str,
    out_path: Path,
    max_cloud_pct: float,
    scl_keep: Sequence[int],
    block: int = BLOCK_PX,
    max_blocks: int | None = None,
    io_threads: int = 1,
    refresh: Callable[[], Sequence[pystac.Item]] | None = None,
    bands: Sequence[str] = RGB_BANDS,
) -> Path:
    """Build the composite GeoTIFF for one tile.

    Writes to a temporary file first and renames it when all blocks are done, so an
    interrupted build never leaves a file that looks complete.

    Args:
        bands: Sentinel-2 bands to composite, in output order. RGB by default.
        max_blocks: stop after this many blocks. Used for timing tests only; a partial
            build is not renamed and no final file is produced when this is set.
    """
    scenes = scenes_for_tile(items, tile, max_cloud_pct)
    if not scenes:
        raise RuntimeError(f"No scenes for tile {tile} below {max_cloud_pct}% cloud")
    grid = tile_grid(scenes[0])
    windows = block_windows(grid[1], block)
    if max_blocks is not None:
        windows = windows[:max_blocks]

    tmp_path = out_path.with_suffix(".part.tif")
    started = time.time()
    print(f"Tile {tile}: {len(scenes)} scenes, {len(windows)} blocks of up to {block} px")
    with write_tile_composite(tmp_path, grid, n_bands=len(bands)) as dst:
        last_signed = time.time()
        for index, window in enumerate(windows, start=1):
            if refresh is not None and time.time() - last_signed > SIGN_REFRESH_SECONDS:
                # Signed URLs expire 45 min after they are issued. Re-query before that, so no
                # block reads with an expired token.
                scenes = scenes_for_tile(refresh(), tile, max_cloud_pct)
                last_signed = time.time()
            block_started = time.time()
            raw_bands, scl, offsets, scenes = _load_block_with_retry(
                scenes, grid, window, io_threads, tile, max_cloud_pct, refresh, bands=bands
            )
            if refresh is not None:
                last_signed = time.time()
            composite = composite_block(raw_bands, scl, offsets, scl_keep)
            dst.write(composite, window=window)
            print(
                f"  block {index}/{len(windows)} done in {time.time() - block_started:.1f}s"
                f" (valid composite px: {int((composite[0] > 0).mean() * 100)}%)"
            )
    elapsed = time.time() - started
    if max_blocks is None:
        tmp_path.replace(out_path)
        print(f"Wrote {out_path} in {elapsed / 60:.1f} min")
    else:
        print(f"Timing run: {len(windows)} blocks in {elapsed:.1f}s; partial file kept at {tmp_path}")
    return out_path


def tile_footprint_3035(scene: pystac.Item):  # type: ignore[no-untyped-def]
    """Return the tile's footprint as a polygon in EPSG:3035."""
    import geopandas as gpd
    from shapely.geometry import box

    transform, (rows, cols), epsg = tile_grid(scene)
    x0, y0 = transform[2], transform[5]
    footprint = gpd.GeoSeries([box(x0, y0 - rows * 10.0, x0 + cols * 10.0, y0)], crs=f"EPSG:{epsg}")
    return footprint.to_crs("EPSG:3035").iloc[0]


def germany_tiles(
    items: Sequence[pystac.Item],
    land: object,
    tiles_filter: Sequence[str] | None = None,
    min_overlap_m2: float = 1_000_000.0,
) -> list[str]:
    """Return sorted tile codes whose footprint overlaps Germany's land area by at least 1 km2."""
    first_scene: dict[str, pystac.Item] = {}
    for item in items:
        first_scene.setdefault(tile_of(item), item)
    selected = []
    for tile, scene in sorted(first_scene.items()):
        if tiles_filter and tile not in tiles_filter:
            continue
        if tile_footprint_3035(scene).intersection(land).area >= min_overlap_m2:  # type: ignore[attr-defined]
            selected.append(tile)
    return selected


def _build_tile_task(
    tile: str,
    out_path: str,
    start: str,
    end: str,
    max_cloud_pct: float,
    scl_keep: list[int],
    block: int,
    io_threads: int,
    bands: list[str] | None = None,
) -> tuple[str, str, int, float, str]:
    """Worker: fetch fresh signed scenes for one tile and build its composite.

    Runs in a separate process. Returns (tile, status, scenes, minutes, message).
    """
    started = time.time()
    try:
        catalog = open_catalog()

        def fetch_scenes() -> list[pystac.Item]:
            return list(
                catalog.search(
                    collections=[COLLECTION],
                    query={"s2:mgrs_tile": {"eq": tile}},
                    datetime=f"{start}/{end}",
                    max_items=500,
                ).items()
            )

        items = fetch_scenes()
        scenes = len(scenes_for_tile(items, tile, max_cloud_pct))
        build_tile_composite(
            items,
            tile,
            Path(out_path),
            max_cloud_pct=max_cloud_pct,
            scl_keep=scl_keep,
            block=block,
            io_threads=io_threads,
            refresh=fetch_scenes,
            bands=tuple(bands) if bands else RGB_BANDS,
        )
    except Exception as exc:  # noqa: BLE001 - one failed tile must not stop the run
        message = repr(exc)[:300].replace(",", ";").replace("\n", " ")
        return tile, "error", 0, (time.time() - started) / 60.0, message
    return tile, "ok", scenes, (time.time() - started) / 60.0, ""


def build_all(cfg: DictConfig) -> None:
    """Build composites for every Germany tile in cfg.composite, skipping finished tiles.

    A tile whose build fails is logged and skipped. Running the command again retries
    only the tiles without a finished output file.
    """
    comp = cfg.composite
    out_dir = Path(cfg.paths.composites)
    out_dir.mkdir(parents=True, exist_ok=True)
    scl_keep = [int(v) for v in comp.scl_keep]
    start = f"{comp.year}-{comp.start}"
    end = f"{comp.year}-{comp.end}"

    catalog = open_catalog()
    search = catalog.search(
        collections=[COLLECTION],
        bbox=list(GERMANY_BBOX),
        datetime=f"{start}/{end}",
        query={"eo:cloud_cover": {"lt": float(comp.max_cloud_pct)}},
        max_items=10_000,
    )
    items = list(search.items())
    print(f"Scenes below {comp.max_cloud_pct}% cloud over Germany: {len(items)}")

    land = load_germany_outline(cfg.paths.vg250).iloc[0]
    tiles = germany_tiles(items, land, tiles_filter=list(comp.tiles) if comp.tiles else None)
    print(f"Tiles to build: {len(tiles)}")

    log_path = out_dir / "build_log.csv"
    if not log_path.exists():
        log_path.write_text("tile,status,scenes,minutes,message\n", encoding="utf-8")
    todo = [t for t in tiles if not (out_dir / f"{t}_{comp.year}_summer.tif").exists()]
    print(f"Already built: {len(tiles) - len(todo)}. To build now: {len(todo)}")

    workers = int(comp.tile_workers)
    print(f"Running {workers} tiles in parallel, {comp.io_threads} read threads each")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                _build_tile_task,
                tile,
                str(out_dir / f"{tile}_{comp.year}_summer.tif"),
                start,
                end,
                float(comp.max_cloud_pct),
                scl_keep,
                int(comp.block_px),
                int(comp.io_threads),
                list(comp.bands),
            ): tile
            for tile in todo
        }
        for done, future in enumerate(as_completed(futures), start=1):
            tile, status, scenes, minutes, message = future.result()
            print(f"[{done}/{len(todo)}] {tile}: {status} ({scenes} scenes, {minutes:.1f} min) {message}")
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"{tile},{status},{scenes},{minutes:.1f},{message}\n")

    built = len(list(out_dir.glob("*_summer.tif")))
    print(f"Done. Finished tiles on disk: {built} of {len(tiles)} selected.")


if __name__ == "__main__":
    import sys

    from hydra import compose, initialize

    with initialize(version_base="1.3", config_path="../../configs"):
        run_cfg = compose(config_name="phase0_baseline", overrides=sys.argv[1:])
    build_all(run_cfg)
