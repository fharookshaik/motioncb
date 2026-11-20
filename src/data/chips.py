"""Chip generation: 512 px RGB chips from tile composites, with labels and splits.

Chips are built one Sentinel-2 tile at a time, so the job can be stopped and resumed.

Positive chips
    One chip per positive polygon. The chip is centred on the polygon's representative
    point, plus a random jitter (chips.jitter_px). Chips stay inside the tile.
    A polygon belongs to the tile that contains its representative point.

Negative chips
    Random chips placed fully inside the negative zone (more than 2 km from every
    positive). Because the whole chip is inside the zone, it cannot contain a positive.
    The number is chips.negatives_per_positive times the number of positive chips.
    Negatives get the split of the Bundesland that contains their centre.

Labels
    Every positive polygon that overlaps a chip is clipped to the chip. Fragments smaller
    than chips.min_fragment_px pixels are dropped.

Split leakage
    A chip is 'val' if any label in it is val. Across all tiles, a train chip whose window
    overlaps a val chip window is marked keep=False, so no validation pixels appear in
    training images. This check runs over the merged index (see finalize_index).

Pixels are stored as uint8 with a fixed linear stretch (chips.stretch_max_reflectance),
so colours do not change from chip to chip.

Outputs per tile, in data/chips/<tile>/:
    <chip_id>.tif          3-band uint8 GeoTIFF, size_px x size_px
    chips_index.parquet    one row per chip (tile-grid pixel offsets, no geometry)
    chip_labels.parquet    one row per clipped label polygon (tile CRS)
"""

from __future__ import annotations

import shutil
import time
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from omegaconf import DictConfig
from rasterio.transform import from_origin
from rasterio.windows import Window
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.prepared import prep
from shapely.strtree import STRtree

from src.data.prepare_gt import ANALYSIS_CRS
from src.data.splits import load_states

PIXEL_M = 10.0
M2_PER_PIXEL = PIXEL_M * PIXEL_M

INDEX_COLUMNS = [
    "chip_id",
    "tile",
    "kind",
    "split",
    "anchor_area_id",
    "bundesland",
    "col_off",
    "row_off",
    "size_px",
    "n_labels",
    "keep",
]


class TileGrid:
    """Pixel grid of one composite tile. Pixel (col, row) has its top-left corner at the grid origin."""

    def __init__(self, x0: float, y0: float, rows: int, cols: int, crs: str) -> None:
        self.x0 = x0
        self.y0 = y0
        self.rows = rows
        self.cols = cols
        self.crs = crs

    def footprint(self) -> BaseGeometry:
        return box(self.x0, self.y0 - self.rows * PIXEL_M, self.x0 + self.cols * PIXEL_M, self.y0)

    def chip_box(self, col: int, row: int, size: int) -> BaseGeometry:
        """Map-coordinate box of a chip whose top-left pixel is (col, row)."""
        left = self.x0 + col * PIXEL_M
        top = self.y0 - row * PIXEL_M
        return box(left, top - size * PIXEL_M, left + size * PIXEL_M, top)


def read_grid(composite_path: Path) -> TileGrid:
    """Read the pixel grid of a composite GeoTIFF."""
    with rasterio.open(composite_path) as src:
        return TileGrid(
            x0=src.transform.c,
            y0=src.transform.f,
            rows=src.height,
            cols=src.width,
            crs=src.crs.to_string(),
        )


def stretch_to_uint8(dn_rgb: np.ndarray, max_reflectance: float) -> np.ndarray:
    """Convert composite digital numbers (reflectance x 10000) to uint8 with a fixed stretch.

    Reflectance from 0 to ``max_reflectance`` maps linearly to 0 to 255. Brighter pixels
    saturate. Zero (no data) stays zero.
    """
    reflectance = dn_rgb.astype(np.float32) / 10_000.0
    scaled = np.clip(reflectance / max_reflectance, 0.0, 1.0) * 255.0
    return np.rint(scaled).astype(np.uint8)


def positive_offsets(
    centres_xy: np.ndarray,
    grid: TileGrid,
    chip: int,
    jitter_px: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Top-left (col, row) offsets that centre each chip on a point, with random jitter.

    Offsets are clamped so each chip stays inside the tile. Shape (n, 2).
    """
    cols_c = (centres_xy[:, 0] - grid.x0) / PIXEL_M
    rows_c = (grid.y0 - centres_xy[:, 1]) / PIXEL_M
    jitter = rng.integers(-jitter_px, jitter_px + 1, size=(len(centres_xy), 2))
    cols = np.round(cols_c - chip / 2.0 + jitter[:, 0]).astype(int)
    rows = np.round(rows_c - chip / 2.0 + jitter[:, 1]).astype(int)
    cols = np.clip(cols, 0, grid.cols - chip)
    rows = np.clip(rows, 0, grid.rows - chip)
    return np.column_stack([cols, rows])


def sample_negative_offsets(
    grid: TileGrid,
    chip: int,
    n: int,
    zone: BaseGeometry,
    rng: np.random.Generator,
    batch: int = 256,
    max_batches: int = 2000,
) -> np.ndarray:
    """Rejection-sample up to n chip offsets whose whole window lies inside the zone. Shape (k, 2).

    If the tile cannot hold n such windows, returns the k found and warns. Chips are never placed
    partly outside the zone, so fewer negatives is the safe outcome.
    """
    if n == 0:
        return np.empty((0, 2), dtype=int)
    if zone.is_empty:
        warnings.warn("The negative zone does not overlap this tile; no negatives", stacklevel=2)
        return np.empty((0, 2), dtype=int)
    prepared = prep(zone)
    accepted: list[tuple[int, int]] = []
    for _ in range(max_batches):
        cols = rng.integers(0, grid.cols - chip + 1, size=batch)
        rows = rng.integers(0, grid.rows - chip + 1, size=batch)
        for col, row in zip(cols.tolist(), rows.tolist()):
            if prepared.contains(grid.chip_box(col, row, chip)):
                accepted.append((col, row))
                if len(accepted) == n:
                    return np.array(accepted, dtype=int)
    warnings.warn(f"Found only {len(accepted)} of {n} negative windows in this tile", stacklevel=2)
    return np.array(accepted, dtype=int).reshape(-1, 2)


def clip_labels(
    polygons: gpd.GeoDataFrame,
    chip_boxes: list[BaseGeometry],
    min_fragment_px: int,
) -> list[tuple[int, object, BaseGeometry]]:
    """Clip polygons to each chip box.

    Returns (chip_position, area_id, clipped_polygon) for each fragment at least
    min_fragment_px pixels in area. Clips that give lines or points are dropped.
    """
    geoms = polygons.geometry.values
    area_ids = polygons["area_id"].values
    tree = STRtree(geoms)
    min_area = min_fragment_px * M2_PER_PIXEL
    out: list[tuple[int, object, BaseGeometry]] = []
    for position, chip_box in enumerate(chip_boxes):
        for candidate in tree.query(chip_box):
            clipped = geoms[candidate].intersection(chip_box)
            if clipped.is_empty or clipped.geom_type not in ("Polygon", "MultiPolygon"):
                continue
            if clipped.area < min_area:
                continue
            out.append((position, area_ids[candidate], clipped))
    return out


def owner_tiles(
    positives: gpd.GeoDataFrame,
    footprints: dict[str, BaseGeometry],
) -> dict[int, str]:
    """Give each positive polygon one tile to anchor its chip.

    Sentinel-2 tile footprints overlap by about 5 km, so a representative point near a tile edge
    can fall inside two footprints. Among the footprints that contain the point, the owner is
    the tile whose footprint centre is nearest. Polygons outside every footprint get no owner.

    Args:
        positives: polygons in EPSG:3035 with column area_id.
        footprints: tile code to footprint polygon, in EPSG:3035.

    Returns:
        Mapping area_id to tile code, for polygons that have an owner.
    """
    names = list(footprints)
    centres = np.array([[footprints[n].centroid.x, footprints[n].centroid.y] for n in names])
    owners: dict[int, str] = {}
    points = positives.geometry.representative_point().values
    for area_id, point in zip(positives["area_id"].tolist(), points):
        candidates = [i for i, name in enumerate(names) if footprints[name].covers(point)]
        if not candidates:
            continue
        distances = np.hypot(centres[candidates, 0] - point.x, centres[candidates, 1] - point.y)
        owners[int(area_id)] = names[candidates[int(np.argmin(distances))]]
    return owners


def _state_of(point: BaseGeometry, states: gpd.GeoDataFrame) -> str:
    """Bundesland containing the point. Falls back to the nearest state for edge cases."""
    covering = states[states.geometry.covers(point)]
    if not covering.empty:
        return str(covering["bundesland"].iloc[0])
    nearest = states.geometry.distance(point).idxmin()
    return str(states.loc[nearest, "bundesland"])


def build_tile(
    composite_path: Path,
    positives: gpd.GeoDataFrame,
    zone: BaseGeometry,
    states: gpd.GeoDataFrame,
    out_dir: Path,
    tile: str,
    cfg: DictConfig,
    rng: np.random.Generator,
    anchor_ids: set[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build chips for one tile, write the chip GeoTIFFs and tables, and return both tables.

    Args:
        composite_path: composite GeoTIFF for the tile.
        positives: positive polygons in the tile CRS, with columns area_id, split, geometry.
            All positives are kept so that labels cover neighbouring polygons in the chip.
        zone: negative zone in the tile CRS.
        states: Bundesland polygons in the tile CRS, with column bundesland.
        out_dir: output folder for this tile.
        tile: MGRS tile code, used in chip IDs.
        cfg: Hydra config (chips.* keys).
        rng: seeded random generator.
        anchor_ids: area_ids this tile owns. Only these get a positive chip. None means any
            polygon whose representative point is inside the tile.
    """
    chip = int(cfg.chips.size_px)
    grid = read_grid(composite_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    representative = positives.geometry.representative_point()
    inside_mask = representative.within(grid.footprint()).to_numpy()
    if anchor_ids is not None:
        inside_mask = inside_mask & positives["area_id"].isin(anchor_ids).to_numpy()
    inside = positives[inside_mask]
    if inside.empty:
        # Write an empty index so the tile counts as finished and is skipped on resume.
        empty = pd.DataFrame(columns=INDEX_COLUMNS)
        empty.to_parquet(out_dir / "chips_index.parquet", index=False)
        return empty, pd.DataFrame()

    centres = np.column_stack(
        [representative[inside_mask].x.to_numpy(), representative[inside_mask].y.to_numpy()]
    )
    positive_xy = positive_offsets(centres, grid, chip, int(cfg.chips.jitter_px), rng)
    neg_count = round(float(cfg.chips.negatives_per_positive) * len(positive_xy))
    neg_xy = sample_negative_offsets(grid, chip, neg_count, zone.intersection(grid.footprint()), rng)

    specs: list[dict[str, object]] = []
    for n, (col, row) in enumerate(positive_xy.tolist()):
        specs.append({"kind": "positive", "n": n, "col": col, "row": row,
                      "anchor_area_id": inside["area_id"].iloc[n]})
    for n, (col, row) in enumerate(neg_xy.tolist()):
        specs.append({"kind": "negative", "n": n, "col": col, "row": row,
                      "anchor_area_id": None})

    boxes = [grid.chip_box(int(s["col"]), int(s["row"]), chip) for s in specs]
    labels_by_chip: dict[int, list[tuple[object, BaseGeometry, str]]] = {}
    split_by_area = dict(zip(positives["area_id"], positives["split"]))
    for position, area_id, geom in clip_labels(positives, boxes, int(cfg.chips.min_fragment_px)):
        labels_by_chip.setdefault(position, []).append((area_id, geom, split_by_area[area_id]))

    val_names = {str(name) for name in cfg.split.val_bundeslaender}
    test_names = {str(name) for name in (cfg.split.get("test_bundeslaender", None) or [])}
    index_rows: list[dict[str, object]] = []
    label_rows: list[dict[str, object]] = []
    with rasterio.open(composite_path) as src:
        for position, spec in enumerate(specs):
            col, row, kind = int(spec["col"]), int(spec["row"]), str(spec["kind"])
            chip_id = f"{tile}_{kind}_{int(spec['n']):05d}"
            labels = labels_by_chip.get(position, [])
            for area_id, geom, _ in labels:
                label_rows.append({"chip_id": chip_id, "area_id": area_id, "geometry": geom})

            if kind == "positive":
                bundesland = None
            else:
                bundesland = _state_of(grid.chip_box(col, row, chip).centroid, states)
            split = chip_split(
                kind,
                [s for _, _, s in labels],
                bundesland,
                val_names,
                test_names,
            )

            dn = src.read(window=Window(col, row, chip, chip))
            rgb = stretch_to_uint8(dn, float(cfg.chips.stretch_max_reflectance))
            _write_chip(out_dir / f"{chip_id}.tif", rgb, grid, col, row, chip)

            index_rows.append(
                {
                    "chip_id": chip_id,
                    "tile": tile,
                    "kind": kind,
                    "split": split,
                    "anchor_area_id": spec["anchor_area_id"],
                    "bundesland": bundesland,
                    "col_off": col,
                    "row_off": row,
                    "size_px": chip,
                    "n_labels": len(labels),
                    "keep": True,
                }
            )

    index = pd.DataFrame(index_rows)
    if label_rows:
        labels_frame = gpd.GeoDataFrame(label_rows, geometry="geometry", crs=grid.crs)
    else:
        labels_frame = gpd.GeoDataFrame(
            {"chip_id": pd.Series(dtype=str), "area_id": pd.Series(dtype="int64")},
            geometry=gpd.GeoSeries([], crs=grid.crs),
        )
    index.to_parquet(out_dir / "chips_index.parquet", index=False)
    labels_frame.to_parquet(out_dir / "chip_labels.parquet", index=False)
    return index, pd.DataFrame(labels_frame.drop(columns="geometry"))


def _write_chip(path: Path, rgb: np.ndarray, grid: TileGrid, col: int, row: int, size: int) -> None:
    transform = from_origin(
        grid.x0 + col * PIXEL_M,
        grid.y0 - row * PIXEL_M,
        PIXEL_M,
        PIXEL_M,
    )
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        dtype="uint8",
        count=3,
        height=size,
        width=size,
        crs=grid.crs,
        transform=transform,
        nodata=0,
        compress="deflate",
    ) as dst:
        dst.write(rgb)


def load_positives(cfg: DictConfig) -> gpd.GeoDataFrame:
    """Positive polygons in EPSG:3035 with the Phase 0 split attached."""
    processed = Path(cfg.paths.processed)
    polygons = gpd.read_file(processed / "gmpv_positives.gpkg", layer="polygons")
    splits = pd.read_parquet(processed / "gmpv_splits.parquet")
    merged = polygons.merge(splits[["area_id", "split"]], on="area_id", how="inner")
    return gpd.GeoDataFrame(merged, geometry="geometry", crs=ANALYSIS_CRS)


def run(cfg: DictConfig, tiles: list[str] | None = None) -> None:
    """Build chips for every finished composite tile, skipping tiles already done."""
    composite_dir = Path(cfg.paths.composites)
    chips_root = Path(cfg.paths.chips)
    chips_root.mkdir(parents=True, exist_ok=True)
    positives = load_positives(cfg)
    zone_3035 = gpd.read_file(Path(cfg.paths.processed) / "negative_zone.gpkg").geometry.iloc[0]
    states_3035 = load_states(cfg.paths.vg250)
    rng = np.random.default_rng(int(cfg.seed))

    composites = sorted(composite_dir.glob("*_summer.tif"))
    # Owners are decided over all composites, so a tile filter does not change which tile owns a polygon.
    footprints = {}
    for path in composites:
        grid = read_grid(path)
        footprints[path.name.split("_")[0]] = (
            gpd.GeoSeries([grid.footprint()], crs=grid.crs).to_crs(ANALYSIS_CRS).iloc[0]
        )
    owners = owner_tiles(positives, footprints)
    unowned = len(positives) - len(owners)
    print(f"Positive polygons with an owner tile: {len(owners)} of {len(positives)} ({unowned} outside every tile)")
    if tiles:
        composites = [p for p in composites if p.name.split("_")[0] in tiles]
    print(f"Composite tiles found: {len(composites)}")

    log_path = chips_root / "build_log.csv"
    if not log_path.exists():
        log_path.write_text("tile,status,positive,negative,minutes,free_gb,message\n", encoding="utf-8")
    min_free_gb = float(cfg.chips.min_free_gb)
    for number, composite_path in enumerate(composites, start=1):
        tile = composite_path.name.split("_")[0]
        out_dir = chips_root / tile
        if (out_dir / "chips_index.parquet").exists():
            print(f"[{number}/{len(composites)}] {tile}: already built, skipping")
            continue
        free_gb = check_free_space(chips_root, min_free_gb)  # stops the run when disk is low
        started = time.time()
        try:
            crs = read_grid(composite_path).crs
            index, _ = build_tile(
                composite_path,
                positives.to_crs(crs),
                gpd.GeoSeries([zone_3035], crs=ANALYSIS_CRS).to_crs(crs).iloc[0],
                states_3035.to_crs(crs),
                out_dir,
                tile,
                cfg,
                rng,
                anchor_ids={a for a, t in owners.items() if t == tile},
            )
        except Exception as exc:  # noqa: BLE001 - one failed tile must not stop the run
            minutes = (time.time() - started) / 60.0
            message = repr(exc)[:300].replace(",", ";").replace("\n", " ")
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"{tile},error,0,0,{minutes:.1f},{free_gb:.1f},{message}\n")
            print(f"[{number}/{len(composites)}] {tile}: ERROR {message}")
            continue
        minutes = (time.time() - started) / 60.0
        kinds = index["kind"].value_counts().to_dict() if not index.empty else {}
        n_pos, n_neg = int(kinds.get("positive", 0)), int(kinds.get("negative", 0))
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"{tile},ok,{n_pos},{n_neg},{minutes:.1f},{free_gb:.1f},\n")
        print(f"[{number}/{len(composites)}] {tile}: positive {n_pos}, negative {n_neg} in {minutes:.1f} min, {free_gb:.0f} GB free")


SPLIT_PRIORITY = {"train": 0, "val": 1, "test": 2}


def chip_split(
    kind: str,
    label_splits: list[str],
    bundesland: str | None,
    val_names: set[str],
    test_names: set[str],
) -> str:
    """Split of one chip.

    Positive chips follow their labels: a chip with any test label is test, else any val label is
    val, else train. Negative chips follow their Bundesland.
    """
    if kind == "positive":
        found = set(label_splits)
        if "test" in found:
            return "test"
        if "val" in found:
            return "val"
        return "train"
    if bundesland in test_names:
        return "test"
    if bundesland in val_names:
        return "val"
    return "train"


def finalize_index(index: pd.DataFrame, grids: dict[str, TileGrid]) -> pd.DataFrame:
    """Mark chips as keep=False when their window overlaps a window of a higher-priority split.

    Priority is test over val over train. So a train chip that overlaps any val or test chip is
    dropped, and a val chip that overlaps a test chip is dropped. Works across tiles: each chip
    window is converted to EPSG:3035 before comparison.

    Args:
        index: merged chips_index rows with columns chip_id, tile, split, col_off, row_off, size_px, keep.
        grids: tile code to TileGrid.
    """
    geoms = []
    for row in index.itertuples(index=False):
        grid = grids[row.tile]
        geoms.append(grid.chip_box(int(row.col_off), int(row.row_off), int(row.size_px)))
    boxes = gpd.GeoDataFrame(index.copy(), geometry=geoms, crs=None)
    # Each tile has its own CRS, so convert per tile before comparing.
    converted = []
    for tile, group in boxes.groupby("tile"):
        converted.append(group.set_crs(grids[tile].crs).to_crs(ANALYSIS_CRS))
    merged = pd.concat(converted).loc[index.index]

    priority = merged["split"].map(SPLIT_PRIORITY).to_numpy()
    overlaps = np.zeros(len(merged), dtype=bool)
    for level in sorted(set(priority.tolist())):
        higher = merged.loc[priority > level, "geometry"].values
        if len(higher) == 0:
            continue
        prepared = prep(unary_union(higher))
        at_level = np.flatnonzero(priority == level)
        overlaps[at_level] = [prepared.intersects(merged.geometry.values[i]) for i in at_level]
    result = index.copy()
    result.loc[overlaps, "keep"] = False
    return result


def resplit_tiles(cfg: DictConfig) -> None:
    """Recompute split and keep in existing per-tile indexes from the current split table.

    Chip GeoTIFFs and windows are not touched. Positive chips take the split of their labels, and
    negative chips take the split of their Bundesland. Run merge_indexes afterwards.
    """
    processed = Path(cfg.paths.processed)
    splits = pd.read_parquet(processed / "gmpv_splits.parquet")
    split_by_area = {int(a): str(s) for a, s in zip(splits["area_id"], splits["split"])}
    val_names = {str(name) for name in cfg.split.val_bundeslaender}
    test_names = {str(name) for name in (cfg.split.get("test_bundeslaender", None) or [])}
    for index_path in sorted(Path(cfg.paths.chips).glob("*/chips_index.parquet")):
        index = pd.read_parquet(index_path)
        if index.empty:
            continue
        label_splits: dict[str, list[str]] = {}
        labels_path = index_path.parent / "chip_labels.parquet"
        if labels_path.exists():
            labels = pd.read_parquet(labels_path, columns=["chip_id", "area_id"])
            for chip_id, area_id in zip(labels["chip_id"], labels["area_id"]):
                label_splits.setdefault(str(chip_id), []).append(split_by_area[int(area_id)])
        index["split"] = [
            chip_split(str(kind), label_splits.get(str(cid), []), bl, val_names, test_names)
            for cid, kind, bl in zip(index["chip_id"], index["kind"], index["bundesland"])
        ]
        index["keep"] = True
        index.to_parquet(index_path, index=False)

def check_free_space(path: Path, min_free_gb: float) -> float:
    """Return free space in GB on the drive holding path. Raise if it is below min_free_gb."""
    free_gb = shutil.disk_usage(path).free / 1e9
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Only {free_gb:.1f} GB free on the drive holding {path}, below chips.min_free_gb "
            f"({min_free_gb:.1f}). Stopped before the next tile. Free some space and rerun."
        )
    return free_gb


def merge_indexes(cfg: DictConfig) -> pd.DataFrame:
    """Merge per-tile indexes and labels into one master index and one label file.

    Writes data/chips/chips_index.parquet (with keep flags from finalize_index, so train chips
    that overlap val chips are dropped) and data/chips/chip_labels.parquet (in EPSG:3035).
    Prints counts per split and kind, and the disk use of the chip GeoTIFFs.
    """
    chips_root = Path(cfg.paths.chips)
    composite_dir = Path(cfg.paths.composites)
    year = int(cfg.composite.year)
    index_files = sorted(chips_root.glob("*/chips_index.parquet"))
    if not index_files:
        raise RuntimeError(f"No per-tile chip indexes under {chips_root}")
    index = pd.concat([pd.read_parquet(p) for p in index_files], ignore_index=True)
    if index.empty:
        raise RuntimeError("The per-tile chip indexes contain no chips")
    if not index["chip_id"].is_unique:
        raise RuntimeError("Duplicate chip_id values across tiles. Rebuild the affected tiles.")

    grids = {
        tile: read_grid(composite_dir / f"{tile}_{year}_summer.tif")
        for tile in index["tile"].unique()
    }
    merged = finalize_index(index, grids)
    merged.to_parquet(chips_root / "chips_index.parquet", index=False)

    label_frames = []
    for path in sorted(chips_root.glob("*/chip_labels.parquet")):
        frame = gpd.read_parquet(path)
        if len(frame):
            label_frames.append(frame.to_crs(ANALYSIS_CRS))
    if label_frames:
        labels = gpd.GeoDataFrame(
            pd.concat(label_frames, ignore_index=True), geometry="geometry", crs=ANALYSIS_CRS
        )
        labels.to_parquet(chips_root / "chip_labels.parquet", index=False)

    print(f"Tiles with an index: {len(index_files)}. Chips: {len(merged)}. "
          f"Kept after leakage check: {int(merged['keep'].sum())}.")
    print(merged.groupby(["split", "kind", "keep"]).size().to_string())
    size_gb = sum(p.stat().st_size for p in chips_root.rglob("*.tif")) / 1e9
    print(f"Disk use of chip GeoTIFFs: {size_gb:.2f} GB")
    return merged


if __name__ == "__main__":
    import sys

    from hydra import compose, initialize

    with initialize(version_base="1.3", config_path="../../configs"):
        run_cfg = compose(config_name="phase0_baseline", overrides=sys.argv[1:])
    run(run_cfg)
    merge_indexes(run_cfg)
