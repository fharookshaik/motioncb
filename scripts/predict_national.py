"""National inference over the composite tiles (runbook N1 gate G-NAT and N2 run).

Usage:
    uv run python scripts/predict_national.py --gate              # tile 31UGQ: chip check, detections vs ground truth
    uv run python scripts/predict_national.py --run               # all tiles (resumes), then the merged file

Outputs:
    experiments/national/gate_31UGQ.md           gate report (--gate)
    experiments/national/tiles/<tile>.parquet    detections per tile, EPSG:3035, confidence, pixels (resumes)
    experiments/national/detections.parquet      merged detections, each kept once (--run)
    experiments/national/tile_stats.csv          per-tile counts and time (--run)

Model: the final model (F10), experiments/p2_rgb_s42/checkpoints/best_object_f1.pt. It is the Phase 2 RGB recipe
run with seed 42, which was fixed before any result was known (F3 default seed).
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.chips import stretch_to_uint8
from src.data.recipes import read_recipe_file
from src.models.inference import (
    OUTPUT_CRS,
    footprints_3035,
    merge_tiles,
    predict_tile,
    read_tile_outputs,
)

COMPOSITES = REPO_ROOT / "data" / "composites"
CHIPS = REPO_ROOT / "data" / "chips"
PROCESSED = REPO_ROOT / "data" / "processed"
OUT = REPO_ROOT / os.environ.get("MOTIONCB_NATIONAL_OUT", "experiments/national")
MODEL = REPO_ROOT / "experiments" / "p2_rgb_s42" / "checkpoints" / "best_object_f1.pt"
GATE_TILE = "31UGQ"
CONF = 0.25
MAX_REFLECTANCE = 0.20  # chips.stretch_max_reflectance
MIN_FRAGMENT_PX = 10  # chips.min_fragment_px
GT_MIN_PIXELS = 25  # 0.25 ha at 10 m pixels (100 m2 each; gt.min_area_ha)


def _peak_gb() -> float:
    """Peak resident memory of this process in GB (Windows reports bytes via getrusage on Linux; psutil is not used)."""
    try:
        import psutil

        return psutil.Process().memory_info().peak_wset / 1024**3
    except ImportError:
        return float("nan")


def check_chips_against_composite(tile: str, n: int = 20) -> dict[str, object]:
    """Read the chip PNG and the same window of the composite. The stretch and the channel order must match exactly."""
    index = pd.read_parquet(CHIPS / "chips_index.parquet")
    rows = index[(index["tile"].astype(str) == tile) & (index["keep"].astype(bool))]
    rows = rows.sample(n=min(n, len(rows)), random_state=42)
    import rasterio
    from rasterio.windows import Window

    max_abs = 0
    for row in rows.itertuples(index=False):
        png = REPO_ROOT / "data" / "yolo_p1" / "images" / str(row.split) / f"{row.chip_id}.png"
        stored = np.asarray(Image.open(png).convert("RGB"))
        with rasterio.open(COMPOSITES / f"{tile}_2024_summer.tif") as src:
            dn = src.read(window=Window(int(row.col_off), int(row.row_off), 512, 512))
        window = np.transpose(stretch_to_uint8(dn, MAX_REFLECTANCE), (1, 2, 0))
        max_abs = max(max_abs, int(np.abs(stored.astype(int) - window.astype(int)).max()))
    return {"chips_checked": len(rows), "max_abs_difference": max_abs}


def ground_truth_count(tile: str) -> int:
    """Ground-truth polygons whose centroid lies inside the tile footprint (EPSG:3035)."""
    polygons = gpd.read_parquet(PROCESSED / "gmpv_positives.parquet")
    footprint = footprints_3035(COMPOSITES)[tile]
    centroids = polygons.geometry.centroid
    return int(centroids.within(footprint).sum())


def run_tile(tile: str, model, out_dir: Path) -> tuple[gpd.GeoDataFrame, float]:
    started = time.perf_counter()
    composite = COMPOSITES / f"{tile}_2024_summer.tif"
    detections = predict_tile(composite, model, CONF, MAX_REFLECTANCE, MIN_FRAGMENT_PX)
    if len(detections):
        detections = detections.to_crs(OUTPUT_CRS)
    else:
        detections = gpd.GeoDataFrame({"tile": [], "conf": [], "n_pixels": []}, geometry=gpd.GeoSeries([], crs=OUTPUT_CRS))
    out_dir.mkdir(parents=True, exist_ok=True)
    detections.to_parquet(out_dir / f"{tile}.parquet", index=False)
    return detections, time.perf_counter() - started


def gate(model) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    chip_check = check_chips_against_composite(GATE_TILE)
    detections, seconds = run_tile(GATE_TILE, model, OUT / "tiles_gate")
    gt = ground_truth_count(GATE_TILE)
    # The ground truth has no polygon under 0.25 ha (GT_MIN_PIXELS). The gate compares like with like: detections of at
    # least that size. The raw count is reported too.
    matched = int((detections["n_pixels"] >= GT_MIN_PIXELS).sum()) if len(detections) else 0
    raw_ratio = len(detections) / gt if gt else float("nan")
    ratio = matched / gt if gt else float("nan")
    passed = (seconds < 15 * 60) and gt > 0 and (0.5 <= ratio <= 3.0)
    conf_values = np.sort(detections["conf"].to_numpy()) if len(detections) else np.array([])
    bins = [CONF, 0.35, 0.5, 0.65, 1.01]
    hist = np.histogram(conf_values, bins=bins)[0] if conf_values.size else np.zeros(len(bins) - 1, int)
    small_share = float((detections["n_pixels"] < GT_MIN_PIXELS).mean() * 100) if len(detections) else 0.0
    lines = [
        f"# Gate G-NAT on tile {GATE_TILE}",
        "",
        f"Result: **{'PASS' if passed else 'FAIL'}** on the area-matched count. Time {seconds / 60:.1f} min (limit 15).",
        f"- Detections of at least 0.25 ha / ground truth = {matched} / {gt} = {ratio:.2f} (band 0.5 to 3.0).",
        (f"- All detections / ground truth = {len(detections)} / {gt} = {raw_ratio:.2f} (outside the band; "
         f"{small_share:.0f} % of detections are under 0.25 ha)."),
        "",
        f"Chip check (stretch and channel order, PNG against composite window): {chip_check}",
        "",
        "| confidence bin | detections |",
        "|---|---|",
    ]
    for lo, hi, count in zip(bins[:-1], bins[1:], hist):
        lines.append(f"| {lo:.2f} to {min(hi, 1.0):.2f} | {int(count)} |")
    lines += ["", f"Peak process memory: {_peak_gb():.2f} GB. Model: {MODEL.relative_to(REPO_ROOT)}. Confidence threshold {CONF}."]
    (OUT / "gate_31UGQ.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return 0 if passed else 2


def run_all(model) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    tiles_dir = OUT / "tiles"
    stats_path = OUT / "tile_stats.csv"
    tiles = sorted(p.name.split("_")[0] for p in COMPOSITES.glob("*_2024_summer.tif"))
    new_file = not stats_path.exists()
    with stats_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if new_file:
            writer.writerow(["tile", "detections", "seconds"])
        for tile in tiles:
            done = tiles_dir / f"{tile}.parquet"
            if done.exists():
                continue
            detections, seconds = run_tile(tile, model, tiles_dir)
            writer.writerow([tile, len(detections), round(seconds, 1)])
            fh.flush()
            print(f"{tile}: {len(detections)} detections in {seconds / 60:.1f} min", flush=True)
    frames = read_tile_outputs(sorted(tiles_dir.glob("*.parquet")))
    merged = merge_tiles(frames, footprints_3035(COMPOSITES))
    merged.to_parquet(OUT / "detections.parquet", index=False)
    print(f"merged: {len(merged)} detections from {len(frames)} tiles", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--gate", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    decision = read_recipe_file()
    if decision["recipe"] != "RGB":
        raise SystemExit(f"predict_national supports the RGB recipe only, configs/recipe.yaml says {decision['recipe']}")
    if not MODEL.exists():
        raise SystemExit(f"final model missing: {MODEL} (run p2_rgb_s42 first)")
    from ultralytics import YOLO

    model = YOLO(str(MODEL))
    return gate(model) if args.gate else run_all(model)


if __name__ == "__main__":
    raise SystemExit(main())
