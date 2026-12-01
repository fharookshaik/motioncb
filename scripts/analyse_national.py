"""Error analysis of the national inference run (runbook N2).

Usage:
    uv run python scripts/analyse_national.py            # reads experiments/national/tiles/*.parquet

Matching: greedy one-to-one by IoU, for IoU 0.3 and 0.5, between detections and ground-truth polygons (EPSG:3035).
Scoring uses detections of at least 0.25 ha (GT_MIN_PIXELS). Smaller detections are counted separately, because the
ground truth has no polygon under 0.25 ha. Detections belong to the Bundesland that contains their centroid. Ground
truth belongs to the state of its polygon (gmpv_splits). Headline numbers use the test states Baden-Wuerttemberg and
Sachsen-Anhalt only. Other states are labelled "seen during training or checkpoint selection".

False alarms per 1,000 km2 are scored detections that match no ground truth, inside the negative zone (the area the
negative chips were drawn from), divided by the zone area.

Outputs in experiments/summary/: national.md, by_bundesland.csv, national_map.png, overlays/ (FP and FN examples).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from PIL import Image, ImageDraw
from rasterio.windows import Window
from shapely.strtree import STRtree

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.chips import read_grid, stretch_to_uint8
from src.models.inference import (
    OUTPUT_CRS,
    footprints_3035,
    merge_tiles,
    read_tile_outputs,
)

TILES = REPO / os.environ.get("MOTIONCB_NATIONAL_OUT", "experiments/national") / "tiles"
COMPOSITES = REPO / "data" / "composites"
VG250 = REPO / "data" / "raw" / "bkg_vg250" / "vg250_ebenen_0101" / "DE_VG250.gpkg"
PROCESSED = REPO / "data" / "processed"
OUT = REPO / os.environ.get("MOTIONCB_SUMMARY_DIR", "experiments/summary")
TEST_STATES = ("Baden-Württemberg", "Sachsen-Anhalt")
GT_MIN_PIXELS = 25  # 0.25 ha at 10 m (100 m2 per pixel, so 2,500 m2 = 25 px)
SIZE_BINS_HA = (1.0, 5.0)
CONF_LEVELS = (0.25, 0.35, 0.5, 0.65)
N_EXAMPLES = 20
EXAMPLE_HALF = 128  # overlay crop: 256 px around the centroid


def load_inputs() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame, float]:
    footprints = footprints_3035(COMPOSITES)
    tile_files = sorted(TILES.glob("*.parquet"))
    done = {p.stem for p in tile_files}
    footprints = {t: f for t, f in footprints.items() if t in done}
    frames = read_tile_outputs(tile_files)
    dets = merge_tiles(frames, footprints)
    all_dets = dets
    dets = dets[dets["n_pixels"].astype(int) >= GT_MIN_PIXELS].copy()
    dets["conf"] = dets["conf"].astype(float)

    states = gpd.read_file(VG250, layer="vg250_lan").to_crs(OUTPUT_CRS)[["GEN", "geometry"]].rename(columns={"GEN": "state"})
    gt = gpd.read_parquet(PROCESSED / "gmpv_positives.parquet").to_crs(OUTPUT_CRS)[["area_id", "geometry"]]
    splits = pd.read_parquet(PROCESSED / "gmpv_splits.parquet")[["area_id", "bundesland", "split", "location"]]
    gt = gt.merge(splits, on="area_id", how="left")
    covered = gpd.GeoSeries(list(footprints.values()), crs=OUTPUT_CRS).union_all()
    gt = gt[gt.geometry.centroid.within(covered)].reset_index(drop=True)
    gt["area_ha"] = gt.geometry.area / 1e4

    negzone = gpd.read_file(PROCESSED / "negative_zone.gpkg").to_crs(OUTPUT_CRS)
    zone_km2 = float(negzone.geometry.area.sum() / 1e6)
    return dets, gt, states, all_dets, zone_km2


def state_of(points: gpd.GeoSeries, states: gpd.GeoDataFrame) -> list[str | None]:
    joined = gpd.sjoin(gpd.GeoDataFrame(geometry=points.values, crs=OUTPUT_CRS), states, how="left", predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")]
    return [None if pd.isna(s) else str(s) for s in joined["state"].reindex(range(len(points))).to_numpy()]


def greedy_match(dets: gpd.GeoDataFrame, gt: gpd.GeoDataFrame, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Matched flags for detections and ground truth (one-to-one, greedy by IoU, IoU >= threshold)."""
    det_geoms = dets.geometry.values
    gt_geoms = gt.geometry.values
    matched_det = np.zeros(len(dets), dtype=bool)
    matched_gt = np.zeros(len(gt), dtype=bool)
    if len(dets) == 0 or len(gt) == 0:
        return matched_det, matched_gt
    tree = STRtree(gt_geoms)
    pairs = []
    for i, geom in enumerate(det_geoms):
        for j in tree.query(geom, predicate="intersects"):
            inter = geom.intersection(gt_geoms[j]).area
            union = geom.union(gt_geoms[j]).area
            iou = inter / union if union > 0 else 0.0
            if iou >= threshold:
                pairs.append((iou, i, int(j)))
    for _, i, j in sorted(pairs, reverse=True):
        if not matched_det[i] and not matched_gt[j]:
            matched_det[i] = True
            matched_gt[j] = True
    return matched_det, matched_gt


def prf(tp: int, n_pred: int, n_gt: int) -> tuple[float, float, float]:
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gt if n_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def size_bin(area_ha: float) -> str:
    if area_ha < SIZE_BINS_HA[0]:
        return "small (<1 ha)"
    if area_ha <= SIZE_BINS_HA[1]:
        return "medium (1-5 ha)"
    return "large (>5 ha)"


def score(dets: gpd.GeoDataFrame, gt: gpd.GeoDataFrame, conf: float, iou: float) -> dict[str, float]:
    sel = dets[dets["conf"] >= conf].reset_index(drop=True)
    md = greedy_match(sel, gt, iou)[0]
    p, r, f = prf(int(md.sum()), len(sel), len(gt))
    return {"precision": p, "recall": r, "f1": f, "detections": len(sel), "tp": int(md.sum()), "gt": len(gt)}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "overlays").mkdir(parents=True, exist_ok=True)
    dets, gt, states, all_dets, zone_km2 = load_inputs()
    small_dets = len(all_dets) - len(dets)

    dets["state"] = state_of(dets.geometry.centroid, states)
    gt["state_geo"] = state_of(gt.geometry.centroid, states)
    gt["state"] = gt["bundesland"].astype(str)
    gt["is_test_state"] = gt["state"].isin(TEST_STATES)
    dets["is_test_state"] = dets["state"].isin(TEST_STATES)

    matched = {thr: greedy_match(dets, gt, thr) for thr in (0.3, 0.5)}
    dets["matched_05"] = matched[0.5][0]
    dets["matched_03"] = matched[0.3][0]
    gt["matched_05"] = matched[0.5][1]
    gt["matched_03"] = matched[0.3][1]

    lines = ["# National inference error analysis (N2)", ""]
    lines.append(f"Tiles analysed: {len(list(TILES.glob('*.parquet')))} of 69. Scored detections (>= 0.25 ha): {len(dets)}. "
                 f"Smaller detections (not scored): {small_dets}. Ground-truth polygons in covered area: {len(gt)}.")
    lines.append("")
    lines.append("## Headline (test states only: Baden-Württemberg, Sachsen-Anhalt)")
    lines.append("")
    lines.append("| conf | IoU | precision | recall | F1 | detections | GT |")
    lines.append("|---|---|---|---|---|---|---|")
    test_dets = dets[dets["is_test_state"]]
    test_gt = gt[gt["is_test_state"]]
    for conf in CONF_LEVELS:
        for iou in (0.3, 0.5):
            s = score(test_dets, test_gt, conf, iou)
            lines.append(f"| {conf} | {iou} | {s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f} | "
                         f"{s['detections']} | {s['gt']} |")
    lines.append("")
    lines.append("## Diagnostic: ground-truth polygons touched by any detection (test states, conf 0.25)")
    lines.append("")
    touched = int(sum(test_gt.geometry.intersects(test_dets.geometry.union_all())))
    lines.append(f"{touched} of {len(test_gt)} test-state GT polygons overlap at least one scored detection. "
                 "Low touch with low recall means missed sites. High touch with low recall means merged components "
                 "or a misregistration.")
    lines.append("")
    lines.append("## All covered states (other states were seen during training or checkpoint selection)")
    lines.append("")
    lines.append("| conf | IoU | precision | recall | F1 | detections | GT |")
    lines.append("|---|---|---|---|---|---|---|")
    for conf in CONF_LEVELS:
        for iou in (0.3, 0.5):
            s = score(dets, gt, conf, iou)
            lines.append(f"| {conf} | {iou} | {s['precision']:.3f} | {s['recall']:.3f} | {s['f1']:.3f} | "
                         f"{s['detections']} | {s['gt']} |")

    lines.append("")
    lines.append("## Recall by GT size (test states, IoU 0.5, conf 0.25)")
    lines.append("")
    lines.append("| size bin | GT | matched | recall |")
    lines.append("|---|---|---|---|")
    test_gt = test_gt.assign(bin=test_gt["area_ha"].map(size_bin))
    for name, group in test_gt.groupby("bin"):
        hit = int(group["matched_05"].sum())
        lines.append(f"| {name} | {len(group)} | {hit} | {hit / len(group):.3f} |")

    gt_b = test_gt.assign(bin=test_gt["area_ha"].map(size_bin))[["geometry", "area_ha", "bin"]].reset_index(names="gt_id")
    det_b = gpd.GeoDataFrame({"det_ha": test_dets.geometry.area / 1e4}, geometry=test_dets.geometry.values, crs=OUTPUT_CRS)
    hits = gpd.sjoin(gt_b, det_b, how="inner", predicate="intersects")
    hits["ratio"] = hits["det_ha"] / hits["area_ha"]
    ratio = hits.groupby("gt_id")["ratio"].median()
    lines.append("")
    lines.append("## Diagnostic: overlap and detection size by GT size (test states, conf 0.25)")
    lines.append("")
    lines.append("| size bin | GT | overlapped by a detection | share | matched at IoU 0.5 | median detection/GT area (overlapped) |")
    lines.append("|---|---|---|---|---|---|")
    for name, group in gt_b.groupby("bin"):
        ids = group["gt_id"]
        n_over = int(ids.isin(hits["gt_id"]).sum())
        med = float(ratio.reindex(ids).dropna().median()) if n_over else float("nan")
        m05 = int(test_gt.loc[ids.values, "matched_05"].sum())
        lines.append(f"| {name} | {len(group)} | {n_over} | {n_over / len(group):.3f} | {m05} | {med:.2f} |")

    lines.append("")
    lines.append("")
    lines.append("## Recall by location class (E4; test states, IoU 0.5, conf 0.25; final model p2_rgb_s42)")
    lines.append("")
    lines.append("| location | GT | matched | recall |")
    lines.append("|---|---|---|---|")
    for name, group in test_gt.groupby("location"):
        hit = int(group["matched_05"].sum())
        lines.append(f"| {name} | {len(group)} | {hit} | {hit / len(group):.3f} |")
    lines.append("Classes with fewer than 30 test polygons are too small for a separate class (E4 rule); their recall is reported only.")
    lines.append("")
    lines.append("## False alarms per 1,000 km2 of negative zone (scored detections without a match at IoU 0.3)")
    lines.append("")
    lines.append(f"Negative zone area: {zone_km2:,.0f} km2.")
    lines.append("")
    lines.append("| conf | false alarms | per 1,000 km2 |")
    lines.append("|---|---|---|")
    negzone = gpd.read_file(PROCESSED / "negative_zone.gpkg").to_crs(OUTPUT_CRS)
    in_zone = dets.geometry.centroid.within(negzone.geometry.union_all()).to_numpy()
    for conf in CONF_LEVELS:
        fa = int(((dets["conf"] >= conf) & (~dets["matched_03"]) & in_zone).sum())
        lines.append(f"| {conf} | {fa} | {fa / zone_km2 * 1000:.3f} |")

    rows = []
    for state, group in dets.groupby("state", dropna=False):
        g_gt = gt[gt["state"] == state] if state is not None else gt.iloc[0:0]
        rows.append({
            "state": state,
            "role": "test" if state in TEST_STATES else "seen in training or checkpoint selection",
            "detections": len(group),
            "gt": len(g_gt),
            "recall_iou05_conf025": round(float(g_gt["matched_05"].mean()), 4) if len(g_gt) else np.nan,
            "precision_iou05_conf025": round(float(group["matched_05"].mean()), 4) if len(group) else np.nan,
        })
    by_state = pd.DataFrame(rows)
    by_state.to_csv(OUT / "by_bundesland.csv", index=False)
    lines += ["", "Per Bundesland: see by_bundesland.csv.", ""]

    fig, ax = plt.subplots(figsize=(7, 8))
    gt.sample(min(len(gt), 4000), random_state=42).geometry.centroid.plot(ax=ax, color="green", markersize=1, label="GT")
    dets.sample(min(len(dets), 4000), random_state=42).geometry.centroid.plot(ax=ax, color="red", markersize=1, label="detections")
    ax.set_title("National run, centroids (sample)")
    ax.legend()
    ax.set_axis_off()
    fig.savefig(OUT / "national_map.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    write_examples(dets, gt, lines)
    (OUT / "national.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]), flush=True)
    return 0


def _overlay(point: tuple[float, float], polys_gt: list, polys_det: list, path: Path) -> bool:
    """A 256 px crop of the composite around a 3035 point, with GT in green and detections in red."""
    footprints = footprints_3035(COMPOSITES)
    for tile, footprint in sorted(footprints.items()):
        if not footprint.contains(gpd_point(point)):
            continue
        composite = COMPOSITES / f"{tile}_2024_summer.tif"
        grid = read_grid(composite)
        to_tile = gpd.GeoSeries([gpd_point(point)], crs=OUTPUT_CRS).to_crs(grid.crs).iloc[0]
        col = int((to_tile.x - grid.x0) / 10.0)
        row = int((grid.y0 - to_tile.y) / 10.0)
        r0, c0 = max(row - EXAMPLE_HALF, 0), max(col - EXAMPLE_HALF, 0)
        with rasterio.open(composite) as src:
            dn = src.read(window=Window(c0, r0, 2 * EXAMPLE_HALF, 2 * EXAMPLE_HALF), boundless=True, fill_value=0)
            transform = src.window_transform(Window(c0, r0, 2 * EXAMPLE_HALF, 2 * EXAMPLE_HALF))
        rgb = np.transpose(stretch_to_uint8(dn, 0.20), (1, 2, 0))
        img = Image.fromarray(rgb, mode="RGB")
        draw = ImageDraw.Draw(img)
        for geoms, colour in ((polys_gt, (0, 255, 0)), (polys_det, (255, 0, 0))):
            for geom in geoms:
                g = gpd.GeoSeries([geom], crs=OUTPUT_CRS).to_crs(grid.crs).iloc[0]
                parts = list(g.geoms) if g.geom_type == "MultiPolygon" else [g]
                for part in parts:
                    xs, ys = [], []
                    for x, y in part.exterior.coords:
                        px, py = ~transform * (x, y)
                        xs.append(px)
                        ys.append(py)
                    if xs:
                        draw.line(list(zip(xs, ys)) + [(xs[0], ys[0])], fill=colour, width=2)
        img.save(path)
        return True
    return False


def gpd_point(point: tuple[float, float]):
    from shapely.geometry import Point

    return Point(point)


def write_examples(dets: gpd.GeoDataFrame, gt: gpd.GeoDataFrame, lines: list[str]) -> None:
    """20 false positives (scored, unmatched at IoU 0.5, highest confidence first) and 20 false negatives (test GT)."""
    fp = dets[~dets["matched_05"]].sort_values("conf", ascending=False).head(N_EXAMPLES)
    fn = gt[(~gt["matched_05"]) & gt["is_test_state"]].sort_values("area_ha", ascending=False).head(N_EXAMPLES)
    written_fp = written_fn = 0
    for k, (_, row) in enumerate(fp.iterrows()):
        point = (row.geometry.centroid.x, row.geometry.centroid.y)
        neighbours = [g for g in gt.geometry.values if g.distance(row.geometry) < 300]
        if _overlay(point, neighbours, [row.geometry], OUT / "overlays" / f"fp_{k:02d}.png"):
            written_fp += 1
    for k, (_, row) in enumerate(fn.iterrows()):
        point = (row.geometry.centroid.x, row.geometry.centroid.y)
        neighbours = [d for d in dets.geometry.values if d.distance(row.geometry) < 300]
        if _overlay(point, [row.geometry], neighbours, OUT / "overlays" / f"fn_{k:02d}.png"):
            written_fn += 1
    lines += ["", (f"Overlays written: {written_fp} false positives (fp_*.png), {written_fn} false negatives (fn_*.png). "
                   "Green = ground truth, red = detection. Caveat: rooftop PV and some real ground-mounted parks are not "
                   "in the ground truth, so precision is a lower bound.")]


if __name__ == "__main__":
    raise SystemExit(main())
