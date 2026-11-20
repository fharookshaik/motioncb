"""Spatial splits for ground-truth polygons, using VG250 Bundesländer.

Each polygon is assigned to the Bundesland that contains its representative point.
A representative point is always inside the polygon, which avoids counting a polygon
in two states when it sits on a border.

Two split schemes are produced:
- ``split``: the Phase 0 holdout. Bundesländer listed in ``split.val_bundeslaender``
  are validation. All others are training.
- ``block_fold``: k spatial block folds (``split.block_folds``) from k-means on the
  representative-point coordinates. Phase 4 uses these folds for block cross-validation.
  Each fold is a spatially compact cluster. Clusters are not guaranteed to be
  contiguous regions, so the description in the thesis should say "compact clusters".

Outputs (EPSG:3035 for the analysis, no geometry in the table):
    data/processed/gmpv_splits.parquet    area_id, location, bundesland, split, block_fold, area_ha
    data/processed/split_summary.csv      counts per split, Bundesland, and fold
    data/processed/split_map.png          map of the Phase 0 split
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from omegaconf import DictConfig
from scipy.cluster.vq import kmeans2

ANALYSIS_CRS = "EPSG:3035"
STATE_LAYER = "vg250_lan"
EXPECTED_STATES = 16
LAND_GF_CODE = 4
SPLIT_VALUES = ("train", "val")


def load_states(vg250_path: str | Path) -> gpd.GeoDataFrame:
    """Return the 16 Bundesland land polygons with a ``bundesland`` name column.

    The layer also contains water and Bodensee features. Only GF == 4 (land area) is kept.
    """
    states = gpd.read_file(vg250_path, layer=STATE_LAYER).to_crs(ANALYSIS_CRS)
    land = states[pd.to_numeric(states["GF"], errors="coerce") == LAND_GF_CODE]
    land = land[["GEN", "geometry"]].rename(columns={"GEN": "bundesland"})
    if len(land) != EXPECTED_STATES:
        raise ValueError(f"Expected {EXPECTED_STATES} Bundesland land polygons, found {len(land)}")
    return land.reset_index(drop=True)


def assign_bundesland(
    polygons: gpd.GeoDataFrame, states: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Add a ``bundesland`` column from the state that contains each polygon's representative point.

    A representative point on a state border matches several states. The alphabetically first
    name wins, so the result is the same on every run. A point outside every state (for
    example offshore) gets the nearest state, and the count is printed.
    """
    anchors = gpd.GeoDataFrame(
        {"area_id": polygons["area_id"].to_numpy()},
        geometry=polygons.geometry.representative_point().values,
        index=polygons.index,
        crs=polygons.crs,
    )
    ordered_states = states.sort_values("bundesland").reset_index(drop=True)
    joined = gpd.sjoin_nearest(anchors, ordered_states, how="left", distance_col="distance_m")
    joined = joined[~joined.index.duplicated(keep="first")].reindex(polygons.index)

    outside = int((joined["distance_m"] > 0).sum())
    if outside:
        print(f"{outside} polygons lie outside every Bundesland; assigned to the nearest one.")
    missing = int(joined["bundesland"].isna().sum())
    if missing:
        raise ValueError(f"{missing} polygons have no Bundesland. Check the VG250 layer.")

    result = polygons.copy()
    result["bundesland"] = joined["bundesland"].to_numpy()
    return result


def assign_split(
    polygons: gpd.GeoDataFrame,
    val_bundeslaender: list[str],
    states: gpd.GeoDataFrame,
    test_bundeslaender: list[str] | None = None,
) -> gpd.GeoDataFrame:
    """Add ``split``: 'test' for the test BundeslAnder, 'val' for the validation ones, else 'train'.

    The lists must not overlap. An empty or missing test list gives the Phase 0 split.
    """
    test_bundeslaender = list(test_bundeslaender or [])
    known = set(states["bundesland"])
    unknown = [name for name in list(val_bundeslaender) + test_bundeslaender if name not in known]
    if unknown:
        raise ValueError(f"Unknown Bundesland names in split config: {unknown}")
    overlap = set(val_bundeslaender) & set(test_bundeslaender)
    if overlap:
        raise ValueError(f"Bundeslaender listed as both validation and test: {sorted(overlap)}")

    result = polygons.copy()
    in_bundesland = result["bundesland"]
    result["split"] = np.select(
        [in_bundesland.isin(test_bundeslaender), in_bundesland.isin(val_bundeslaender)],
        ["test", "val"],
        default="train",
    )
    return result

def assign_block_folds(polygons: gpd.GeoDataFrame, k: int, seed: int) -> np.ndarray:
    """Return a block fold number (0 to k-1) for each polygon, from k-means on coordinates.

    Coordinates are converted to kilometres before clustering so that k-means distances
    are on a sensible scale.
    """
    anchors = polygons.geometry.representative_point()
    xy = np.column_stack([anchors.x.to_numpy(), anchors.y.to_numpy()]) / 1000.0
    _, labels = kmeans2(xy, k, minit="++", seed=seed)
    counts = np.bincount(labels, minlength=k)
    if (counts == 0).any():
        raise ValueError(f"k-means produced an empty block fold: counts={counts.tolist()}")
    return labels.astype(int)


def summarise(table: pd.DataFrame) -> pd.DataFrame:
    """Count polygons and area by split, Bundesland, and block fold."""
    rows = []
    for level in ("split", "bundesland", "block_fold"):
        grouped = table.groupby(level)["area_ha"].agg(["size", "sum"]).reset_index()
        grouped.columns = [level, "polygons", "area_ha"]
        grouped.insert(0, "level", level)
        grouped = grouped.rename(columns={level: "value"})
        grouped["value"] = grouped["value"].astype(str)
        rows.append(grouped)
    return pd.concat(rows, ignore_index=True)


def plot_split_map(
    polygons: gpd.GeoDataFrame, states: gpd.GeoDataFrame, out_path: Path
) -> None:
    """Save a map with Bundesländer outlines and polygons coloured by split."""
    anchors = polygons.geometry.representative_point()
    colours = {"train": "#1f77b4", "val": "#d62728"}
    fig, ax = plt.subplots(figsize=(7, 9))
    states.plot(ax=ax, color="#f2f2f2", edgecolor="#999999", linewidth=0.5)
    for split_name, colour in colours.items():
        mask = polygons["split"].to_numpy() == split_name
        ax.scatter(
            anchors.x[mask] / 1000.0,
            anchors.y[mask] / 1000.0,
            s=2,
            c=colour,
            label=f"{split_name} ({int(mask.sum())})",
        )
    ax.set_title("Phase 0 spatial split (validation = Niedersachsen + Bayern)")
    ax.set_xlabel("EPSG:3035 easting (km)")
    ax.set_ylabel("EPSG:3035 northing (km)")
    ax.legend(markerscale=4, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run(cfg: DictConfig) -> pd.DataFrame:
    """Build the split table, summary, and map from the cleaned ground truth."""
    processed = Path(cfg.paths.processed)
    polygons = gpd.read_file(processed / "gmpv_positives.gpkg", layer="polygons")
    states = load_states(cfg.paths.vg250)

    table = assign_bundesland(polygons, states)
    table = assign_split(
        table,
        list(cfg.split.val_bundeslaender),
        states,
        test_bundeslaender=list(cfg.split.get("test_bundeslaender", []) or []),
    )
    table["block_fold"] = assign_block_folds(table, int(cfg.split.block_folds), int(cfg.seed))

    split_table = pd.DataFrame(table.drop(columns="geometry"))[
        ["area_id", "location", "bundesland", "split", "block_fold", "area_ha"]
    ]
    split_table.to_parquet(processed / "gmpv_splits.parquet", index=False)

    summary = summarise(split_table)
    summary.to_csv(processed / "split_summary.csv", index=False)
    plot_split_map(table, states, processed / "split_map.png")

    print(f"Polygons: {len(split_table)}  states: {len(states)}")
    print(summary[summary["level"] == "split"].to_string(index=False))
    print(summary[summary["level"] == "bundesland"].to_string(index=False))
    print(summary[summary["level"] == "block_fold"].to_string(index=False))
    print(f"Wrote {processed / 'gmpv_splits.parquet'}")
    return summary


if __name__ == "__main__":
    import sys

    from hydra import compose, initialize

    with initialize(version_base="1.3", config_path="../../configs"):
        run_cfg = compose(config_name="phase0_baseline", overrides=sys.argv[1:])
    run(run_cfg)
