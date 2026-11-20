"""Ground-truth cleaning for V20260203 ground-mounted PV installations.

Steps. Each step prints its counts and is written to gt_filter_report.csv:

1. Keep points whose ``location`` is one of the positive classes.
2. Keep points whose ``geo_accuracy`` equals the required value.
3. Join points to polygons on ``area_id``. Several points can share one polygon.
   Each polygon gets its most frequent location. Conflicts are counted and reported.
4. Keep polygons whose ``area_related`` and ``area_accuracy`` match the required values.
5. Keep polygons at or above the minimum area, computed geometrically in EPSG:3035.

Negative zone: Germany minus a buffer (default 2 km) around every joined positive from
step 3. The buffer uses all positives before steps 4 and 5, so an installation that is
dropped as a training target is never sampled as a hard negative.

Outputs (all in EPSG:3035, the equal-area analysis CRS):
    gmpv_positives.gpkg       layers ``polygons`` and ``points``
    gmpv_positives.parquet    polygons as GeoParquet
    negative_zone.gpkg        hard-negative sampling area
    gt_filter_report.csv      counts after each step
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
from omegaconf import DictConfig
from shapely.ops import unary_union

ANALYSIS_CRS = "EPSG:3035"
GERMANY_LAYER = "vg250_sta"
POLYGON_OUTPUT_COLUMNS = [
    "area_id",
    "location",
    "n_points",
    "locations_conflict",
    "area_size_ha",
    "area_ha",
    "area_accuracy",
    "area_related",
    "geometry",
]
POINT_OUTPUT_COLUMNS = [
    "area_id",
    "location",
    "geo_accuracy",
    "installed_capacity",
    "commissioning_date",
    "reference_id",
    "geometry",
]


class Audit:
    """Collects and prints the count after each cleaning step."""

    def __init__(self) -> None:
        self.rows: list[dict[str, object]] = []

    def record(
        self,
        step: str,
        points: int | None = None,
        polygons: int | None = None,
    ) -> None:
        self.rows.append({"step": step, "points": points, "polygons": polygons})
        point_text = "-" if points is None else str(points)
        polygon_text = "-" if polygons is None else str(polygons)
        print(f"{step:<55} points={point_text:>6}  polygons={polygon_text:>6}")

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def print_value_counts(title: str, series: pd.Series) -> None:
    """Print a column's value counts, including missing values."""
    print(f"\n{title}")
    print(series.value_counts(dropna=False).to_string())
    print()


def _equals_number(series: pd.Series, value: float) -> pd.Series:
    """Compare a column with a number, accepting text such as '1' or floats such as 1.0."""
    return pd.to_numeric(series, errors="coerce") == float(value)


def filter_location(points: gpd.GeoDataFrame, positive_locations: list[str]) -> gpd.GeoDataFrame:
    """Keep points whose location is one of the positive classes."""
    return points[points["location"].isin(positive_locations)]


def filter_geo_accuracy(points: gpd.GeoDataFrame, required: float) -> gpd.GeoDataFrame:
    """Keep points with the required geo_accuracy."""
    return points[_equals_number(points["geo_accuracy"], required)]


def aggregate_points(points: gpd.GeoDataFrame) -> pd.DataFrame:
    """Summarise kept points per polygon (area_id).

    Returns one row per area_id with the number of points, the most frequent location,
    and whether the points disagree on location.
    """
    grouped = points.groupby("area_id")["location"]
    return pd.DataFrame(
        {
            "n_points": grouped.size(),
            "location": grouped.agg(lambda s: s.mode().iat[0]),
            "locations_conflict": grouped.nunique() > 1,
        }
    )


def join_points_to_polygons(
    polygons: gpd.GeoDataFrame, aggregated: pd.DataFrame
) -> gpd.GeoDataFrame:
    """Keep polygons that have at least one kept point, and attach the point summary."""
    return polygons.merge(aggregated, left_on="area_id", right_index=True, how="inner")


def filter_polygon_flags(
    polygons: gpd.GeoDataFrame,
    require_area_related: float,
    require_area_accuracy: float,
) -> gpd.GeoDataFrame:
    """Keep polygons whose area_related and area_accuracy match the required values."""
    keep = _equals_number(polygons["area_related"], require_area_related) & _equals_number(
        polygons["area_accuracy"], require_area_accuracy
    )
    return polygons[keep]


def add_geometric_area(polygons: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Add area_ha computed from geometry in EPSG:3035 (1 ha = 10,000 m²)."""
    result = polygons.copy()
    result["area_ha"] = result.geometry.area / 10_000.0
    return result


def filter_min_area(polygons: gpd.GeoDataFrame, min_area_ha: float) -> gpd.GeoDataFrame:
    """Keep polygons with area_ha >= min_area_ha."""
    return polygons[polygons["area_ha"] >= min_area_ha]


def build_negative_zone(
    positives: gpd.GeoSeries,
    germany: gpd.GeoSeries,
    buffer_m: float,
) -> gpd.GeoSeries:
    """Return the part of Germany more than buffer_m metres from every positive.

    ``positives`` and ``germany`` must be in the same projected CRS.
    """
    buffered = unary_union(positives.buffer(buffer_m).values)
    zone = germany.iloc[0].difference(buffered)
    return gpd.GeoSeries([zone], crs=germany.crs)


def load_germany_outline(vg250_path: str | Path) -> gpd.GeoSeries:
    """Return Germany's land area from VG250, dissolved to one geometry, in EPSG:3035.

    The vg250_sta layer also contains water and maritime features. GF == 4 marks the
    land area (Landflaeche). Other GF values are excluded so the negative zone does not
    include the sea.
    """
    states = gpd.read_file(vg250_path, layer=GERMANY_LAYER).to_crs(ANALYSIS_CRS)
    land = states[pd.to_numeric(states["GF"], errors="coerce") == 4]
    outline = unary_union(land.geometry.values)
    print(f"Germany land outline: {outline.area / 1e6:,.0f} km2 ({len(land)} feature)")
    return gpd.GeoSeries([outline], crs=ANALYSIS_CRS)


def run(cfg: DictConfig) -> pd.DataFrame:
    """Run the full ground-truth cleaning and write the outputs. Returns the step report."""
    gt = cfg.gt
    out_dir = Path(cfg.paths.processed)
    out_dir.mkdir(parents=True, exist_ok=True)
    audit = Audit()

    points = gpd.read_file(cfg.paths.gt_points).to_crs(ANALYSIS_CRS)
    polygons = gpd.read_file(cfg.paths.gt_polygons).to_crs(ANALYSIS_CRS)
    audit.record("input", len(points), len(polygons))

    print("Original value counts")
    print_value_counts("points.location", points["location"])
    print_value_counts("points.geo_accuracy", points["geo_accuracy"])
    print_value_counts("polygons.area_accuracy", polygons["area_accuracy"])
    print_value_counts("polygons.area_related", polygons["area_related"])

    points = filter_location(points, list(gt.positive_locations))
    audit.record("1. location in positive classes", len(points))

    points = filter_geo_accuracy(points, gt.require_geo_accuracy)
    audit.record("2. geo_accuracy == required", len(points))

    aggregated = aggregate_points(points)
    conflicts = int(aggregated["locations_conflict"].sum())
    print(f"Polygons whose points disagree on location: {conflicts} (most frequent location used)")
    joined = join_points_to_polygons(polygons, aggregated)
    points = points[points["area_id"].isin(joined["area_id"])]
    audit.record("3. join points to polygons on area_id", len(points), len(joined))

    germany = load_germany_outline(cfg.paths.vg250)
    zone = build_negative_zone(joined.geometry, germany, gt.negative_buffer_km * 1000.0)
    zone_gdf = gpd.GeoDataFrame(
        {"buffer_km": [gt.negative_buffer_km], "area_km2": [zone.area.iloc[0] / 1e6]},
        geometry=zone,
        crs=ANALYSIS_CRS,
    )
    zone_gdf.to_file(out_dir / "negative_zone.gpkg", layer="negative_zone", driver="GPKG")
    print(f"Negative zone area: {zone_gdf['area_km2'].iloc[0]:,.0f} km2")

    kept = filter_polygon_flags(joined, gt.require_area_related, gt.require_area_accuracy)
    audit.record("4. area_related and area_accuracy == required", None, len(kept))

    kept = add_geometric_area(kept)
    kept = filter_min_area(kept, gt.min_area_ha)
    audit.record(f"5. area_ha >= {gt.min_area_ha} ha", None, len(kept))

    polygon_out = kept.assign(area_size_ha=kept["area_size"])[POLYGON_OUTPUT_COLUMNS]
    point_out = points[points["area_id"].isin(kept["area_id"])]
    point_out = point_out[POINT_OUTPUT_COLUMNS]

    gpkg = out_dir / "gmpv_positives.gpkg"
    polygon_out.to_file(gpkg, layer="polygons", driver="GPKG")
    point_out.to_file(gpkg, layer="points", driver="GPKG")
    polygon_out.to_parquet(out_dir / "gmpv_positives.parquet", index=False)

    report = audit.to_frame()
    report.to_csv(out_dir / "gt_filter_report.csv", index=False)
    print(f"\nWrote {len(polygon_out)} polygons and {len(point_out)} points to {gpkg}")
    return report


if __name__ == "__main__":
    import sys

    from hydra import compose, initialize

    with initialize(version_base="1.3", config_path="../../configs"):
        run_cfg = compose(config_name="phase0_baseline", overrides=sys.argv[1:])
    run(run_cfg)
