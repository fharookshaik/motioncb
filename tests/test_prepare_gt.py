"""Unit tests for ground-truth cleaning using small synthetic layers."""

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point, box

from src.data.prepare_gt import (
    ANALYSIS_CRS,
    add_geometric_area,
    aggregate_points,
    build_negative_zone,
    filter_geo_accuracy,
    filter_location,
    filter_min_area,
    filter_polygon_flags,
    join_points_to_polygons,
)

POSITIVE = ["Ground-mounted", "Agrivoltaics", "Big parking lot", "Floating-mounted"]


def _points(rows: list[dict]) -> gpd.GeoDataFrame:
    frame = pd.DataFrame(rows)
    frame["geometry"] = [Point(0, 0)] * len(frame)
    return gpd.GeoDataFrame(frame, geometry="geometry", crs=ANALYSIS_CRS)


def _square(side_m: float, x: float = 0.0, y: float = 0.0) -> object:
    return box(x, y, x + side_m, y + side_m)


def test_location_filter_keeps_only_positive_classes() -> None:
    pts = _points(
        [
            {"location": "Ground-mounted", "geo_accuracy": "1", "area_id": 1},
            {"location": "Rooftop", "geo_accuracy": "1", "area_id": 2},
        ]
    )
    kept = filter_location(pts, POSITIVE)
    assert list(kept["area_id"]) == [1]


def test_geo_accuracy_filter_accepts_text_and_float() -> None:
    pts = _points(
        [
            {"location": "Ground-mounted", "geo_accuracy": "1", "area_id": 1},
            {"location": "Ground-mounted", "geo_accuracy": "2", "area_id": 2},
            {"location": "Ground-mounted", "geo_accuracy": None, "area_id": 3},
        ]
    )
    assert list(filter_geo_accuracy(pts, 1)["area_id"]) == [1]


def test_aggregate_points_uses_most_frequent_location_and_flags_conflicts() -> None:
    pts = _points(
        [
            {"location": "Ground-mounted", "geo_accuracy": "1", "area_id": 7},
            {"location": "Ground-mounted", "geo_accuracy": "1", "area_id": 7},
            {"location": "Agrivoltaics", "geo_accuracy": "1", "area_id": 7},
            {"location": "Floating-mounted", "geo_accuracy": "1", "area_id": 8},
        ]
    )
    agg = aggregate_points(pts)
    assert agg.loc[7, "n_points"] == 3
    assert agg.loc[7, "location"] == "Ground-mounted"
    assert bool(agg.loc[7, "locations_conflict"]) is True
    assert bool(agg.loc[8, "locations_conflict"]) is False


def test_join_keeps_only_polygons_with_points() -> None:
    polys = gpd.GeoDataFrame(
        {"area_id": [1, 2]},
        geometry=[_square(100), _square(100, 500, 0)],
        crs=ANALYSIS_CRS,
    )
    agg = aggregate_points(
        _points([{"location": "Ground-mounted", "geo_accuracy": "1", "area_id": 1}])
    )
    joined = join_points_to_polygons(polys, agg)
    assert list(joined["area_id"]) == [1]
    assert joined.loc[0, "n_points"] == 1


def test_polygon_flag_filter() -> None:
    polys = gpd.GeoDataFrame(
        {
            "area_id": [1, 2, 3],
            "area_related": [1.0, 0.0, 1.0],
            "area_accuracy": [1.0, 1.0, 2.0],
        },
        geometry=[_square(100)] * 3,
        crs=ANALYSIS_CRS,
    )
    kept = filter_polygon_flags(polys, require_area_related=1, require_area_accuracy=1)
    assert list(kept["area_id"]) == [1]


def test_min_area_threshold_uses_geometric_hectares() -> None:
    polys = gpd.GeoDataFrame(
        {"area_id": [1, 2, 3]},
        geometry=[
            _square(31.6228),  # about 0.1 ha
            _square(50.0),  # 0.25 ha
            _square(100.0),  # 1.0 ha
        ],
        crs=ANALYSIS_CRS,
    )
    with_area = add_geometric_area(polys)
    assert with_area["area_ha"].round(2).tolist() == [0.10, 0.25, 1.00]
    assert list(filter_min_area(with_area, 0.25)["area_id"]) == [2, 3]
    assert list(filter_min_area(with_area, 0.5)["area_id"]) == [3]


def test_negative_zone_excludes_buffer_around_positives() -> None:
    germany = gpd.GeoSeries([box(0, 0, 100_000, 100_000)], crs=ANALYSIS_CRS)
    positives = gpd.GeoSeries([Point(50_000, 50_000).buffer(100)], crs=ANALYSIS_CRS)
    zone = build_negative_zone(positives, germany, buffer_m=2000.0).iloc[0]

    assert not zone.contains(Point(50_000, 50_000))
    assert not zone.contains(Point(50_000 + 1_500, 50_000))  # inside the 2 km buffer
    assert zone.contains(Point(50_000 + 2_500, 50_000))  # outside the buffer
    assert germany.iloc[0].contains(zone)
