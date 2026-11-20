"""Tests for spatial split assignment using synthetic Bundesland squares."""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from src.data.prepare_gt import ANALYSIS_CRS
from src.data.splits import (
    assign_block_folds,
    assign_bundesland,
    assign_split,
)


@pytest.fixture
def states() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"bundesland": ["North", "South", "East"]},
        geometry=[
            box(0, 0, 10_000, 10_000),
            box(0, 10_000, 10_000, 20_000),
            box(10_000, 0, 20_000, 10_000),
        ],
        crs=ANALYSIS_CRS,
    )


@pytest.fixture
def polygons() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"area_id": [1, 2, 3, 4], "area_ha": [1.0, 2.0, 3.0, 4.0]},
        geometry=[
            box(1_000, 1_000, 1_500, 1_500),  # North
            box(1_000, 11_000, 1_500, 11_500),  # South
            box(12_000, 1_000, 12_500, 1_500),  # East
            box(9_800, 9_800, 10_200, 10_200),  # straddles the North/South/East corner
        ],
        crs=ANALYSIS_CRS,
    )


def test_bundesland_assignment_uses_representative_point(states, polygons) -> None:
    result = assign_bundesland(polygons, states)
    assert len(result) == len(polygons)
    assert list(result["bundesland"][:3]) == ["North", "South", "East"]
    assert result["bundesland"].notna().all()


def test_each_polygon_gets_exactly_one_split(states, polygons) -> None:
    table = assign_split(assign_bundesland(polygons, states), ["South"], states)
    assert set(table["split"]) <= {"train", "val"}
    assert table["split"].notna().all()
    assert list(table.loc[table["bundesland"] == "South", "split"].unique()) == ["val"]
    assert (table.loc[table["bundesland"] != "South", "split"] == "train").all()


def test_unknown_bundesland_name_raises(states, polygons) -> None:
    table = assign_bundesland(polygons, states)
    with pytest.raises(ValueError, match="Unknown Bundesland"):
        assign_split(table, ["Atlantis"], states)


def test_block_folds_are_deterministic_and_cover_k(states) -> None:
    rng = np.random.default_rng(0)
    points = gpd.GeoDataFrame(
        geometry=[
            box(x, y, x + 10, y + 10)
            for x, y in rng.uniform(0, 20_000, size=(60, 2))
        ],
        crs=ANALYSIS_CRS,
    )
    first = assign_block_folds(points, k=5, seed=42)
    second = assign_block_folds(points, k=5, seed=42)
    assert np.array_equal(first, second)
    assert set(first.tolist()) == {0, 1, 2, 3, 4}

def test_test_bundeslaender_are_separate_from_validation() -> None:
    import geopandas as gpd
    import pandas as pd
    import pytest
    from shapely.geometry import Point

    from src.data.splits import assign_split

    polygons = gpd.GeoDataFrame(
        {"bundesland": ["A", "B", "C", "A"]},
        geometry=[Point(0, 0), Point(1, 0), Point(2, 0), Point(3, 0)],
    )
    states = pd.DataFrame({"bundesland": ["A", "B", "C"]})
    out = assign_split(polygons, ["A"], states, test_bundeslaender=["B"])
    assert out["split"].tolist() == ["val", "test", "train", "val"]

    with pytest.raises(ValueError, match="both validation and test"):
        assign_split(polygons, ["A"], states, test_bundeslaender=["A"])
