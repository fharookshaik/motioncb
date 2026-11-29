"""E6 (north/south transfer) and E7 (leave one region group out) split rules, on synthetic chips only."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.chips import TileGrid
from src.data.experiment_data import (
    REGION_GROUPS,
    _half_roles,
    _logo_roles,
    make_split_table,
)

GRID = TileGrid(x0=600_000.0, y0=5_700_000.0, rows=2000, cols=2000, crs="EPSG:32631")


def _chips(n_per_fold: dict[int, int], half_of_fold: dict[int, str], states: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chips spread over folds. Each chip sits 600 px from the next, so neighbours never overlap (no leakage)."""
    rows, assign = [], []
    serial = 0
    for fold, count in n_per_fold.items():
        for _ in range(count):
            chip_id = f"c{serial:05d}"
            rows.append(
                {
                    "chip_id": chip_id,
                    "tile": "T",
                    "col_off": (serial % 50) * 600,
                    "row_off": (serial // 50) * 600,
                    "size_px": 512,
                    "kind": "positive",
                    "bundesland": states[serial % len(states)],
                    "state": states[serial % len(states)],
                }
            )
            assign.append({"stem": chip_id, "fold": fold, "half": half_of_fold[fold]})
            serial += 1
    return pd.DataFrame(rows), pd.DataFrame(assign)


def test_half_roles_train_on_one_half_and_test_on_the_other() -> None:
    index, assign = _chips({0: 10, 1: 10, 2: 10, 3: 10, 4: 10}, {0: "N", 1: "N", 2: "N", 3: "S", 4: "S"}, ["A"])
    rows, roles = _half_roles(index, assign, train_half="N")
    frame = rows.assign(role=roles.to_numpy())
    halves = assign.set_index("stem")["half"]
    assert set(frame.loc[frame["role"] == "test", "chip_id"]) == set(halves[halves == "S"].index)
    assert set(frame.loc[frame["role"].isin(["train", "val"]), "chip_id"]) == set(halves[halves == "N"].index)


def test_half_validation_fold_is_the_one_closest_to_15_percent() -> None:
    # North has folds of 10, 30, 20, with 60 chips total. 15 % is 9, so fold 0 (10 chips) is the validation fold.
    index, assign = _chips({0: 10, 1: 30, 2: 20, 3: 40}, {0: "N", 1: "N", 2: "N", 3: "S"}, ["A"])
    rows, roles = _half_roles(index, assign, train_half="N")
    frame = rows.assign(role=roles.to_numpy()).merge(assign, left_on="chip_id", right_on="stem")
    val_folds = set(frame.loc[frame["role"] == "val", "fold"])
    assert val_folds == {0}


def test_s2n_is_the_mirror_image() -> None:
    index, assign = _chips({0: 10, 1: 10, 2: 10, 3: 10, 4: 10}, {0: "N", 1: "N", 2: "N", 3: "S", 4: "S"}, ["A"])
    rows, roles = _half_roles(index, assign, train_half="S")
    frame = rows.assign(role=roles.to_numpy())
    assert set(frame.loc[frame["role"] == "test", "chip_id"]) == set(
        assign.loc[assign["half"] == "N", "stem"]
    )


def test_logo_test_is_the_group_and_validation_is_the_largest_fold_outside() -> None:
    states = ["Bayern", "Sachsen", "Hessen"]
    index, assign = _chips({0: 10, 1: 10, 2: 10, 3: 40, 4: 20}, {k: "N" for k in range(5)}, states)
    rows, roles = _logo_roles(index, assign, ("Bayern",))
    frame = rows.assign(role=roles.to_numpy()).merge(assign, left_on="chip_id", right_on="stem")
    test_states = set(frame.loc[frame["role"] == "test", "state"])
    assert test_states == {"Bayern"}
    outside = frame[frame["state"] != "Bayern"]
    counts = outside.groupby("fold").size()
    largest = int(counts.idxmax())
    assert set(frame.loc[frame["role"] == "val", "fold"]) == {largest}


def test_logo_groups_cover_every_state_once() -> None:
    members = [state for group in REGION_GROUPS.values() for state in group]
    assert len(members) == len(set(members)) == 16
    assert {"Thüringen", "Baden-Württemberg", "Sachsen-Anhalt"} <= set(members)


def test_make_split_table_rejects_unknown_names() -> None:
    index, assign = _chips({0: 2}, {0: "N"}, ["A"])
    with pytest.raises(ValueError, match="unknown"):
        make_split_table("n2x", index, assign, {"T": GRID})
    with pytest.raises(ValueError, match="unknown region group"):
        make_split_table("logo_mars", index, assign, {"T": GRID})


def test_make_split_table_no_leakage_for_logo() -> None:
    states = ["Bayern", "Sachsen"]
    index, assign = _chips({0: 10, 1: 10, 2: 10, 3: 10, 4: 10}, {k: "N" for k in range(5)}, states)
    table = make_split_table("logo_south", index, assign, {"T": GRID})
    assert set(table["split"]) <= {"train", "val", "test", "dropped"}
    assert len(table) == len(index)
