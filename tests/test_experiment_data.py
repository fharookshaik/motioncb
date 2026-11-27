"""Split tables, validation subset, and per-experiment dataset folders (synthetic data only)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from src.data.chips import TileGrid
from src.data.experiment_data import (
    build_exp_dataset,
    label_path_for,
    leakage_free_table,
    make_split_table,
    read_split_list,
    stratified_subset,
)

GRID = TileGrid(x0=600_000.0, y0=5_700_000.0, rows=400, cols=400, crs="EPSG:32631")


def _rows(specs: list[tuple[str, int, int, str]]) -> pd.DataFrame:
    """specs: (chip_id, col_off, row_off, kind). All chips are 64 px in tile T."""
    return pd.DataFrame(
        {
            "chip_id": [s[0] for s in specs],
            "tile": "T",
            "col_off": [s[1] for s in specs],
            "row_off": [s[2] for s in specs],
            "size_px": 64,
            "kind": [s[3] for s in specs],
        }
    )


def test_leakage_rule_drops_train_over_val_and_val_over_test() -> None:
    rows = _rows([
        ("A_train", 0, 0, "positive"),     # overlaps B (val): dropped
        ("B_val", 32, 32, "positive"),     # overlaps no test chip: kept
        ("C_test", 100, 100, "positive"),  # kept
        ("D_train", 120, 120, "negative"),  # overlaps C (test): dropped
        ("E_val", 150, 0, "negative"),     # far from the test chip: kept
    ])
    roles = pd.Series(["train", "val", "test", "train", "val"])
    table = leakage_free_table(rows, roles, {"T": GRID}).set_index("chip_id")["split"].to_dict()
    assert table == {"A_train": "dropped", "B_val": "val", "C_test": "test",
                     "D_train": "dropped", "E_val": "val"}


def test_leakage_table_is_deterministic() -> None:
    rows = _rows([("a", 0, 0, "positive"), ("b", 40, 0, "positive"), ("c", 80, 0, "negative")])
    roles = pd.Series(["train", "test", "val"])
    first = leakage_free_table(rows, roles, {"T": GRID})
    second = leakage_free_table(rows, roles, {"T": GRID})
    pd.testing.assert_frame_equal(first, second)


def test_block_fold_roles_and_no_leakage() -> None:
    chips = _rows([(f"c{k}", 100 * k, 0, "positive") for k in range(5)])
    assignments = pd.DataFrame({"stem": [f"c{k}" for k in range(5)], "fold": [0, 1, 2, 3, 4]})
    table = make_split_table("block_f1", chips, assignments, {"T": GRID}).set_index("chip_id")["split"].to_dict()
    assert table == {"c0": "train", "c1": "test", "c2": "val", "c3": "train", "c4": "train"}


def test_stratified_subset_keeps_ratio_and_is_repeatable() -> None:
    ids = [(f"p{n}", "positive") for n in range(300)] + [(f"n{n}", "negative") for n in range(700)]
    chips = pd.DataFrame(ids, columns=["chip_id", "kind"])
    first = stratified_subset(chips, 100, seed=42)
    assert first == stratified_subset(chips, 100, seed=42)
    assert len(first) == 100
    positives = sum(1 for c in first if c.startswith("p"))
    assert positives == 30  # 300 / 1000 of 100
    assert stratified_subset(chips.head(5), 100, seed=42) == sorted(chips["chip_id"].head(5))


def test_label_path_maps_images_folder_to_labels() -> None:
    image = Path("data") / "exp_ds" / "e1" / "images" / "all" / "chip_1.png"
    assert label_path_for(image) == Path("data") / "exp_ds" / "e1" / "labels" / "all" / "chip_1.txt"


def _write_source(source: Path, split: str, stem: str) -> None:
    (source / "images" / split).mkdir(parents=True, exist_ok=True)
    (source / "labels" / split).mkdir(parents=True, exist_ok=True)
    (source / "images" / split / f"{stem}.png").write_bytes(b"png")
    (source / "labels" / split / f"{stem}.txt").write_text("0 0.1 0.1 0.2 0.1 0.2 0.2\n", encoding="utf-8")


def test_build_exp_dataset_lists_links_and_yaml(tmp_path: Path) -> None:
    source = tmp_path / "source"
    layout = {"train": ["t1", "t2", "t3"], "val": ["v1", "v2"], "test": ["s1"]}
    index_rows = []
    for split, stems in layout.items():
        for stem in stems:
            _write_source(source, split, stem)
            index_rows.append({"chip_id": stem, "kind": "positive", "split": split})
    index = pd.DataFrame(index_rows)
    table = pd.DataFrame({"chip_id": [r["chip_id"] for r in index_rows],
                          "split": [r["split"] for r in index_rows]})
    table.loc[table["chip_id"] == "t3", "split"] = "dropped"

    exp_root = tmp_path / "exp_ds" / "e1"
    counts = build_exp_dataset(exp_root, table, index, source, val_subset_size=1, seed=42,
                               subset_out=tmp_path / "subset.txt")

    assert counts == {"train": 2, "val": 1, "full_val": 2, "test": 1}
    assert not (exp_root / "images" / "all" / "t3.png").exists()
    assert (exp_root / "images" / "all" / "t1.png").exists()
    assert (exp_root / "labels" / "all" / "t1.txt").exists()
    train_list = read_split_list(exp_root, "train")
    assert [p.stem for p in train_list] == ["t1", "t2"]
    assert all(label_path_for(p).exists() for p in train_list)
    assert len(read_split_list(exp_root, "val")) == 1
    assert len(read_split_list(exp_root, "full_val")) == 2
    yaml_text = yaml.safe_load((exp_root / "dataset.yaml").read_text(encoding="utf-8"))
    assert yaml_text["train"] == "train.txt" and yaml_text["val"] == "val.txt"
    assert (tmp_path / "subset.txt").read_text(encoding="utf-8").split() == [read_split_list(exp_root, "val")[0].stem]

    # A second call adds nothing new and gives the same lists.
    before = (exp_root / "train.txt").read_text(encoding="utf-8")
    build_exp_dataset(exp_root, table, index, source, val_subset_size=1, seed=42)
    assert (exp_root / "train.txt").read_text(encoding="utf-8") == before


def test_read_split_list_falls_back_to_phase1_folders(tmp_path: Path) -> None:
    _write_source(tmp_path, "val", "v9")
    assert [p.stem for p in read_split_list(tmp_path, "val")] == ["v9"]
