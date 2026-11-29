"""Per-experiment split tables and YOLO-style dataset folders.

No master file is changed here. Each experiment gets:
    data/splits/<split_name>.parquet       chip_id, split (train, val, test, dropped)
    data/exp_ds/<exp_id>/                  images/all and labels/all (hard links to the Phase 1 PNGs and labels),
                                           train.txt, val.txt (validation subset), full_val.txt, test.txt,
                                           dataset.yaml, split_counts.json

Split names:
    phase2       the Phase 1 split (feature F2): the split column of chips_index.parquet
    block_f<k>   five-fold block cross-validation (task E5): test = fold k, validation = fold (k + 1) mod 5,
                 train = the rest. Folds come from exp_assignments.csv.
    n2s, s2n     north to south and south to north (E6). Train on one half (exp_assignments `half`), validation is the
                 block fold inside that half closest to 15 % of its chips, test is every chip of the other half.
    logo_<group> leave one region group out (E7). Test is every chip of the group (north, east, west, south). Validation
                 is the largest block fold outside the group. Train is the rest.

Leakage rule: a chip is dropped when its window overlaps a window of a higher-priority split (test over val
over train). This is chips.finalize_index, applied to the experiment's own roles.

Lists hold absolute paths, so Ultralytics maps images/ to labels/ in each path as usual.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.chips import TileGrid, finalize_index, read_grid

N_BLOCK_FOLDS = 5
DROPPED = "dropped"
PHASE2 = "phase2"
DATASET_NAME = "gmpv"

# E7 region groups (runbook). Names are the bundesland strings in gmpv_splits.parquet and chips_index.parquet.
REGION_GROUPS: dict[str, tuple[str, ...]] = {
    "north": ("Schleswig-Holstein", "Hamburg", "Bremen", "Niedersachsen"),
    "east": ("Berlin", "Brandenburg", "Mecklenburg-Vorpommern", "Sachsen", "Sachsen-Anhalt", "Thüringen"),
    "west": ("Nordrhein-Westfalen", "Hessen", "Rheinland-Pfalz", "Saarland"),
    "south": ("Bayern", "Baden-Württemberg"),
}


def master_index(chips_root: Path) -> pd.DataFrame:
    """All chips of the Phase 1 index (kept and dropped), one row per chip.

    Adds `state` for every chip. Negative chips keep their own bundesland. Positive chips take the state of their
    polygon (anchor_area_id) from data/processed/gmpv_splits.parquet, because the index leaves their bundesland empty.
    """
    index = pd.read_parquet(chips_root / "chips_index.parquet")
    polygons = pd.read_parquet(chips_root.parent / "processed" / "gmpv_splits.parquet")
    state_of_polygon = dict(zip(polygons["area_id"].astype(int), polygons["bundesland"].astype(str)))
    from_polygon = index["anchor_area_id"].map(lambda v: state_of_polygon.get(int(v)) if pd.notna(v) else None)
    index["state"] = index["bundesland"].astype("object").where(index["bundesland"].notna(), from_polygon)
    return index


def read_grids(index: pd.DataFrame, composites_dir: Path) -> dict[str, TileGrid]:
    """Pixel grid of each tile in the index, read from the RGB composites."""
    return {
        str(tile): read_grid(composites_dir / f"{tile}_2024_summer.tif")
        for tile in sorted(index["tile"].astype(str).unique())
    }


def leakage_free_table(rows: pd.DataFrame, roles: pd.Series, grids: dict[str, TileGrid]) -> pd.DataFrame:
    """Apply the leakage rule to chips with roles (train, val, or test). Returns chip_id and split.

    Chips that overlap a higher-priority window get split 'dropped'.
    """
    frame = rows[["chip_id", "tile", "col_off", "row_off", "size_px"]].reset_index(drop=True).copy()
    frame["split"] = roles.to_numpy()
    frame["keep"] = True
    finalized = finalize_index(frame, grids)
    split = np.where(finalized["keep"].to_numpy(dtype=bool), finalized["split"].to_numpy(), DROPPED)
    return pd.DataFrame({"chip_id": finalized["chip_id"].astype(str).to_numpy(), "split": split})


def make_split_table(
    name: str,
    index: pd.DataFrame,
    assignments: pd.DataFrame,
    grids: dict[str, TileGrid],
) -> pd.DataFrame:
    """Build the chip_id and split table for a named split."""
    if name == PHASE2:
        rows = index
        roles = index["split"].astype(str)
    elif name.startswith("block_f"):
        fold_k = int(name.removeprefix("block_f"))
        if not 0 <= fold_k < N_BLOCK_FOLDS:
            raise ValueError(f"block fold must be 0..{N_BLOCK_FOLDS - 1}, got {fold_k}")
        fold_of = dict(zip(assignments["stem"].astype(str), assignments["fold"].astype(int)))
        rows = index[index["chip_id"].astype(str).isin(fold_of)]
        folds = rows["chip_id"].astype(str).map(fold_of).to_numpy()
        roles = pd.Series(
            np.where(folds == fold_k, "test", np.where(folds == (fold_k + 1) % N_BLOCK_FOLDS, "val", "train")),
            index=rows.index,
        )
    elif name in ("n2s", "s2n"):
        rows, roles = _half_roles(index, assignments, train_half="N" if name == "n2s" else "S")
    elif name.startswith("logo_"):
        group = name.removeprefix("logo_")
        if group not in REGION_GROUPS:
            raise ValueError(f"unknown region group {group!r}; choose from {sorted(REGION_GROUPS)}")
        rows, roles = _logo_roles(index, assignments, REGION_GROUPS[group])
    else:
        raise ValueError(f"unknown split name: {name}")
    return leakage_free_table(rows, roles, grids)


def _block_info(index: pd.DataFrame, assignments: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Chips that have a block fold and a half, with the fold and half as Series aligned to the rows."""
    fold_of = dict(zip(assignments["stem"].astype(str), assignments["fold"].astype(int)))
    half_of = dict(zip(assignments["stem"].astype(str), assignments["half"].astype(str)))
    rows = index[index["chip_id"].astype(str).isin(fold_of)]
    ids = rows["chip_id"].astype(str)
    return rows, ids.map(fold_of), ids.map(half_of)


def _half_roles(index: pd.DataFrame, assignments: pd.DataFrame, train_half: str) -> tuple[pd.DataFrame, pd.Series]:
    """E6: train on the chips of one half. Validation is the block fold inside that half whose chip count is closest
    to 15 % of the half. Test is every chip of the other half."""
    rows, folds, halves = _block_info(index, assignments)
    folds_np = folds.to_numpy()
    in_train_half = halves.to_numpy() == train_half
    n_half = int(in_train_half.sum())
    if n_half == 0:
        raise ValueError(f"no chips in half {train_half}")
    counts = {k: int((in_train_half & (folds_np == k)).sum()) for k in range(N_BLOCK_FOLDS)}
    target = 0.15 * n_half
    val_fold = min(counts, key=lambda k: (abs(counts[k] - target), k))
    roles = np.where(
        in_train_half,
        np.where(folds_np == val_fold, "val", "train"),
        "test",
    )
    return rows, pd.Series(roles, index=rows.index)


def _logo_roles(index: pd.DataFrame, assignments: pd.DataFrame, states: tuple[str, ...]) -> tuple[pd.DataFrame, pd.Series]:
    """E7: test is every chip in the region group. Validation is the largest block fold outside the group (ties go to
    the lower fold number). Train is everything else. Needs the `state` column from master_index."""
    rows, folds, _ = _block_info(index, assignments)
    states_np = rows["state"].astype(str).to_numpy()
    in_group = np.isin(states_np, list(states))
    folds_np = folds.to_numpy()
    outside_counts = {k: int(((~in_group) & (folds_np == k)).sum()) for k in range(N_BLOCK_FOLDS)}
    val_fold = max(outside_counts, key=lambda k: (outside_counts[k], -k))
    roles = np.where(in_group, "test", np.where(folds_np == val_fold, "val", "train"))
    return rows, pd.Series(roles, index=rows.index)



def load_or_make_split_table(
    name: str,
    splits_dir: Path,
    index: pd.DataFrame,
    assignments: pd.DataFrame,
    grids: dict[str, TileGrid],
) -> pd.DataFrame:
    """Read data/splits/<name>.parquet, or build and save it if it is missing."""
    path = splits_dir / f"{name}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    table = make_split_table(name, index, assignments, grids)
    splits_dir.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    return table


def stratified_subset(chips: pd.DataFrame, n: int, seed: int) -> list[str]:
    """A fixed random subset of n chip IDs that keeps the positive and negative ratio.

    chips needs columns chip_id and kind. Returns all chips, sorted, if there are at most n of them.
    The draw depends only on the sorted chip IDs and the seed, so it is repeatable.
    """
    ids = chips[["chip_id", "kind"]].copy()
    ids["chip_id"] = ids["chip_id"].astype(str)
    if len(ids) <= n:
        return sorted(ids["chip_id"])
    rng = np.random.default_rng(seed)
    positives = sorted(ids.loc[ids["kind"] == "positive", "chip_id"])
    negatives = sorted(ids.loc[ids["kind"] != "positive", "chip_id"])
    n_pos = round(n * len(positives) / len(ids))
    n_neg = n - n_pos
    chosen_pos = rng.choice(np.array(positives, dtype=object), size=n_pos, replace=False)
    chosen_neg = rng.choice(np.array(negatives, dtype=object), size=n_neg, replace=False)
    return sorted(str(c) for c in list(chosen_pos) + list(chosen_neg))


def read_split_list(root: Path, name: str) -> list[Path]:
    """Image paths for a split. Reads <root>/<name>.txt if present, else the PNGs in images/<name>."""
    listing = root / f"{name}.txt"
    if listing.exists():
        lines = listing.read_text(encoding="utf-8").splitlines()
        return [Path(line.strip()) for line in lines if line.strip()]
    return sorted((root / "images" / name).glob("*.png"))


def label_path_for(image: Path) -> Path:
    """Label file for an image: the last 'images' folder in the path becomes 'labels', and the suffix becomes .txt."""
    parts = list(image.parts)
    position = len(parts) - 1 - parts[::-1].index("images")
    parts[position] = "labels"
    return Path(*parts).with_suffix(".txt")


def link_or_copy(source: Path, target: Path) -> None:
    """Hard link source to target. Copy when linking is not possible. Skip when target exists."""
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _write_list(path: Path, images: list[Path]) -> None:
    path.write_text("\n".join(str(p) for p in images) + "\n", encoding="utf-8")


def build_exp_dataset(
    exp_root: Path,
    table: pd.DataFrame,
    index: pd.DataFrame,
    source_root: Path,
    val_subset_size: int,
    seed: int,
    subset_out: Path | None = None,
    limit: int | None = None,
) -> dict[str, int]:
    """Create or complete the dataset folder of one experiment. Returns the chip counts per list.

    Args:
        exp_root: data/exp_ds/<exp_id>.
        table: split table from load_or_make_split_table.
        index: master index (for each chip's kind and its folder in the Phase 1 dataset).
        source_root: Phase 1 YOLO dataset (data/yolo_p1), with images/<split> and labels/<split>.
        val_subset_size: number of validation chips used for checkpoint choice (F3).
        seed: seed of the validation subset (F3 uses 42).
        subset_out: optional file where the validation subset IDs are also written.
        limit: smoke tests only. Keep at most this many chips in each list (stratified, seed 42). None for real runs.
    """
    kept = table[table["split"] != DROPPED].merge(
        index[["chip_id", "kind", "split"]].rename(columns={"split": "source_split"}),
        on="chip_id",
        how="left",
        validate="one_to_one",
    )
    if kept["source_split"].isna().any():
        raise ValueError("some kept chips have no entry in the master index")

    images_all = exp_root / "images" / "all"
    labels_all = exp_root / "labels" / "all"
    images_all.mkdir(parents=True, exist_ok=True)
    labels_all.mkdir(parents=True, exist_ok=True)
    for chip_id, source_split in zip(kept["chip_id"].astype(str), kept["source_split"].astype(str)):
        link_or_copy(source_root / "images" / source_split / f"{chip_id}.png", images_all / f"{chip_id}.png")
        link_or_copy(source_root / "labels" / source_split / f"{chip_id}.txt", labels_all / f"{chip_id}.txt")

    def images_for(split: str) -> list[str]:
        return sorted(str(c) for c in kept.loc[kept["split"] == split, "chip_id"].astype(str))

    def limited(split: str) -> list[str]:
        """All chips of a split, or a stratified random subset of `limit` chips for smoke tests."""
        if limit is None:
            return images_for(split)
        part = kept.loc[kept["split"] == split, ["chip_id", "kind"]]
        return stratified_subset(part, limit, seed)

    val_kept = kept[kept["split"] == "val"]
    val_size = val_subset_size if limit is None else min(val_subset_size, limit)
    val_subset_ids = stratified_subset(val_kept, val_size, seed)
    if subset_out is not None:
        subset_out.parent.mkdir(parents=True, exist_ok=True)
        subset_out.write_text("\n".join(val_subset_ids) + "\n", encoding="utf-8")

    lists = {
        "train": limited("train"),
        "val": val_subset_ids,
        "full_val": limited("val"),
        "test": limited("test"),
    }
    for name, stems in lists.items():
        _write_list(exp_root / f"{name}.txt", [images_all / f"{s}.png" for s in stems])

    dataset = {
        "path": str(exp_root.resolve()),
        "train": "train.txt",
        "val": "val.txt",
        "test": "test.txt",
        "names": {0: DATASET_NAME},
    }
    (exp_root / "dataset.yaml").write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")
    counts = {name: len(stems) for name, stems in lists.items()}
    (exp_root / "split_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    return counts
