"""Check that the per-experiment split code reproduces the master leakage flags for the Phase 1 split (F2).

The table built for split 'phase2' (src/data/experiment_data.py) must mark the same chips as dropped as
chips_index.parquet does (keep == False). Read only: nothing is written.

    uv run python scripts/check_phase2_split.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import pandas as pd

from src.data.experiment_data import make_split_table, master_index, read_grids


def main() -> int:
    index = master_index(REPO / "data" / "chips")
    grids = read_grids(index, REPO / "data" / "composites")
    assignments = pd.read_csv(REPO / "data" / "processed" / "exp_assignments.csv")
    table = make_split_table("phase2", index, assignments, grids)

    merged = index[["chip_id", "keep"]].merge(table, on="chip_id", how="left", validate="one_to_one")
    master_keep = merged["keep"].astype(bool).to_numpy()
    table_keep = (merged["split"] != "dropped").to_numpy()
    mismatches = int((master_keep != table_keep).sum())
    counts = table["split"].value_counts().to_dict()
    print(f"master kept: {int(master_keep.sum())}  table kept: {int(table_keep.sum())}  mismatches: {mismatches}")
    print(f"split counts: {counts}")
    return 0 if mismatches == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
