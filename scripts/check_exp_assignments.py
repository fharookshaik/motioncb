"""Verify data/processed/exp_assignments.csv (fold and half per kept chip) and write the rule to the data checks report.

Checks (task T0.3):
    (a) 17,826 rows, one per kept RGB chip (same stems as chips_index.parquet with keep == True).
    (b) For positive chips, fold equals gmpv_splits.block_fold of the anchor polygon in at least 99 % of cases.
    (c) half is N where lat is above the median latitude of all chips, otherwise S.

Extra check, to document the rule for negative chips: fold equals the block_fold of the nearest positive
polygon anchor, for every chip.

Writes experiments/summary/data_checks.md (section "exp_assignments", replaced on each run).

    uv run python scripts/check_exp_assignments.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
PROCESSED = REPO / "data" / "processed"
SUMMARY = REPO / "experiments" / "summary"
SECTION_START = "<!-- exp_assignments start -->"
SECTION_END = "<!-- exp_assignments end -->"
MIN_POSITIVE_AGREEMENT = 0.99


def load_chips() -> pd.DataFrame:
    index = pd.read_parquet(REPO / "data" / "chips" / "chips_index.parquet")
    return index[index["keep"]][["chip_id", "kind", "anchor_area_id"]]


def run_checks() -> dict[str, object]:
    assignments = pd.read_csv(PROCESSED / "exp_assignments.csv")
    chips = load_chips()
    splits = pd.read_parquet(PROCESSED / "gmpv_splits.parquet")
    merged = assignments.merge(chips, left_on="stem", right_on="chip_id", how="left", validate="one_to_one")

    stems_equal = set(assignments["stem"]) == set(chips["chip_id"])

    positives = merged[merged["kind"] == "positive"].copy()
    positives["anchor_area_id"] = positives["anchor_area_id"].astype("int64")
    positives = positives.merge(
        splits[["area_id", "block_fold"]].rename(columns={"area_id": "anchor_area_id"}),
        on="anchor_area_id",
        how="left",
    )
    positive_agreement = float((positives["fold"] == positives["block_fold"]).mean())

    median_lat = float(assignments["lat"].median())
    half_expected = np.where(assignments["lat"] > median_lat, "N", "S")
    half_agreement = float(np.mean(half_expected == assignments["half"].to_numpy()))

    polygons = gpd.read_file(PROCESSED / "gmpv_positives.gpkg", layer="polygons")
    anchors = polygons.geometry.representative_point()
    anchor_table = pd.DataFrame(
        {"area_id": polygons["area_id"].to_numpy(), "x": anchors.x.to_numpy(), "y": anchors.y.to_numpy()}
    ).merge(splits[["area_id", "block_fold"]], on="area_id", how="inner")
    _, nearest = cKDTree(anchor_table[["x", "y"]].to_numpy()).query(assignments[["x3035", "y3035"]].to_numpy())
    nearest_fold = anchor_table["block_fold"].to_numpy()[nearest]
    nearest_agreement = float((assignments["fold"].to_numpy() == nearest_fold).mean())

    return {
        "rows": len(assignments),
        "kept_chips": len(chips),
        "stems_equal": bool(stems_equal),
        "positive_chips": len(positives),
        "positive_fold_agreement": positive_agreement,
        "median_lat_all_chips": median_lat,
        "half_agreement": half_agreement,
        "half_counts": assignments["half"].value_counts().to_dict(),
        "fold_equals_nearest_positive_anchor_fold": nearest_agreement,
        "fold_counts": {int(k): int(v) for k, v in assignments["fold"].value_counts().sort_index().items()},
        "pass": bool(stems_equal and positive_agreement >= MIN_POSITIVE_AGREEMENT and half_agreement >= 0.99),
    }


def write_section(results: dict[str, object]) -> None:
    lines = [
        SECTION_START,
        "## exp_assignments.csv (T0.3)",
        "",
        f"- (a) Rows: {results['rows']}, kept RGB chips: {results['kept_chips']}, same stems: {results['stems_equal']}.",
        (f"- (b) Positive chips: {results['positive_chips']}. fold equals block_fold of the anchor polygon in "
        f"{results['positive_fold_agreement'] * 100:.2f} % (threshold 99 %)."),
        (f"- (c) half = N where lat > median chip latitude ({results['median_lat_all_chips']:.4f}). Agreement "
        f"{results['half_agreement'] * 100:.3f} %. Counts: {results['half_counts']}."),
        (f"- Rule for every chip (positive and negative): fold = block_fold of the nearest positive polygon anchor. "
        f"Agreement {results['fold_equals_nearest_positive_anchor_fold'] * 100:.2f} %."),
        f"- Result: {'PASS, file kept' if results['pass'] else 'FAIL, regenerate with src/data/assignments.py'}.",
        SECTION_END,
    ]
    block = "\n".join(lines) + "\n"
    SUMMARY.mkdir(parents=True, exist_ok=True)
    path = SUMMARY / "data_checks.md"
    if path.exists():
        text = path.read_text(encoding="utf-8")
        if SECTION_START in text and SECTION_END in text:
            head = text.split(SECTION_START)[0]
            tail = text.split(SECTION_END, 1)[1]
            text = head + block + tail.lstrip("\n")
        else:
            text = text.rstrip() + "\n\n" + block
    else:
        text = "# Data checks (T0.3)\n\n" + block
    path.write_text(text, encoding="utf-8")


def main() -> int:
    results = run_checks()
    SUMMARY.mkdir(parents=True, exist_ok=True)
    (SUMMARY / "exp_assignments_check.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_section(results)
    print(json.dumps(results, indent=2))
    return 0 if results["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
