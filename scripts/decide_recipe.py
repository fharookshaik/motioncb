"""Recipe decision (runbook F6, task T2.5). Runs as a queue hook after the Phase 2 input-modality runs.

Usage:
    uv run python scripts/decide_recipe.py            # decide and write configs/recipe.yaml
    uv run python scripts/decide_recipe.py --dry-run  # print the numbers only

Rule F6, applied to full-validation object F1 at IoU 0.5 (the test split is reported, never used to pick):
    - Candidates: every recipe with at least one DONE Phase 2 run (RGB seeds 42, 43, 44; NRG seed 42; RGBN if it exists).
    - Baseline: the RGB mean over its seeds. Noise band (F5): max(0.015, 2 x sample std of the RGB seeds).
    - A candidate is "better" only if its validation mean exceeds the RGB mean by more than the noise band.
    - Winner: the best "better" candidate by validation mean. If none is better, RGB.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.recipes import (
    BASELINE,
    RECIPE_FILE,
    RECIPES,
    recipe_info,
    write_recipe_file,
)

NOISE_FLOOR = 0.015  # F5


def load_done_p2_runs(experiments_dir: Path) -> list[dict[str, Any]]:
    """Phase 2 runs with a DONE file, read from their result.json."""
    runs: list[dict[str, Any]] = []
    for folder in sorted(experiments_dir.iterdir()):
        result_path = folder / "result.json"
        if not (folder / "DONE").exists() or not result_path.exists():
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("phase") != "p2":
            continue
        runs.append(
            {
                "exp_id": result["exp_id"],
                "recipe": result["recipe"],
                "seed": int(result["seed"]),
                "val_f1": float(result["val_full"]["f1_iou05"]),
                "test_f1": float(result["test"]["f1_iou05"]),
            }
        )
    return runs


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def decide(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply F6 to the Phase 2 runs. Returns the decision dict that goes into configs/recipe.yaml."""
    by_recipe: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        by_recipe.setdefault(run["recipe"], []).append(run)
    if BASELINE not in by_recipe:
        raise ValueError(f"no DONE {BASELINE} runs; the baseline is needed for the decision")

    base_runs = sorted(by_recipe[BASELINE], key=lambda r: r["seed"])
    base_vals = [r["val_f1"] for r in base_runs]
    base_mean = _mean(base_vals)
    base_std = statistics.stdev(base_vals) if len(base_vals) > 1 else 0.0
    noise = max(NOISE_FLOOR, 2 * base_std)

    candidates: list[dict[str, Any]] = []
    for name in sorted(by_recipe):
        if name == BASELINE:
            continue
        rs = sorted(by_recipe[name], key=lambda r: r["seed"])
        val_mean = _mean([r["val_f1"] for r in rs])
        candidates.append(
            {
                "recipe": name,
                "runs": [r["exp_id"] for r in rs],
                "val_f1_mean": round(val_mean, 6),
                "delta_vs_rgb_val": round(val_mean - base_mean, 6),
                "better_than_rgb": (val_mean - base_mean) > noise,
                "test_f1_mean_reported_only": round(_mean([r["test_f1"] for r in rs]), 6),
            }
        )

    winners = [c for c in candidates if c["better_than_rgb"]]
    if winners:
        winner = max(winners, key=lambda c: c["val_f1_mean"])["recipe"]
        reason = f"{winner} has the highest validation F1 among candidates above the RGB mean by more than the noise band."
    else:
        winner = BASELINE
        reason = "No candidate beats the RGB mean by more than the noise band on validation. RGB is the default."

    info = recipe_info(winner)
    return {
        "recipe": winner,
        "channels": info["channels"],
        "images_dir": info["images_dir"],
        "rule": "F6",
        "selection_split": "full validation (F1 at IoU 0.5)",
        "decided_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "reason": reason,
        "noise_band": round(noise, 6),
        "baseline": {
            "recipe": BASELINE,
            "runs": [r["exp_id"] for r in base_runs],
            "val_f1_mean": round(base_mean, 6),
            "val_f1_sample_std": round(base_std, 6),
            "test_f1_mean_reported_only": round(_mean([r["test_f1"] for r in base_runs]), 6),
        },
        "candidates": candidates,
    }


def print_table(decision: dict[str, Any]) -> None:
    base = decision["baseline"]
    print(f"Noise band (F5): {decision['noise_band']:.4f}")
    print(f"{'recipe':<8}{'runs':<28}{'val F1 mean':>12}{'delta vs RGB':>14}{'better':>8}{'test (reported)':>17}")
    print(f"{BASELINE:<8}{','.join(base['runs']):<28}{base['val_f1_mean']:>12.4f}{'-':>14}{'-':>8}"
          f"{base['test_f1_mean_reported_only']:>17.4f}")
    for c in decision["candidates"]:
        print(f"{c['recipe']:<8}{','.join(c['runs']):<28}{c['val_f1_mean']:>12.4f}{c['delta_vs_rgb_val']:>+14.4f}"
              f"{c['better_than_rgb']!s:>8}{c['test_f1_mean_reported_only']:>17.4f}")
    print(f"Decision: {decision['recipe']} ({decision['channels']} channels, {decision['images_dir']})")
    print(f"Reason: {decision['reason']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="print the decision without writing configs/recipe.yaml")
    args = parser.parse_args(argv)

    runs = load_done_p2_runs(REPO_ROOT / "experiments")
    if not runs:
        print("no DONE Phase 2 runs found", file=sys.stderr)
        return 1
    print("DONE Phase 2 runs: " + ", ".join(f"{r['exp_id']} (val {r['val_f1']:.4f})" for r in runs))
    print(f"Recipes known to the code: {sorted(RECIPES)}")
    decision = decide(runs)
    print_table(decision)
    if args.dry_run:
        print("dry run: configs/recipe.yaml not written")
        return 0
    write_recipe_file(decision, RECIPE_FILE)
    print(f"wrote {RECIPE_FILE.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
