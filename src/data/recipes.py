"""Input recipes (runbook F6 and T2.5): which image set a YOLO run reads, and how many channels it has.

configs/recipe.yaml is written by scripts/decide_recipe.py. Jobs that use `recipe=auto` read it when they start
(scripts/run_experiment.py), so the queue never needs a manual edit after the decision.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
RECIPE_FILE = REPO_ROOT / "configs" / "recipe.yaml"
BASELINE = "RGB"

# images_dir is relative to the repo root. Each recipe has a builder script when its images can be made here.
RECIPES: dict[str, dict[str, Any]] = {
    "RGB": {"channels": 3, "images_dir": "data/yolo_p1", "builder": None},
    "NRG": {"channels": 3, "images_dir": "data/yolo_nrg", "builder": "scripts/build_nrg_images.py"},
    "RGBN": {"channels": 4, "images_dir": "data/yolo_rgbn", "builder": None},
}


def recipe_info(name: str) -> dict[str, Any]:
    if name not in RECIPES:
        raise ValueError(f"unknown recipe {name!r}; choose from {sorted(RECIPES)}")
    return {"recipe": name, **RECIPES[name]}


def read_recipe_file(path: Path = RECIPE_FILE) -> dict[str, Any]:
    """The decision written by scripts/decide_recipe.py. Raises when the decision has not been made yet."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run scripts/decide_recipe.py (queue hook) first.")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if "recipe" not in data:
        raise ValueError(f"{path} has no 'recipe' key")
    return data


def write_recipe_file(decision: dict[str, Any], path: Path = RECIPE_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(decision, sort_keys=False, allow_unicode=True), encoding="utf-8")
