"""Run one experiment end to end: dataset, training, scoring, and result.json.

Usage:
    uv run python scripts/run_experiment.py <exp_id> [key=value ...]
    uv run python scripts/run_experiment.py p2_rgb_s43 seed=43
    uv run python scripts/run_experiment.py p2_smoke train.epochs=2

Steps:
    1. Build the split table (data/splits/<split_name>.parquet) and the dataset folder
       (data/exp_ds/<exp_id>/) when they are missing. Master files are never written.
    2. Train the model (resumes from the last checkpoint). Writes TRAINED when training returns.
    3. Score the best checkpoint on the full validation split and on the test split.
    4. Write experiments/<exp_id>/result.json and DONE.

A run with DONE present does nothing. Settings come from configs/protocol_p2.yaml.
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from src.data.experiment_data import (
    build_exp_dataset,
    load_or_make_split_table,
    master_index,
    read_grids,
)
from src.data.label_variants import (
    VARIANT_FILE,
    apply_variant,
    load_label_source,
    variant_from_cfg,
)
from src.data.recipes import read_recipe_file, recipe_info
from src.models.experiment import model_spec, score_split, summarise
from src.utils.run import git_commit, prepare_run, set_seed

PROTOCOL = "P2"
ASSIGNMENTS = REPO_ROOT / "data" / "processed" / "exp_assignments.csv"


def group_name(exp_id: str) -> str:
    """The experiment name without the seed suffix. Runs that differ only by seed share a group."""
    return re.sub(r"_s\d+$", "", exp_id)


def compose_config(exp_id: str, overrides: list[str]) -> DictConfig:
    with initialize_config_dir(version_base="1.3", config_dir=str((REPO_ROOT / "configs").resolve())):
        return compose(config_name="protocol_p2", overrides=[f"exp_id={exp_id}", *overrides])


def resolve_recipe(cfg: DictConfig) -> DictConfig:
    """recipe=auto: take the recipe from configs/recipe.yaml and point paths.source at its images.

    The recipe's images are built first when they are missing (NRG has a builder; RGB images are the Phase 1 PNGs).
    """
    if str(cfg.recipe) != "auto":
        return cfg
    decision = read_recipe_file()
    info = recipe_info(str(decision["recipe"]))
    images_root = REPO_ROOT / info["images_dir"]
    if not (images_root / "images" / "test").exists():
        builder = info["builder"]
        if builder is None:
            raise FileNotFoundError(f"images for recipe {info['recipe']} are missing at {images_root} and have no builder")
        print(f"building {info['recipe']} images with {builder}", flush=True)
        subprocess.run([sys.executable, str(REPO_ROOT / builder)], cwd=REPO_ROOT, check=True)
    cfg.recipe = info["recipe"]
    cfg.paths.source = info["images_dir"]
    print(f"recipe auto -> {info['recipe']} ({info['channels']} channels, {info['images_dir']})", flush=True)
    return cfg


def ensure_dataset(cfg: DictConfig, yolo_root: Path) -> None:
    """Build the dataset folder for cfg.split_name, then apply the label variant (cfg.variant) when there is one.

    The variant is applied after the standard lists exist. variant.json is written last, so a dataset that
    stopped part way is finished on the next start.
    """
    variant = variant_from_cfg(cfg.variant)
    dataset_ready = (yolo_root / "dataset.yaml").exists()
    if dataset_ready and (variant.is_standard or (yolo_root / VARIANT_FILE).exists()):
        return
    index = master_index(REPO_ROOT / str(cfg.paths.chips))
    if not dataset_ready:
        assignments = pd.read_csv(ASSIGNMENTS)
        grids = read_grids(index, REPO_ROOT / str(cfg.paths.composites))
        table = load_or_make_split_table(
            str(cfg.split_name), REPO_ROOT / str(cfg.paths.splits), index, assignments, grids
        )
        subset_out = REPO_ROOT / "data" / "splits" / "val_subset_2500.txt" if cfg.split_name == "phase2" else None
        counts = build_exp_dataset(
            yolo_root,
            table,
            index,
            REPO_ROOT / str(cfg.paths.source),
            int(cfg.eval.val_subset_size),
            int(cfg.eval.val_subset_seed),
            subset_out=subset_out,
            limit=cfg.smoke.chips,
        )
        print(f"dataset {yolo_root}: {counts}", flush=True)
    if not variant.is_standard:
        source = load_label_source(REPO_ROOT / str(cfg.paths.chips), REPO_ROOT / "data" / "processed", int(cfg.chips.size_px))
        report = apply_variant(yolo_root, variant, index, source)
        print(f"variant {variant.describe()}: train {report['train_chips']} chips, "
              f"{report['train_polygons']} label lines, val {report['val_chips']} chips", flush=True)


def train_model(cfg: DictConfig, spec: dict[str, str], run_dir: Path, yolo_root: Path) -> None:
    if spec["kind"] == "yolo":
        from src.models.yolo_train import train as train_yolo

        cfg.train.model = spec["weights"]
        resume = (run_dir / "train" / "weights" / "last.pt").exists()
        train_yolo(cfg, run_dir, yolo_root / "dataset.yaml", resume=resume)
    else:
        from src.models.semantic_train import train_semantic

        train_semantic(cfg, spec["arch"], run_dir)


def resource_totals(run_dir: Path) -> dict[str, float]:
    """Sums over resources.csv: training minutes, validation minutes (Ultralytics and callback), peak VRAM."""
    totals = {"train_minutes": 0.0, "ultra_val_minutes": 0.0, "score_minutes": 0.0, "peak_vram_gb": 0.0}
    path = run_dir / "resources.csv"
    if not path.exists():
        return totals
    with path.open(encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            totals["train_minutes"] += float(row.get("train_seconds") or 0.0) / 60
            totals["ultra_val_minutes"] += float(row.get("ultra_val_seconds") or 0.0) / 60
            totals["score_minutes"] += float(row.get("score_seconds") or 0.0) / 60
            totals["peak_vram_gb"] = max(totals["peak_vram_gb"], float(row.get("peak_vram_gb") or 0.0))
    return {k: round(v, 3) for k, v in totals.items()}


def checkpoint_row(run_dir: Path) -> tuple[int, int, float]:
    """(best epoch, epochs run, best validation-subset F1) from metrics.csv."""
    from src.models.yolo_train import best_epoch_from_csv

    path = run_dir / "metrics.csv"
    if not path.exists():
        return 0, 0, 0.0
    with path.open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    best_f1 = max((float(r["f1"]) for r in rows), default=0.0)
    return best_epoch_from_csv(run_dir), len(rows), best_f1


def split_counts(yolo_root: Path) -> dict[str, Any]:
    path = yolo_root / "split_counts.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def finish(cfg: DictConfig, spec: dict[str, str], run_dir: Path, yolo_root: Path, exp_id: str) -> dict[str, Any]:
    """Score the best checkpoint on full validation and test, and write result.json."""
    primary = float(cfg.eval.primary_iou)
    checkpoint = run_dir / "checkpoints" / "best_object_f1.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"no best checkpoint in {run_dir}; training did not record any epoch")

    val_scores = score_split(spec, checkpoint, yolo_root, "full_val", cfg)
    test_scores = score_split(spec, checkpoint, yolo_root, "test", cfg)
    (run_dir / "val_full_scores.json").write_text(json.dumps(val_scores, indent=2), encoding="utf-8")
    (run_dir / "test_scores.json").write_text(json.dumps(test_scores, indent=2), encoding="utf-8")

    best_epoch, epochs_run, subset_f1 = checkpoint_row(run_dir)
    result = {
        "exp_id": exp_id,
        "group": group_name(exp_id),
        "phase": exp_id.split("_")[0],
        "seed": int(cfg.seed),
        "protocol": PROTOCOL,
        "model": str(cfg.model),
        "recipe": str(cfg.recipe),
        "split": str(cfg.split_name),
        "variant": variant_from_cfg(cfg.variant).describe(),
        "variant_report": json.loads((yolo_root / VARIANT_FILE).read_text(encoding="utf-8"))
        if (yolo_root / VARIANT_FILE).exists() else None,
        "epochs_configured": int(cfg.train.epochs),
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "checkpoint_selection": {"split": "validation subset", "f1_iou05": round(subset_f1, 6),
                                 "n_chips": split_counts(yolo_root).get("val")},
        "val_full": summarise(val_scores, primary),
        "test": summarise(test_scores, primary),
        "counts": split_counts(yolo_root),
        "resources": resource_totals(run_dir),
        "git_commit": git_commit(),
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    exp_id, overrides = args[0], args[1:]
    os.chdir(REPO_ROOT)
    cfg = resolve_recipe(compose_config(exp_id, overrides))

    run_dir = REPO_ROOT / "experiments" / exp_id
    if (run_dir / "DONE").exists():
        print(f"[{exp_id}] already done: {run_dir / 'result.json'}", flush=True)
        return 0

    prepare_run(run_dir, cfg)
    set_seed(int(cfg.seed))
    spec = model_spec(str(cfg.model))
    yolo_root = REPO_ROOT / str(cfg.paths.yolo)
    ensure_dataset(cfg, yolo_root)

    if not (run_dir / "TRAINED").exists():
        print(f"[{exp_id}] training {cfg.model} on {cfg.split_name} (epochs={cfg.train.epochs})", flush=True)
        train_model(cfg, spec, run_dir, yolo_root)
        (run_dir / "TRAINED").write_text(f"training returned {datetime.now(UTC).isoformat(timespec='seconds')}\n",
                                         encoding="utf-8")

    result = finish(cfg, spec, run_dir, yolo_root, exp_id)
    (run_dir / "DONE").write_text("result.json written\n", encoding="utf-8")
    print(f"[{exp_id}] test F1@0.5 = {result['test']['f1_iou05']:.4f}, "
          f"val (full) F1@0.5 = {result['val_full']['f1_iou05']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
