"""Phase 0 end-to-end entry point.

Runs the stages in order. A stage is skipped when its output already exists, so the command can be
run again after an interruption.

Stages:
    gt          ground-truth cleaning (src.data.prepare_gt)
    splits      VG250 Bundesland split and block folds (src.data.splits)
    composites  summer composites per tile (src.data.composites); needs network if tiles are missing
    chips       512 px chips and the merged master index (src.data.chips)
    export      YOLO-seg dataset with PNG images (src.data.yolo_export)
    train       YOLO11s-seg training with the object-F1 callback (src.models.yolo_train)
    report      evaluation, overlays, and report.md (src.models.report)

Options:
    --dry-run   print the stage plan and exit. Nothing is written.
    --help      show this message.
    key=value   Hydra overrides, for example: uv run python scripts/phase0_baseline.py exp_id=run_02

Examples:
    uv run python scripts/phase0_baseline.py --dry-run
    uv run python scripts/phase0_baseline.py exp_id=phase0_yolov11s
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# Make the repository root importable so `src.*` resolves when running this script.
sys.path.insert(0, str(REPO_ROOT))

from hydra import compose, initialize
from omegaconf import DictConfig

STAGES = ["gt", "splits", "composites", "chips", "export", "train", "report"]


def run_dir_for(cfg: DictConfig) -> Path:
    return REPO_ROOT / "experiments" / str(cfg.exp_id)


def stage_done(stage: str, cfg: DictConfig, run_dir: Path) -> bool:
    """True when the stage output already exists."""
    processed = Path(cfg.paths.processed)
    if stage == "gt":
        return (processed / "gmpv_positives.parquet").exists() and (processed / "negative_zone.gpkg").exists()
    if stage == "splits":
        return (processed / "gmpv_splits.parquet").exists()
    if stage == "composites":
        return any(Path(cfg.paths.composites).glob("*_summer.tif"))
    if stage == "chips":
        return (Path(cfg.paths.chips) / "chips_index.parquet").exists()
    if stage == "export":
        return (Path(cfg.paths.yolo) / "dataset.yaml").exists()
    if stage == "train":
        return (run_dir / "checkpoints" / "best_object_f1.pt").exists()
    if stage == "report":
        return (run_dir / "report.md").exists()
    raise ValueError(f"Unknown stage: {stage}")


def run_stage(stage: str, cfg: DictConfig, run_dir: Path) -> None:
    """Run one stage. Imports happen here so a dry run does not load heavy libraries."""
    if stage == "gt":
        from src.data import prepare_gt

        prepare_gt.run(cfg)
    elif stage == "splits":
        from src.data import splits

        splits.run(cfg)
    elif stage == "composites":
        from src.data import composites

        composites.build_all(cfg)
    elif stage == "chips":
        from src.data import chips

        chips.run(cfg)
        chips.merge_indexes(cfg)
    elif stage == "export":
        from src.data.yolo_export import export_from_config

        export_from_config(cfg)
    elif stage == "train":
        from src.models.yolo_train import train

        last = run_dir / "train" / "weights" / "last.pt"
        resume = last.exists()  # an unfinished run continues from its last epoch
        train(cfg, run_dir, (Path(cfg.paths.yolo) / "dataset.yaml").resolve(), resume=resume)
    elif stage == "report":
        from src.models.report import run_report

        run_report(cfg, run_dir)
    else:
        raise ValueError(f"Unknown stage: {stage}")


def gate_line(run_dir: Path, cfg: DictConfig) -> str:
    scores_path = run_dir / "scores.json"
    if not scores_path.exists():
        return "Gate: no scores.json yet."
    scores = json.loads(scores_path.read_text(encoding="utf-8"))
    f1 = scores[f"hungarian@{cfg.eval.primary_iou}"]["f1"]
    verdict = "PASS" if f1 >= 0.65 else "FAIL"
    return f"Gate: object F1 at IoU {cfg.eval.primary_iou} = {f1:.3f} (needs 0.65). {verdict}."


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--help" in args or "-h" in args:
        print(__doc__)
        return 0
    dry_run = "--dry-run" in args
    overrides = [a for a in args if a != "--dry-run"]

    os.chdir(REPO_ROOT)  # config paths are relative to the repository root
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="phase0_baseline", overrides=overrides)
    run_dir = run_dir_for(cfg)

    print(f"Experiment {cfg.exp_id}. Run folder: {run_dir}")
    plan = [(stage, stage_done(stage, cfg, run_dir)) for stage in STAGES]
    for stage, done in plan:
        print(f"  {stage:<11} {'skip (output exists)' if done else 'run'}")
    if dry_run:
        return 0

    from src.utils.run import prepare_run, set_seed

    set_seed(int(cfg.seed))
    prepare_run(run_dir, cfg)
    for stage, done in plan:
        if done:
            print(f"[{stage}] skipped, output exists", flush=True)
            continue
        print(f"[{stage}] running", flush=True)
        run_stage(stage, cfg, run_dir)
        print(f"[{stage}] done", flush=True)
    print(gate_line(run_dir, cfg), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
