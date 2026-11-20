"""Phase 0 entry point: dry-run plan and skip rules (no heavy stages are run)."""

import importlib.util
from pathlib import Path

from hydra import compose, initialize
from omegaconf import DictConfig

REPO = Path(__file__).resolve().parents[1]


def _entry():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("phase0_baseline", REPO / "scripts" / "phase0_baseline.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _cfg(overrides: list[str]) -> DictConfig:
    with initialize(version_base="1.3", config_path="../configs"):
        return compose(config_name="phase0_baseline", overrides=overrides)


def test_dry_run_prints_plan_and_writes_nothing(capsys) -> None:  # type: ignore[no-untyped-def]
    entry = _entry()
    code = entry.main(["--dry-run", "exp_id=test_dry_run_only"])
    out = capsys.readouterr().out
    assert code == 0
    for stage in ("gt", "splits", "composites", "chips", "export", "train", "report"):
        assert stage in out
    assert not (REPO / "experiments" / "test_dry_run_only").exists()


def test_stage_done_follows_output_files(tmp_path: Path) -> None:
    entry = _entry()
    processed = tmp_path / "processed"
    processed.mkdir()
    cfg = _cfg([
        f"paths.processed={processed}",
        f"paths.chips={tmp_path / 'chips'}",
        f"paths.yolo={tmp_path / 'yolo'}",
        f"paths.composites={tmp_path / 'composites'}",
    ])
    run_dir = tmp_path / "run"

    assert not entry.stage_done("gt", cfg, run_dir)
    (processed / "gmpv_positives.parquet").write_bytes(b"x")
    (processed / "negative_zone.gpkg").write_bytes(b"x")
    assert entry.stage_done("gt", cfg, run_dir)
    assert not entry.stage_done("splits", cfg, run_dir)

    (run_dir / "checkpoints").mkdir(parents=True)
    assert not entry.stage_done("train", cfg, run_dir)
    (run_dir / "checkpoints" / "best_object_f1.pt").write_bytes(b"x")
    assert entry.stage_done("train", cfg, run_dir)
