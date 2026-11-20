"""Config loading and run-folder provenance tests."""

import json
from pathlib import Path

from hydra import compose, initialize
from omegaconf import OmegaConf

from src.utils.run import prepare_run


def _compose(overrides: list[str] | None = None):  # type: ignore[no-untyped-def]
    with initialize(version_base="1.3", config_path="../configs"):
        return compose(config_name="phase0_baseline", overrides=overrides or [])


def test_default_config_values() -> None:
    cfg = _compose()
    assert cfg.composite.year == 2024
    assert cfg.composite.start == "06-01"
    assert cfg.composite.end == "08-31"
    assert list(cfg.split.val_bundeslaender) == ["Niedersachsen", "Bayern"]
    assert cfg.gt.min_area_ha == 0.25
    assert cfg.train.nbs / cfg.train.batch == 4


def test_command_line_override_changes_value() -> None:
    cfg = _compose(["gt.min_area_ha=0.5", "composite.year=2023"])
    assert cfg.gt.min_area_ha == 0.5
    assert cfg.composite.year == 2023


def test_prepare_run_writes_config_and_metadata(tmp_path: Path) -> None:
    cfg = _compose(["exp_id=test_run"])
    run_dir = prepare_run(tmp_path / "test_run", cfg)

    assert (run_dir / "checkpoints").is_dir()
    assert (run_dir / "visualizations").is_dir()

    resolved = OmegaConf.load(run_dir / "config.yaml")
    assert resolved.exp_id == "test_run"
    assert resolved.composite.year == 2024

    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["exp_id"] == "test_run"
    assert metadata["seed"] == 42
    assert len(metadata["uv_lock_sha256"]) == 64
    assert "torch" in metadata["hardware"]
