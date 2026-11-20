"""Training config mapping, per-epoch metrics rows, checkpoint choice, and resume behaviour."""

from pathlib import Path

from hydra import compose, initialize
from omegaconf import DictConfig

from src.models.evaluate import score_dataset
from src.models.yolo_train import (
    METRIC_FIELDS,
    record_epoch,
    row_from_scores,
    train_kwargs,
)


def _cfg() -> DictConfig:
    with initialize(version_base="1.3", config_path="../configs"):
        return compose(config_name="phase0_baseline")


def _scores(f1: float) -> dict:
    """Synthetic score dict with the same keys score_dataset returns."""
    def block(value: float) -> dict:
        return {"precision": value, "recall": value, "f1": value, "tp": 1, "fp": 0, "fn": 0, "by_bin": {}}

    return {
        "hungarian@0.3": block(min(1.0, f1 + 0.05)),
        "hungarian@0.5": block(f1),
        "greedy@0.5": block(f1),
        "pixel": {"iou": f1, "dice": f1, "precision": f1, "recall": f1},
    }


def test_train_kwargs_map_phase0_settings(tmp_path: Path) -> None:
    kw = train_kwargs(_cfg(), tmp_path / "dataset.yaml", tmp_path / "run")
    assert kw["imgsz"] == 512
    assert kw["batch"] == 6
    assert kw["epochs"] == 80
    assert kw["patience"] == 12
    assert kw["optimizer"] == "AdamW"
    assert kw["lr0"] == 1e-4
    assert kw["weight_decay"] == 0.01
    assert kw["cos_lr"] is True and kw["amp"] is True
    assert kw["nbs"] == 24
    assert round(kw["nbs"] / kw["batch"]) == 4  # gradient accumulation steps


def test_row_uses_primary_and_low_iou_thresholds() -> None:
    row = row_from_scores(3, _scores(0.6), primary_iou=0.5)
    assert set(row) == set(METRIC_FIELDS)
    assert row["epoch"] == 3
    assert row["f1"] == 0.6
    assert row["f1_iou_low"] == 0.65


def test_one_row_per_epoch_and_best_checkpoint_has_max_f1(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    for epoch, f1 in [(1, 0.5), (2, 0.7), (3, 0.6)]:
        last = tmp_path / f"last_{epoch}.pt"
        last.write_bytes(f"e{epoch}".encode())
        record_epoch(run, epoch, row_from_scores(epoch, _scores(f1), 0.5), last)

    lines = (run / "metrics.csv").read_text().splitlines()
    assert len(lines) == 1 + 3
    assert (run / "checkpoints" / "best_object_f1.pt").read_bytes() == b"e2"


def test_resume_replaces_rows_from_restarted_epoch(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    for epoch, f1 in [(1, 0.5), (2, 0.7), (3, 0.6)]:
        last = tmp_path / f"last_{epoch}.pt"
        last.write_bytes(b"x")
        record_epoch(run, epoch, row_from_scores(epoch, _scores(f1), 0.5), last)

    # Resume from epoch 2: epochs 2 and 3 are repeated, so their old rows must go.
    last = tmp_path / "last_resume.pt"
    last.write_bytes(b"resumed")
    record_epoch(run, 2, row_from_scores(2, _scores(0.65), 0.5), last)
    lines = (run / "metrics.csv").read_text().splitlines()
    epochs = [int(line.split(",")[0]) for line in lines[1:]]
    assert epochs == [1, 2]


def test_scoring_identical_masks_gives_f1_one() -> None:
    import numpy as np

    gt = {"a": [np.array([[10.0, 10.0], [30.0, 10.0], [30.0, 30.0], [10.0, 30.0]])]}
    scores = score_dataset(gt, gt, size=64, iou_thresholds=[0.5])
    assert scores["hungarian@0.5"]["f1"] == 1.0
    assert scores["pixel"]["iou"] == 1.0


def test_recorded_epochs_reads_bom_and_missing_file(tmp_path: Path) -> None:
    from src.models.yolo_train import recorded_epochs

    assert recorded_epochs(tmp_path) == set()
    last = tmp_path / "last.pt"
    last.write_bytes(b"x")
    record_epoch(tmp_path, 1, row_from_scores(1, _scores(0.5), 0.5), last)
    record_epoch(tmp_path, 2, row_from_scores(2, _scores(0.6), 0.5), last)
    # A byte-order mark, as written by Windows PowerShell, must not hide the header.
    text = (tmp_path / "metrics.csv").read_text(encoding="utf-8")
    (tmp_path / "metrics.csv").write_text("\ufeff" + text, encoding="utf-8")
    assert recorded_epochs(tmp_path) == {1, 2}

def test_callback_skips_repeated_hook_without_new_checkpoint(tmp_path: Path) -> None:
    import os
    import types

    from src.models.yolo_train import ObjectF1Callback

    wdir = tmp_path / "weights"
    wdir.mkdir()
    last = wdir / "last.pt"
    last.write_bytes(b"e1")
    trainer = types.SimpleNamespace(epoch=0, epochs=80, wdir=wdir, stop=False)

    callback = ObjectF1Callback(
        run_dir=tmp_path, val_images=tmp_path, val_labels=tmp_path, size=512, conf=0.25,
        iou_thresholds=[0.3, 0.5], primary_iou=0.5, early_stop_patience=12,
    )
    calls: list[int] = []
    callback.score_epoch = lambda epoch, ckpt: calls.append(epoch)  # type: ignore[method-assign]
    callback._record_resources = lambda trainer, epoch: None  # type: ignore[method-assign]

    callback(trainer)
    callback(trainer)  # same checkpoint: the repeated final-evaluation call
    assert calls == [1]

    trainer.epoch = 1
    stamp = last.stat().st_mtime_ns + 2_000_000_000
    last.write_bytes(b"e2")
    os.utime(last, ns=(stamp, stamp))
    callback(trainer)
    assert calls == [1, 2]
