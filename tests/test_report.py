"""Overlay routing and report contents on synthetic data."""

from pathlib import Path

import cv2
import numpy as np
from hydra import compose, initialize
from omegaconf import DictConfig

from src.models.report import save_overlays, write_report


def _cfg() -> DictConfig:
    with initialize(version_base="1.3", config_path="../configs"):
        return compose(config_name="phase0_baseline", overrides=["exp_id=test_report"])


def _square(x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def test_overlays_route_tp_fp_and_fn(tmp_path: Path) -> None:
    size = 64
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    cv2.imwrite(str(image_dir / "tp_chip.png"), np.zeros((size, size, 3), np.uint8))
    cv2.imwrite(str(image_dir / "fp_chip.png"), np.zeros((size, size, 3), np.uint8))
    cv2.imwrite(str(image_dir / "fn_chip.png"), np.zeros((size, size, 3), np.uint8))

    gts = {
        "tp_chip": [_square(10, 10, 30, 30)],
        "fp_chip": [],
        "fn_chip": [_square(40, 40, 60, 60)],
    }
    preds = {
        "tp_chip": [_square(10, 10, 30, 30)],
        "fp_chip": [_square(5, 5, 20, 20)],
        "fn_chip": [],
    }
    out = tmp_path / "overlays"
    counts = save_overlays(gts, preds, image_dir, out, size, iou_threshold=0.5, per_kind=10, seed=0)

    assert counts == {"tp": 1, "fp": 1, "fn": 1}
    assert (out / "tp" / "tp_chip.png").exists()
    assert (out / "fp" / "fp_chip.png").exists()
    assert (out / "fn" / "fn_chip.png").exists()
    assert not (out / "fp" / "tp_chip.png").exists()


def _scores(f1: float) -> dict:
    block = {"precision": f1, "recall": f1, "f1": f1, "tp": 1, "fp": 0, "fn": 0,
             "by_bin": {"small": {"tp": 0, "fp": 0, "fn": 0}, "medium": {"tp": 1, "fp": 0, "fn": 0},
                        "large": {"tp": 0, "fp": 0, "fn": 0}}}
    return {
        "hungarian@0.3": block,
        "hungarian@0.5": block,
        "greedy@0.3": block,
        "greedy@0.5": block,
        "pixel": {"iou": f1, "dice": f1, "precision": f1, "recall": f1},
    }


def test_report_gate_verdict_follows_f1(tmp_path: Path) -> None:
    cfg = _cfg()
    ckpt = tmp_path / "best_object_f1.pt"
    ckpt.write_bytes(b"x")
    split = {"images": 10, "positive": 5, "negative": 5}

    (tmp_path / "pass").mkdir()
    passing = write_report(tmp_path / "pass", _scores(0.7), cfg, ckpt, {}, split)
    text = passing.read_text(encoding="utf-8")
    assert "**PASS.**" in text
    assert "## Size strata" in text
    assert "## Caveats" in text

    (tmp_path / "fail").mkdir()
    failing = write_report(tmp_path / "fail", _scores(0.5), cfg, ckpt, {}, split)
    assert "**FAIL.**" in failing.read_text(encoding="utf-8")
