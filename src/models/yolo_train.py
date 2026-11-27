"""YOLO11s-seg training wrapper (Task 11) and the per-epoch object-F1 callback (Task 12).

Checkpoint choice: after each epoch, the callback scores the latest checkpoint on the validation
split. It appends one row to metrics.csv and copies the best checkpoint (highest primary object
F1) to checkpoints/best_object_f1.pt. The Ultralytics fitness value is not used for reporting.

Validation images come from <dataset>/val.txt when it exists (per-experiment datasets, see
src/data/experiment_data.py). Otherwise they come from images/val, as in the Phase 1 dataset.
"""

from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path
from typing import Any

from omegaconf import DictConfig

from src.data.experiment_data import label_path_for, read_split_list
from src.models.evaluate import load_gt_polygons, predict_polygons, score_dataset

METRIC_FIELDS = [
    "epoch",
    "f1", "precision", "recall", "tp", "fp", "fn",
    "f1_iou_low", "precision_iou_low", "recall_iou_low",
    "f1_greedy", "pixel_iou", "pixel_dice", "pixel_precision", "pixel_recall",
]


def train_kwargs(cfg: DictConfig, data_yaml: Path, project: Path) -> dict[str, Any]:
    """Map the Hydra train.* keys to Ultralytics train() arguments.

    Gradient accumulation is set through nbs: Ultralytics accumulates round(nbs / batch) steps.
    """
    t = cfg.train
    return {
        "data": str(data_yaml),
        "imgsz": int(t.imgsz),
        "batch": int(t.batch),
        "epochs": int(t.epochs),
        "patience": 1000 if cfg.eval.get("early_stop_patience", None) is not None else int(t.patience),
        "optimizer": str(t.optimizer),
        "lr0": float(t.lr0),
        "weight_decay": float(t.weight_decay),
        "cos_lr": bool(t.cos_lr),
        "amp": bool(t.amp),
        "workers": int(t.workers),
        "nbs": int(t.nbs),
        "seed": int(cfg.seed),
        "project": str(project.resolve()),
        "name": "train",
        "exist_ok": True,
    }


RESOURCE_FIELDS = [
    "epoch", "train_seconds", "train_images_per_second", "peak_vram_gb",
    "ultra_val_seconds", "score_seconds",
]


def append_resource(run_dir: Path, row: dict[str, Any]) -> None:
    """Append one row to resources.csv (training time, throughput, peak VRAM, validation time).

    train_seconds excludes validation. ultra_val_seconds is Ultralytics' own validation on the
    validation list. score_seconds is the object-F1 scoring done by the callback.
    """
    path = run_dir / "resources.csv"
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESOURCE_FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def row_from_scores(epoch: int, scores: dict[str, Any], primary_iou: float) -> dict[str, Any]:
    """One metrics row. Primary is Hungarian matching at primary_iou. The low IoU row is the
    other threshold in eval.iou_thresholds, and greedy is the secondary column."""
    primary = scores[f"hungarian@{primary_iou}"]
    low_key = next(k for k in scores if k.startswith("hungarian@") and k != f"hungarian@{primary_iou}")
    low = scores[low_key]
    greedy = scores[f"greedy@{primary_iou}"]
    pixel = scores["pixel"]
    return {
        "epoch": epoch,
        "f1": round(primary["f1"], 6),
        "precision": round(primary["precision"], 6),
        "recall": round(primary["recall"], 6),
        "tp": primary["tp"],
        "fp": primary["fp"],
        "fn": primary["fn"],
        "f1_iou_low": round(low["f1"], 6),
        "precision_iou_low": round(low["precision"], 6),
        "recall_iou_low": round(low["recall"], 6),
        "f1_greedy": round(greedy["f1"], 6),
        "pixel_iou": round(pixel["iou"], 6),
        "pixel_dice": round(pixel["dice"], 6),
        "pixel_precision": round(pixel["precision"], 6),
        "pixel_recall": round(pixel["recall"], 6),
    }


def record_epoch(
    run_dir: Path,
    epoch: int,
    row: dict[str, Any],
    last_ckpt: Path,
) -> bool:
    """Write the row for one epoch and update the best checkpoint.

    Rows with epoch >= this epoch are dropped first, so a resumed run does not keep rows from
    epochs it is about to repeat. Returns True when this epoch is the new best.
    """
    csv_path = run_dir / "metrics.csv"
    rows: list[dict[str, Any]] = []
    if csv_path.exists():
        with csv_path.open(encoding="utf-8-sig") as fh:
            rows = [{k: float(v) if k not in ("epoch",) else int(v) for k, v in r.items()}
                    for r in csv.DictReader(fh)]
        rows = [r for r in rows if r["epoch"] < epoch]
    previous_best = max((r["f1"] for r in rows), default=-1.0)
    rows.append(row)

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (run_dir / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    is_best = row["f1"] > previous_best
    if is_best:
        checkpoints = run_dir / "checkpoints"
        checkpoints.mkdir(parents=True, exist_ok=True)
        shutil.copy2(last_ckpt, checkpoints / "best_object_f1.pt")
    return is_best


class ObjectF1Callback:
    """Ultralytics on_fit_epoch_end callback. Scores the validation list after each epoch.

    val_list: image paths to score. None means the PNGs in val_images (Phase 1 layout).
    Labels are found from each image path (images/ becomes labels/).
    """

    def __init__(
        self,
        run_dir: Path,
        val_images: Path,
        val_labels: Path,
        size: int,
        conf: float,
        iou_thresholds: list[float],
        primary_iou: float,
        early_stop_patience: int | None = None,
        val_list: list[Path] | None = None,
        n_train: int | None = None,
    ) -> None:
        self.early_stop_patience = early_stop_patience
        self._last_stamp: int | None = None
        self.run_dir = run_dir
        self.val_images = val_images
        self.val_labels = val_labels
        self.val_list = val_list
        self.n_train = n_train
        self.size = size
        self.conf = conf
        self.iou_thresholds = iou_thresholds
        self.primary_iou = primary_iou
        self._score_seconds = 0.0
        self._ultra_val_seconds = 0.0
        self._ultra_val_started: float | None = None

    def start_ultra_val(self, *_: Any) -> None:
        """Ultralytics on_val_start: start timing its own validation."""
        self._ultra_val_started = time.perf_counter()

    def end_ultra_val(self, *_: Any) -> None:
        """Ultralytics on_val_end: add its validation time to this epoch."""
        if self._ultra_val_started is not None:
            self._ultra_val_seconds += time.perf_counter() - self._ultra_val_started
            self._ultra_val_started = None

    def score_epoch(self, epoch: int, last: Path) -> None:
        """Score the checkpoint `last` as epoch `epoch` (1-based) and record the row."""
        from ultralytics import YOLO

        started = time.perf_counter()
        images = list(self.val_list) if self.val_list is not None else sorted(self.val_images.glob("*.png"))
        model = YOLO(str(last))
        preds = predict_polygons(model, images, self.conf, self.size)
        gts = {p.stem: load_gt_polygons(label_path_for(p), self.size) for p in images}
        scores = score_dataset(gts, preds, self.size, self.iou_thresholds)
        row = row_from_scores(epoch, scores, self.primary_iou)
        is_best = record_epoch(self.run_dir, epoch, row, last)
        self._score_seconds = time.perf_counter() - started
        print(
            f"[object-F1] epoch {epoch}: F1@{self.primary_iou}={row['f1']:.4f} "
            f"P={row['precision']:.4f} R={row['recall']:.4f}{' (best)' if is_best else ''}",
            flush=True,
        )

    def _record_resources(self, trainer: Any, epoch: int) -> None:
        import torch

        epoch_seconds = float(getattr(trainer, "epoch_time", 0.0) or 0.0)
        # Ultralytics' epoch_time includes its own validation, so subtract it to get training time.
        train_seconds = max(epoch_seconds - self._ultra_val_seconds, 0.0)
        if self.n_train is not None:
            n_train = self.n_train
        else:
            n_train = len(list((self.val_images.parent.parent / "images" / "train").glob("*.png")))
        peak = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0
        append_resource(
            self.run_dir,
            {
                "epoch": epoch,
                "train_seconds": round(train_seconds, 1),
                "train_images_per_second": round(n_train / train_seconds, 2) if train_seconds else 0.0,
                "peak_vram_gb": round(peak, 3),
                "ultra_val_seconds": round(self._ultra_val_seconds, 1),
                "score_seconds": round(self._score_seconds, 1),
            },
        )
        self._ultra_val_seconds = 0.0

    def __call__(self, trainer: Any) -> None:
        epoch = int(trainer.epoch) + 1
        last = Path(trainer.wdir) / "last.pt"
        if not last.exists() or epoch > int(trainer.epochs):
            # Ultralytics also calls this hook after the final evaluation. Only real epochs count.
            return
        # The final evaluation calls this hook again without saving a new last.pt. Skip when the
        # checkpoint is unchanged since the previous call, so no duplicate row is written.
        stamp = last.stat().st_mtime_ns
        if stamp == self._last_stamp:
            if self.early_stop_patience is not None:
                trainer.stop = True
            return
        self._last_stamp = stamp
        self.score_epoch(epoch, last)
        self._record_resources(trainer, epoch)
        if self.early_stop_patience is not None:
            best = best_epoch_from_csv(self.run_dir)
            if epoch - best >= self.early_stop_patience:
                trainer.stop = True
                print(f"[object-F1] early stop: no object-F1 gain for {self.early_stop_patience} epochs", flush=True)


def best_epoch_from_csv(run_dir: Path) -> int:
    """Epoch with the highest primary F1 in metrics.csv (earliest on ties). 0 if there are no rows."""
    csv_path = run_dir / "metrics.csv"
    if not csv_path.exists():
        return 0
    best_epoch, best_f1 = 0, -1.0
    with csv_path.open(encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if float(r["f1"]) > best_f1:
                best_epoch, best_f1 = int(r["epoch"]), float(r["f1"])
    return best_epoch


def recorded_epochs(run_dir: Path) -> set[int]:
    """Epoch numbers that already have a row in metrics.csv."""
    csv_path = run_dir / "metrics.csv"
    if not csv_path.exists():
        return set()
    with csv_path.open(encoding="utf-8-sig") as fh:
        return {int(r["epoch"]) for r in csv.DictReader(fh)}


def checkpoint_epoch(last: Path) -> int | None:
    """Number of completed epochs stored in a mid-run checkpoint (1-based).

    Ultralytics writes epoch -1 in the final checkpoint of a finished run. That returns None.
    """
    import torch

    ckpt = torch.load(last, map_location="cpu", weights_only=False)
    epoch = int(ckpt["epoch"])
    return None if epoch < 0 else epoch + 1


def train(cfg: DictConfig, run_dir: Path, data_yaml: Path, resume: bool = False) -> None:
    """Train YOLO11s-seg with the Phase 0 settings and the object-F1 callback.

    resume=True continues from run_dir/train/weights/last.pt with the same arguments.
    The checkpoint is saved before the callback writes its row. If the run stopped in between,
    the row for the checkpoint's epoch is missing, so it is scored here before training continues.
    """
    from ultralytics import YOLO

    yolo_root = data_yaml.parent
    callback = ObjectF1Callback(
        run_dir=run_dir,
        val_images=yolo_root / "images" / "val",
        val_labels=yolo_root / "labels" / "val",
        size=int(cfg.train.imgsz),
        conf=float(cfg.eval.conf),
        iou_thresholds=[float(v) for v in cfg.eval.iou_thresholds],
        primary_iou=float(cfg.eval.primary_iou),
        early_stop_patience=cfg.eval.get("early_stop_patience", None),
        val_list=read_split_list(yolo_root, "val"),
        n_train=len(read_split_list(yolo_root, "train")),
    )
    if resume:
        last = run_dir / "train" / "weights" / "last.pt"
        done_epoch = checkpoint_epoch(last)
        if done_epoch is not None and done_epoch not in recorded_epochs(run_dir):
            callback.score_epoch(done_epoch, last)
        model = YOLO(str(last))
        model.add_callback("on_fit_epoch_end", callback)
        model.add_callback("on_val_start", callback.start_ultra_val)
        model.add_callback("on_val_end", callback.end_ultra_val)
        model.train(resume=True)
    else:
        model = YOLO(str(cfg.train.model))
        model.add_callback("on_fit_epoch_end", callback)
        model.add_callback("on_val_start", callback.start_ultra_val)
        model.add_callback("on_val_end", callback.end_ultra_val)
        model.train(**train_kwargs(cfg, data_yaml, run_dir))
