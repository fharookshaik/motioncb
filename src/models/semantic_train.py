"""Training loop for the semantic Phase 1 models (SegFormer and U-Net++), with object-F1 scoring.

Settings follow the Phase 0 config (train.* and eval.*) so the bake-off compares like with like:
AdamW, learning rate with cosine decay to 1% of the start value, weight decay, batch 6 with gradient
accumulation to an effective batch of nbs=24, AMP, and early stopping on object F1 with patience
eval.early_stop_patience.

Loss is binary cross-entropy plus soft Dice on the sigmoid output.

Each epoch the validation chips are predicted, thresholded at 0.5, split into connected components
(instances, 8-connectivity, fragments under chips.min_fragment_px pixels dropped), and scored with the
same object metrics as Phase 0. Rows go to metrics.csv. The best checkpoint goes to
checkpoints/best_object_f1.pt. resources.csv records peak VRAM and throughput per epoch.
"""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.data.experiment_data import label_path_for, read_split_list
from src.data.semantic_masks import mask_from_label_file
from src.models.adapters import build_model
from src.models.evaluate import load_gt_polygons, score_dataset
from src.models.yolo_train import append_resource, record_epoch, row_from_scores
from src.utils.run import set_seed

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
class ChipDataset(Dataset):
    """RGB chip and binary semantic mask. Augmentation is a random flip and a random 90-degree turn.

    The chips of a split come from <yolo_root>/<split>.txt when it exists, else from images/<split>.
    Each label is found from its image path (images/ becomes labels/).
    """

    def __init__(self, yolo_root: Path, split: str, size: int, augment: bool, with_masks: bool = True) -> None:
        self.images = read_split_list(yolo_root, split)
        self.size = size
        self.augment = augment
        self.with_masks = with_masks

    def __len__(self) -> int:
        return len(self.images)

    def label_for(self, image: Path) -> Path:
        return label_path_for(image)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        path = self.images[index]
        image = np.asarray(Image.open(path).convert("RGB"))
        if not self.with_masks:  # scoring reads ground truth from the label files, not from here
            mask = np.zeros((self.size, self.size), dtype=np.uint8)
            x = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float() / 255.0
            return (x - IMAGENET_MEAN) / IMAGENET_STD, torch.zeros(1, self.size, self.size)
        mask = mask_from_label_file(self.label_for(path), self.size)
        if self.augment:
            turns = np.random.randint(4)
            image = np.rot90(image, turns, axes=(0, 1))
            mask = np.rot90(mask, turns, axes=(0, 1))
            if np.random.rand() < 0.5:
                image = np.fliplr(image)
                mask = np.fliplr(mask)
        x = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float() / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        y = torch.from_numpy(np.ascontiguousarray(mask)).float().unsqueeze(0)
        return x, y


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy plus soft Dice, averaged over the batch."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    prob = torch.sigmoid(logits)
    intersection = (prob * target).sum(dim=(1, 2, 3))
    total = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = 1.0 - (2.0 * intersection + 1.0) / (total + 1.0)
    return bce + dice.mean()


def probability_to_polygons(prob: np.ndarray, threshold: float, min_pixels: int) -> list[np.ndarray]:
    """Connected components of the thresholded mask, as outer polygons in pixel coordinates.

    Each component is traced inside its own bounding box, so the cost follows the component size,
    not the chip size.
    """
    binary = (prob >= threshold).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    polygons: list[np.ndarray] = []
    for component in range(1, count):
        x, y, width, height, area = (int(v) for v in stats[component])
        if area < min_pixels:
            continue
        crop = (labels[y:y + height, x:x + width] == component).astype(np.uint8)
        contours, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        outer = max(contours, key=cv2.contourArea)
        if len(outer) >= 3:
            polygons.append(outer.reshape(-1, 2).astype(float) + np.array([x, y], dtype=float))
    return polygons

@torch.no_grad()
def predict_probabilities(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> list[np.ndarray]:
    """Sigmoid probability maps for each chip in loader order."""
    model.eval()
    out: list[np.ndarray] = []
    for x, _ in loader:
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(x.to(device, non_blocking=True))
        probs = torch.sigmoid(logits.float()).squeeze(1).cpu().numpy()
        out.extend(list(probs))
    return out


def evaluate_split(
    model: torch.nn.Module,
    dataset: ChipDataset,
    device: torch.device,
    cfg: DictConfig,
) -> tuple[dict[str, Any], dict[str, list[np.ndarray]], dict[str, list[np.ndarray]]]:
    """Scores for one split. Returns (scores, ground truth, predictions), keyed by chip stem."""
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=int(cfg.train.workers))
    dataset.with_masks = False
    probs = predict_probabilities(model, loader, device)
    size = int(cfg.train.imgsz)
    min_pixels = int(cfg.chips.min_fragment_px)
    threshold = float(cfg.eval.mask_threshold)
    preds: dict[str, list[np.ndarray]] = {}
    gts: dict[str, list[np.ndarray]] = {}
    for path, prob in zip(dataset.images, probs):
        stem = path.stem
        preds[stem] = probability_to_polygons(prob, threshold, min_pixels)
        gts[stem] = load_gt_polygons(dataset.label_for(path), size)
    scores = score_dataset(gts, preds, size, [float(v) for v in cfg.eval.iou_thresholds])
    return scores, gts, preds


def train_semantic(cfg: DictConfig, architecture: str, run_dir: Path) -> None:
    """Train one semantic architecture on cfg.paths.yolo (images and labels per split)."""
    set_seed(int(cfg.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yolo_root = Path(cfg.paths.yolo)
    size = int(cfg.train.imgsz)
    batch = int(cfg.train.batch)
    accumulate = max(1, round(int(cfg.train.nbs) / batch))
    epochs = int(cfg.train.epochs)
    patience = int(cfg.eval.early_stop_patience)
    use_amp = bool(cfg.train.amp) and device.type == "cuda"

    train_set = ChipDataset(yolo_root, "train", size, augment=True)
    val_set = ChipDataset(yolo_root, "val", size, augment=False, with_masks=False)
    loader = DataLoader(
        train_set,
        batch_size=batch,
        shuffle=True,
        num_workers=int(cfg.train.workers),
        pin_memory=device.type == "cuda",
        drop_last=False,
        persistent_workers=int(cfg.train.workers) > 0,
    )

    model = build_model(architecture, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(cfg.train.lr0), weight_decay=float(cfg.train.weight_decay)
    )
    eta_min = float(cfg.train.lr0) * 0.01
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda e: eta_min / float(cfg.train.lr0)
        + (1 - eta_min / float(cfg.train.lr0)) * 0.5 * (1 + math.cos(math.pi * e / epochs)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    last = run_dir / "weights" / "last.pt"
    last.parent.mkdir(parents=True, exist_ok=True)
    start_epoch = 0
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = int(state["epoch"]) + 1
        print(f"Resuming {architecture} from epoch {start_epoch}", flush=True)

    val_csv = run_dir / "metrics.csv"
    best_epoch = 0
    best_f1 = -1.0
    if val_csv.exists():
        with val_csv.open(encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                if float(r["f1"]) > best_f1:
                    best_f1, best_epoch = float(r["f1"]), int(r["epoch"])

    primary = float(cfg.eval.primary_iou)
    for epoch in range(start_epoch, epochs):
        epoch_number = epoch + 1
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model.train()
        started = time.time()
        optimizer.zero_grad(set_to_none=True)
        for step, (x, y) in enumerate(loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
            loss = segmentation_loss(logits.float(), y) / accumulate
            scaler.scale(loss).backward()
            if (step + 1) % accumulate == 0 or step + 1 == len(loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        train_seconds = time.time() - started
        peak = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
        append_resource(
            run_dir,
            {
                "epoch": epoch_number,
                "train_seconds": round(train_seconds, 1),
                "train_images_per_second": round(len(train_set) / train_seconds, 2),
                "peak_vram_gb": round(peak, 3),
            },
        )

        scores, _, _ = evaluate_split(model, val_set, device, cfg)
        row = row_from_scores(epoch_number, scores, primary)
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "architecture": architecture,
            },
            last,
        )
        record_epoch(run_dir, epoch_number, row, last)
        print(
            f"[{architecture}] epoch {epoch_number}: F1@{primary}={row['f1']:.4f} "
            f"P={row['precision']:.4f} R={row['recall']:.4f} ({train_seconds / 60:.1f} min train)",
            flush=True,
        )
        if row["f1"] > best_f1:
            best_f1, best_epoch = row["f1"], epoch_number
        if epoch_number - best_epoch >= patience:
            print(f"[{architecture}] early stop: no object-F1 gain for {patience} epochs", flush=True)
            break
