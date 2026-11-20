"""Phase 1 architecture bake-off: train M1 to M6, score the test split, write the comparison table.

Models (decision O2):
    M1 yolo11s_seg          YOLO11s-seg, Phase 0 reference
    M2 segformer_b0         SegFormer-B0
    M3 segformer_b1         SegFormer-B1
    M4 unetpp_convnext_tiny U-Net++ with ConvNeXt-Tiny
    M5 unetpp_efficientnetv2_s  U-Net++ with EfficientNetV2-S
    M6 yolo11m_seg          YOLO11m-seg

All models use configs/phase1_bakeoff.yaml: same chips, splits, seed, and budget. A model is skipped
when its best checkpoint exists. An unfinished model resumes from its last checkpoint.

Examples:
    uv run python scripts/phase1_bakeoff.py --dry-run
    uv run python scripts/phase1_bakeoff.py --models M2,M3
    uv run python scripts/phase1_bakeoff.py --stage eval
    uv run python scripts/phase1_bakeoff.py train.epochs=1 --models M2   (smoke test)
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

MODELS: dict[str, dict[str, str]] = {
    "M1": {"name": "yolo11s_seg", "kind": "yolo", "weights": "yolo11s-seg.pt"},
    "M2": {"name": "segformer_b0", "kind": "semantic", "arch": "segformer_b0"},
    "M3": {"name": "segformer_b1", "kind": "semantic", "arch": "segformer_b1"},
    "M4": {"name": "unetpp_convnext_tiny", "kind": "semantic", "arch": "unetpp_convnext_tiny"},
    "M5": {"name": "unetpp_efficientnetv2_s", "kind": "semantic", "arch": "unetpp_efficientnetv2_s"},
    "M6": {"name": "yolo11m_seg", "kind": "yolo", "weights": "yolo11m-seg.pt"},
}
COLUMNS = [
    "model", "architecture", "params_millions", "epochs_run", "best_epoch",
    "val_f1_iou05", "test_precision_iou05", "test_recall_iou05", "test_f1_iou05",
    "test_f1_iou03", "test_f1_greedy_iou05", "test_pixel_iou",
    "peak_vram_gb", "median_train_images_per_second",
]


def bakeoff_dir(cfg: DictConfig) -> Path:
    return REPO_ROOT / "experiments" / str(cfg.exp_id)


def train_model(cfg: DictConfig, code: str, spec: dict[str, str]) -> None:
    from src.models.semantic_train import train_semantic
    from src.models.yolo_train import train as train_yolo
    from src.utils.run import prepare_run

    run_dir = bakeoff_dir(cfg) / f"{code}_{spec['name']}"
    if (run_dir / "DONE").exists():
        print(f"[{code}] already trained, skipping", flush=True)
        return
    prepare_run(run_dir, cfg)
    if spec["kind"] == "yolo":
        cfg.train.model = spec["weights"]
        resume = (run_dir / "train" / "weights" / "last.pt").exists()
        train_yolo(cfg, run_dir, (Path(cfg.paths.yolo) / "dataset.yaml").resolve(), resume=resume)
    else:
        train_semantic(cfg, spec["arch"], run_dir)
    # Written only after training returns. A best checkpoint alone does not mean the model is finished.
    (run_dir / "DONE").write_text("training finished\n", encoding="utf-8")


def evaluate_test(cfg: DictConfig, code: str, spec: dict[str, str]) -> dict[str, object]:
    """Score the best checkpoint on the test split and return one comparison row."""
    import torch

    from src.models.adapters import build_model
    from src.models.evaluate import load_gt_polygons, predict_polygons, score_dataset
    from src.models.semantic_train import ChipDataset, evaluate_split
    from src.models.yolo_train import best_epoch_from_csv

    run_dir = bakeoff_dir(cfg) / f"{code}_{spec['name']}"
    best = run_dir / "checkpoints" / "best_object_f1.pt"
    size = int(cfg.train.imgsz)
    yolo_root = Path(cfg.paths.yolo)
    iou_thresholds = [float(v) for v in cfg.eval.iou_thresholds]
    primary = float(cfg.eval.primary_iou)

    if spec["kind"] == "yolo":
        from ultralytics import YOLO

        model = YOLO(str(best))
        params = sum(p.numel() for p in model.model.parameters())
        images = sorted((yolo_root / "images" / "test").glob("*.png"))
        preds = predict_polygons(model, images, float(cfg.eval.conf), size)
        gts = {p.stem: load_gt_polygons(yolo_root / "labels" / "test" / f"{p.stem}.txt", size) for p in images}
        scores = score_dataset(gts, preds, size, iou_thresholds)
        architecture = spec["weights"]
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = build_model(spec["arch"], pretrained=False)
        net.load_state_dict(torch.load(best, map_location="cpu", weights_only=False)["model"])
        net.to(device)
        params = sum(p.numel() for p in net.parameters())
        scores, _, _ = evaluate_split(net, ChipDataset(yolo_root, "test", size, augment=False), device, cfg)
        architecture = spec["arch"]

    resources = run_dir / "resources.csv"
    peak, throughput = 0.0, []
    if resources.exists():
        with resources.open(encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                peak = max(peak, float(r["peak_vram_gb"]))
                if float(r["train_images_per_second"]) > 0:
                    throughput.append(float(r["train_images_per_second"]))
    history = run_dir / "metrics.csv"
    epochs_run = 0
    val_best = 0.0
    if history.exists():
        with history.open(encoding="utf-8-sig") as fh:
            rows_read = list(csv.DictReader(fh))
        epochs_run = len(rows_read)
        val_best = max(float(r["f1"]) for r in rows_read)

    hung = scores[f"hungarian@{primary}"]
    row = {
        "model": f"{code} {spec['name']}",
        "architecture": architecture,
        "params_millions": round(params / 1e6, 2),
        "epochs_run": epochs_run,
        "best_epoch": best_epoch_from_csv(run_dir),
        "val_f1_iou05": round(val_best, 4),
        "test_precision_iou05": round(hung["precision"], 4),
        "test_recall_iou05": round(hung["recall"], 4),
        "test_f1_iou05": round(hung["f1"], 4),
        "test_f1_iou03": round(scores["hungarian@0.3"]["f1"], 4),
        "test_f1_greedy_iou05": round(scores[f"greedy@{primary}"]["f1"], 4),
        "test_pixel_iou": round(scores["pixel"]["iou"], 4),
        "peak_vram_gb": round(peak, 2),
        "median_train_images_per_second": round(sorted(throughput)[len(throughput) // 2], 2) if throughput else 0.0,
    }
    (run_dir / "test_scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    return row


def write_comparison(cfg: DictConfig, rows: list[dict[str, object]]) -> None:
    out = bakeoff_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Phase 1 bake-off: test split",
        "",
        (f"Test states: {', '.join(cfg.split.test_bundeslaender)}. Validation (checkpoint choice): "
         f"{', '.join(cfg.split.val_bundeslaender)}. Object metrics use Hungarian matching unless noted. "
         "Peak VRAM and throughput come from training on this GPU."),
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "---|" * len(COLUMNS),
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row[c]) for c in COLUMNS) + " |")
    (out / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--help" in args or "-h" in args:
        print(__doc__)
        return 0
    dry_run = "--dry-run" in args
    stage = "all"
    selected = list(MODELS)
    overrides: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--models":
            selected = [m.strip() for m in args[i + 1].split(",")]
            i += 2
            continue
        if a == "--stage":
            stage = args[i + 1]
            i += 2
            continue
        if a != "--dry-run":
            overrides.append(a)
        i += 1
    unknown = [m for m in selected if m not in MODELS]
    if unknown:
        raise SystemExit(f"Unknown models: {unknown}. Choose from {list(MODELS)}")

    os.chdir(REPO_ROOT)
    with initialize_config_dir(version_base="1.3", config_dir=str((REPO_ROOT / "configs").resolve())):
        cfg = compose(config_name="phase1_bakeoff", overrides=overrides)
    print(f"Phase 1 bake-off. Models: {selected}. Stage: {stage}. Run folder: {bakeoff_dir(cfg)}")
    if dry_run:
        return 0

    from src.utils.run import set_seed

    set_seed(int(cfg.seed))
    if stage in ("all", "train"):
        for code in selected:
            print(f"[{code}] training {MODELS[code]['name']}", flush=True)
            train_model(cfg, code, MODELS[code])
    if stage in ("all", "eval"):
        rows = []
        for code, spec in MODELS.items():
            run_dir = bakeoff_dir(cfg) / f"{code}_{spec['name']}"
            if (run_dir / "checkpoints" / "best_object_f1.pt").exists():
                print(f"[{code}] scoring test split", flush=True)
                rows.append(evaluate_test(cfg, code, spec))
        if rows:
            write_comparison(cfg, rows)
            print(f"Wrote {bakeoff_dir(cfg) / 'comparison.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
