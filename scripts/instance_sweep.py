"""Instance extraction sweep for the semantic models M2 to M5 (runbook T1.2).

Subcommands:
    cache   Run each semantic checkpoint on the validation and test chips and write float16 probability maps
            to data/cache/probs_<model>_<split>/<chip>.npy. Uses the GPU in small batches. Resumes per model.
    sweep   For each model, score 11 extraction settings on the validation split: threshold 0.3, 0.4, 0.5, 0.6,
            0.7 (connected components), and watershed at threshold 0.5 with min_distance 5, 8, 12 and h 0.3, 0.5.
            The best setting per model is chosen on validation F1@0.5. The test split is scored with the chosen
            setting and with the baseline (threshold 0.5), which must reproduce comparison.csv.
            Writes experiments/phase1_bakeoff/instance_sweep.json and instance_addendum.md.

Examples:
    uv run python scripts/instance_sweep.py cache --models M2,M3
    uv run python scripts/instance_sweep.py sweep --workers 4
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

YOLO_ROOT = REPO / "data" / "yolo_p1"
CACHE = REPO / "data" / "cache"
BAKEOFF = REPO / "experiments" / "phase1_bakeoff"
SIZE = 512
MIN_PIXELS = 10
IOU_THRESHOLDS = [0.3, 0.5]
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
WS_THRESHOLD = 0.5
WS_DISTANCES = [5, 8, 12]
WS_H = [0.3, 0.5]
BASELINE = "thr0.5"

MODELS: dict[str, dict[str, str]] = {
    "M2": {"name": "segformer_b0", "arch": "segformer_b0"},
    "M3": {"name": "segformer_b1", "arch": "segformer_b1"},
    "M4": {"name": "unetpp_convnext_tiny", "arch": "unetpp_convnext_tiny"},
    "M5": {"name": "unetpp_efficientnetv2_s", "arch": "unetpp_efficientnetv2_s"},
}


def setting_keys() -> list[str]:
    keys = [f"thr{t}" for t in THRESHOLDS]
    keys += [f"ws_d{d}_h{h}" for d in WS_DISTANCES for h in WS_H]
    return keys


def cache_dir(code: str, split: str) -> Path:
    return CACHE / f"probs_{code}_{split}"


def cache_models(codes: list[str], splits: list[str], batch: int) -> None:
    import torch
    from torch.utils.data import DataLoader

    from src.data.experiment_data import read_split_list
    from src.models.adapters import build_model
    from src.models.semantic_train import ChipDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for code in codes:
        spec = MODELS[code]
        run_dir = BAKEOFF / f"{code}_{spec['name']}"
        checkpoint = run_dir / "checkpoints" / "best_object_f1.pt"
        net = build_model(spec["arch"], pretrained=False)
        net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"])
        net.to(device).eval()
        for split in splits:
            out = cache_dir(code, split)
            out.mkdir(parents=True, exist_ok=True)
            dataset = ChipDataset(YOLO_ROOT, split, SIZE, augment=False, with_masks=False)
            images = read_split_list(YOLO_ROOT, split)
            if all((out / f"{p.stem}.npy").exists() for p in images):
                print(f"[{code}] {split}: cache complete ({len(images)} chips)", flush=True)
                continue
            loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=2)
            position = 0
            with torch.no_grad():
                for x, _ in loader:
                    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                        logits = net(x.to(device, non_blocking=True))
                    probs = torch.sigmoid(logits.float()).squeeze(1).cpu().numpy().astype(np.float16)
                    for prob in probs:
                        np.save(out / f"{images[position].stem}.npy", prob)
                        position += 1
            peak = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
            print(f"[{code}] {split}: cached {position} maps, peak VRAM {peak:.2f} GB", flush=True)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
        del net
        if device.type == "cuda":
            torch.cuda.empty_cache()


def extract_all(args: tuple[str, str]) -> tuple[str, dict[str, list[np.ndarray]]]:
    """Worker: all settings for one cached chip. Returns (stem, {setting: polygons})."""
    from src.models.instances import threshold_polygons, watershed_polygons

    path, stem = args
    prob = np.load(path).astype(np.float32)
    out: dict[str, list[np.ndarray]] = {}
    for t in THRESHOLDS:
        out[f"thr{t}"] = threshold_polygons(prob, t, MIN_PIXELS)
    for d in WS_DISTANCES:
        for h in WS_H:
            out[f"ws_d{d}_h{h}"] = watershed_polygons(prob, WS_THRESHOLD, d, h, MIN_PIXELS)
    return stem, out


def extract_split(code: str, split: str, workers: int) -> dict[str, dict[str, list[np.ndarray]]]:
    from src.data.experiment_data import read_split_list

    images = read_split_list(YOLO_ROOT, split)
    jobs = [(str(cache_dir(code, split) / f"{p.stem}.npy"), p.stem) for p in images]
    polys: dict[str, dict[str, list[np.ndarray]]] = {key: {} for key in setting_keys()}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for stem, per_setting in pool.map(extract_all, jobs, chunksize=32):
            for key, value in per_setting.items():
                polys[key][stem] = value
    return polys


def ground_truth(split: str) -> dict[str, list[np.ndarray]]:
    from src.data.experiment_data import label_path_for, read_split_list
    from src.models.evaluate import load_gt_polygons

    return {
        p.stem: load_gt_polygons(label_path_for(p), SIZE)
        for p in read_split_list(YOLO_ROOT, split)
    }


def sweep(codes: list[str], workers: int) -> int:
    from src.models.evaluate import score_dataset

    results: dict[str, Any] = {}
    gt_val = ground_truth("val")
    gt_test = ground_truth("test")
    for code in codes:
        spec = MODELS[code]
        print(f"[{code}] sweep on validation", flush=True)
        polys_val = extract_split(code, "val", workers)
        val_scores = {key: score_dataset(gt_val, polys_val[key], SIZE, IOU_THRESHOLDS) for key in setting_keys()}
        val_f1 = {key: round(val_scores[key]["hungarian@0.5"]["f1"], 6) for key in setting_keys()}
        best = max(setting_keys(), key=lambda k: (val_f1[k], k == BASELINE))

        print(f"[{code}] scoring test with {BASELINE} and {best}", flush=True)
        polys_test = extract_split(code, "test", workers)
        test_base = score_dataset(gt_test, polys_test[BASELINE], SIZE, IOU_THRESHOLDS)
        test_best = score_dataset(gt_test, polys_test[best], SIZE, IOU_THRESHOLDS)
        results[code] = {
            "name": spec["name"],
            "val_f1_iou05": val_f1,
            "chosen": best,
            "val_f1_baseline": val_f1[BASELINE],
            "val_f1_chosen": val_f1[best],
            "test_f1_iou05_baseline": round(test_base["hungarian@0.5"]["f1"], 6),
            "test_recall_baseline": round(test_base["hungarian@0.5"]["recall"], 6),
            "test_f1_iou05_chosen": round(test_best["hungarian@0.5"]["f1"], 6),
            "test_recall_chosen": round(test_best["hungarian@0.5"]["recall"], 6),
            "test_f1_iou03_chosen": round(test_best["hungarian@0.3"]["f1"], 6),
        }
        print(f"[{code}] chosen {best}: val {val_f1[best]:.4f} (baseline {val_f1[BASELINE]:.4f}), "
              f"test {results[code]['test_f1_iou05_chosen']:.4f} (baseline {results[code]['test_f1_iou05_baseline']:.4f})",
              flush=True)

    BAKEOFF.mkdir(parents=True, exist_ok=True)
    (BAKEOFF / "instance_sweep.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_addendum(results)
    return 0


def old_test_f1() -> dict[str, float]:
    """Phase 1 test F1@0.5 per model name, from comparison.csv (the unchanged table)."""
    path = BAKEOFF / "comparison.csv"
    out: dict[str, float] = {}
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out[row["model"].split(" ", 1)[1]] = float(row["test_f1_iou05"])
    return out


def write_addendum(results: dict[str, Any]) -> None:
    old = old_test_f1()
    lines = [
        "# Phase 1.5 addendum: instance extraction on semantic models (T1.2)",
        "",
        ("Settings were chosen on the validation split (F1@0.5, Hungarian matching). The test split was scored once "
        "with the chosen setting. The original comparison table (comparison.md) is unchanged."),
        "",
        ("Sweep: threshold 0.3, 0.4, 0.5, 0.6, 0.7 on connected components. Watershed at threshold 0.5 with "
        "min_distance 5, 8, 12 and h 0.3, 0.5."),
        "",
        ("| model | Phase 1 test F1@0.5 (comparison.md) | test F1@0.5, threshold 0.5 (recomputed) | chosen setting | "
        "val F1@0.5 baseline | val F1@0.5 chosen | test F1@0.5 chosen | test recall chosen | test F1@0.3 chosen |"),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for code, r in results.items():
        lines.append(
            f"| {code} {r['name']} | {old.get(r['name'], float('nan')):.4f} | {r['test_f1_iou05_baseline']:.4f} | "
            f"{r['chosen']} | {r['val_f1_baseline']:.4f} | {r['val_f1_chosen']:.4f} | "
            f"{r['test_f1_iou05_chosen']:.4f} | {r['test_recall_chosen']:.4f} | {r['test_f1_iou03_chosen']:.4f} |"
        )
    BAKEOFF.mkdir(parents=True, exist_ok=True)
    (BAKEOFF / "instance_addendum.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    cache_p = sub.add_parser("cache")
    cache_p.add_argument("--models", default="M2,M3,M4,M5")
    cache_p.add_argument("--splits", default="val,test")
    cache_p.add_argument("--batch", type=int, default=4)
    sweep_p = sub.add_parser("sweep")
    sweep_p.add_argument("--models", default="M2,M3,M4,M5")
    sweep_p.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    codes = [m.strip() for m in args.models.split(",")]
    if args.command == "cache":
        cache_models(codes, [s.strip() for s in args.splits.split(",")], args.batch)
        return 0
    return sweep(codes, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
