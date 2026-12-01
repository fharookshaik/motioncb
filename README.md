# MotionCB

Detection and instance segmentation of ground-mounted solar installations in Germany from Sentinel-2 summer composites
(RGB, 10 m), trained on the V20260203 ground truth (dl-de/by-2-0).

**Status (2026-11-30): version 1.0.0.** All planned experiments are finished. See `docs/RESULTS.md` for every number and
`release/MODEL_CARD.md` for intended use and limitations.

## Headline results

| Evaluation | Score (object F1 at IoU 0.5) |
|---|---|
| Validation, full split, 3-seed mean (RGB) | 0.656 |
| Test, 2,786 chips, 3-seed mean (RGB) | 0.571 (seed 42: 0.582) |
| Five-fold block CV, test mean | 0.580 |
| National inference, test states (Baden-Württemberg, Sachsen-Anhalt), conf 0.25, IoU 0.5 | precision 0.339, recall 0.507, F1 0.406 |

The official national run uses 512 px windows without overlap. The gate check at 384 px overlap failed, and the 512 px
fallback passed. See `docs/RESULTS.md`, section Corrections.

## Repository layout

- `src/`: data preparation (`src/data`), models and inference (`src/models`), utilities.
- `scripts/`: experiment runner (`run_experiment.py`), job queue (`run_queue.py`), national inference (`predict_national.py`),
  error analysis (`analyse_national.py`), summary tables (`make_tables.py`), speed benchmark (`benchmark_inference.py`),
  ONNX export (`export_onnx.py`).
- `configs/`: protocol and recipe configuration. `configs/recipe.yaml` records the RGB choice.
- `tests/`: unit tests (`uv run pytest -q`).
- `release/`: model card, licence, citation, third-party notes, checksums, and weights (weights are not in git).
- `docs/RESULTS.md`: all results, corrections, limitations.
- `STATE.md`: project ledger and decision log.

Data, experiment outputs, and checkpoints are not in git (see `.gitignore`).

## Setup

Requires Python 3.12 and `uv`. Windows PowerShell was used for all runs.

```powershell
uv sync
uv run pytest -q
uv run ruff check .
```

Ground truth and boundary files are not redistributed. Obtain V20260203 from its source (dl-de/by-2-0) and the BKG VG250
product from gdz.bkg.bund.de, then place them under `data/raw/` as the scripts expect.

## Reproduce

1. Build chips and splits (see `src/data/` and `scripts/check_*.py`).
2. Train one protocol P2 run, for example the RGB baseline:
   `uv run python scripts/run_experiment.py p2_rgb_s42`
3. Run the queue of planned jobs: `uv run python scripts/run_queue.py` (reads `queue.yaml`).
4. Summary tables: `uv run python scripts/make_tables.py --phase p2 --baseline p2_rgb`
5. National inference at the official 512 px stride:
   `MOTIONCB_STRIDE=512 MOTIONCB_NATIONAL_OUT=experiments/national_s512 uv run python scripts/predict_national.py --run`
   Gate check on tile 31UGQ: add `--gate` instead of `--run`. Default stride (384) is kept for the failed-gate run.
6. National error analysis:
   `MOTIONCB_NATIONAL_OUT=experiments/national_s512 MOTIONCB_SUMMARY_DIR=experiments/summary_s512 uv run python scripts/analyse_national.py`
7. Speed and ONNX: `uv run python scripts/benchmark_inference.py` (needs an idle GPU) and
   `uv run python scripts/export_onnx.py`.

## Hardware and time

Measured on a laptop with an NVIDIA RTX 2000 Ada (8 GB), CUDA 12.8 build of PyTorch, 31.6 GB RAM, Windows 11.

- One YOLO11s-seg training run under protocol P2: about 1 to 6 hours, depending on early stopping and whether a second
  job shares the GPU.
- National inference on 69 tiles at 512 px: about 22 minutes on an idle GPU.
- Efficiency figures are model forward passes only (see `release/MODEL_CARD.md`).

## Known limitations

- Small installations (under 1 ha) and touching installations are often missed or merged. National recall for those is 0.37.
- Precision is a lower bound: rooftop PV and some ground-mounted parks are not in the ground truth.
- Most comparisons use one seed. Differences under 0.015 are not resolved.
- Gate G-NAT failed at 384 px overlap; the release uses the 512 px fallback.
- Full list: `docs/RESULTS.md`, section Limitations, and `release/MODEL_CARD.md`.

## Licence

Code and model: AGPL-3.0 (`LICENSE`), because the model uses Ultralytics YOLO11. Data credits and terms: `release/THIRD_PARTY.md`.
