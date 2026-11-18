# MotionCB Implementation Plan

Persistent plan for the MotionCB project (ground-mounted PV detection and segmentation in Germany from Sentinel-2). Newer sessions should read this file first, then continue from the first unchecked task in the Status section.

Source blueprint: `PROJECT_BLUEPRINT.md`. Where this plan and the blueprint differ, this plan wins because it records the decisions made since.

---

## 1. Goal

Build a reproducible, open-source pipeline that detects and segments ground-mounted solar installations across Germany using only open satellite imagery (Sentinel-2, with Sentinel-1 added in Phase 2). Run a model bake-off, ablations, spatial generalization tests, and release the code, weights, and results.

Positive class: Ground-mounted, Agrivoltaics, Big parking lot, Floating-mounted.

---

## 2. Locked decisions

| # | Topic | Decision |
|---|-------|----------|
| D1 | Scope | Full roadmap, Phases 0 to 5. Phases 1 to 5 get a detailed task list when they start. |
| D2 | Python | 3.12. Update `.python-version` and `requires-python` to 3.12. |
| D3 | Package manager | `uv` only. No `pip install` outside uv. |
| D4 | Phase 0 coverage | Full Germany from the start. Tasks 5 to 7 use a small test area during development, then Task 8 runs the full build. |
| D5 | Phase 0 input | RGB only (B04, B03, B02) at 10 m. Multispectral is tested in Phase 2. |
| D6 | Phase 0 model | YOLOv11s-seg (Ultralytics). |
| D7 | Phase 0 success | Pipeline runs end to end, and object-level F1 at IoU 0.5 on the validation split is at least 0.65. |
| D8 | Composite | Summer median composite, 1 June to 31 August 2024, SCL cloud masking. Year and season set in Hydra (`composite.year`, `composite.start`, `composite.end`). Fallback: most recent complete summer on Planetary Computer. |
| D9 | Validation holdout | Validation: Niedersachsen and Bayern. Training: all other Bundesländer. Configurable list. |
| D10 | YOLO export format | PNG copies for the YOLO dataset in Phase 0. Master chips stay as GeoTIFF. The chip index keeps the georeference. |
| D11 | Minimum area | Default 0.25 ha. Config accepts 0.1, 0.25, 0.5, 1.0 ha so Phase 3 reuses the code. |
| D12 | License | Code under AGPL-3.0 (because of Ultralytics). README and model card credit V20260203 (dl-de/by-2-0, Manske / UFZ) and VG250 (BKG terms of use). |
| D13 | Primary metric | Hungarian matching at IoU 0.5, object-level F1. Greedy (COCO-style) matching is a secondary column only. |
| D14 | Best checkpoint | Custom object-F1 callback chooses `best_object_f1.pt`. This is the source of truth for reporting. Ultralytics' own `best.pt` is kept but not used in reports. |
| D15 | Chip storage | Master chips as uint8 GeoTIFF. Raw reflectance is not kept in Phase 0. |
| D16 | Experience level | User has little prior experience. Each task explains steps and rationale. |

---

## 3. Background facts (verified or flagged)

- **V20260203 ground truth:** `Solar_Energy_V20260203.gpkg` has 14,250 records. 7,744 records (281 MW) were excluded because their location could not be matched to the reference source. `Solar_Energy_Polygons_V20260203.gpkg` has 10,984 features covering 41,823 ha.
- **Release notes naming:** The notes say `Gas_Production`, but the file is `Gas_Producer`. Not relevant to solar.
- **VG250:** `data/raw/bkg_vg250/vg250_ebenen_0101/DE_VG250.gpkg`. Layer names are not yet verified (Task 4). Documentation PDFs are in `data/raw/bkg_vg250/dokumentation/`. The terms-of-use PDF is `nutzungsbedingungen_vg250.pdf`.
- **Ultralytics multichannel:** Not verified. The docs fetched did not show a multispectral section, and "COCO8-Multispectral" could not be confirmed. Default loader expects 3-channel images. This is why Phase 0 is RGB only.
- **Blueprint install command:** `uv add ... --index-url` is pip syntax. In uv, declare the PyTorch CUDA index under `[[tool.uv.index]]`, then add packages with `--index`.
- **Blueprint training keys:** `accumulate_grad_batches` and `precision: 16-mixed` are PyTorch Lightning names. Ultralytics uses `nbs` for gradient accumulation and `amp` for mixed precision.
- **Literature:** No verified German GMPV paper findings yet. The user's curated list (Manske data paper, Ultralytics docs, TorchGeo docs, Planetary Computer docs, VG250 docs, German and European Sentinel-2 PV work, COCO-style matching) is the reference set. Literature summary is a to-do.
- **Storage estimate:** uint8 RGB 512 px chip is about 0.79 MB as GeoTIFF. About 20k chips is about 16 GB. PNG copies for YOLO are somewhat larger, so recheck after the pilot.

---

## 4. Architecture

```mermaid
flowchart LR
    A[V20260203 GPKG] --> B[prepare_gt: filter and join]
    V[VG250 Bundeslaender] --> C[splits: spatial folds]
    B --> C
    B --> D[hard-negative zone >2 km]
    P[Planetary Computer S2 L2A] --> E[cloud-masked composite per MGRS tile]
    E --> F[512 px RGB chips - GeoTIFF master]
    B --> F
    D --> F
    C --> F
    F --> G[YOLO-seg dataset export - PNG]
    G --> H[train YOLO11s-seg]
    H --> I[evaluate: object F1 and pixel IoU]
    I --> J[report and overlays]
```

Design choices:
- One cloud-masked composite per MGRS tile, then chips are cropped from it. Querying STAC per chip would be too slow for about 20k chips.
- Hydra holds experiment settings. Each run writes its resolved config to `experiments/<exp_id>/config.yaml`.
- Phase 0 config keys (illustrative):
  ```yaml
  composite:
    year: 2024
    start: "06-01"
    end: "08-31"
    fallback: most_recent_complete_summer
  split:
    val_bundeslaender: [Niedersachsen, Bayern]
  gt:
    min_area_ha: 0.25        # options: 0.1, 0.25, 0.5, 1.0
  export:
    yolo_format: png
  ```

---

## 5. Phase 0: Infrastructure and Baseline (detailed)

### Task 1: Project scaffold and environment
- **Objective:** Reproducible Python 3.12 environment managed by uv, with the folder layout from the blueprint.
- **Guidance:** Set `.python-version` and `requires-python` to 3.12. Add `[[tool.uv.index]]` for PyTorch CUDA 12.4 wheels, then `uv add torch torchvision --index pytorch-cu124`. Add `ultralytics`, `geopandas`, `pyogrio`, `rasterio`, `pystac-client`, `planetary-computer`, `odc-stac`, `albumentations`, `opencv-python-headless`, `hydra-core`, `omegaconf`, `pandas`, `pyarrow`, `scipy`, `matplotlib`. Use `pyogrio` as the geopandas engine instead of `fiona`. Defer TorchGeo to Phase 1. Create `configs/`, `src/data/`, `src/models/`, `src/utils/`, `scripts/`, `tests/`, `experiments/`. Add `data/` and `experiments/` to `.gitignore`. Use ruff and pytest.
- **Tests:** `tests/test_env.py` checks `torch.cuda.is_available()` and that the GPU name contains "2000 Ada". Pytest runs.
- **Demo:** `uv run python main.py` prints the greeting. `uv run pytest` passes. `nvidia-smi` shows the GPU.

### Task 2: Config and experiment folder
- **Objective:** Hydra config and run folder that record everything needed to reproduce a run.
- **Guidance:** Create `configs/phase0_baseline.yaml` with the training defaults and the Section 4 keys. Each run writes `experiments/<exp_id>/config.yaml` (resolved), git commit hash, hardware info, seed, and a hash of `uv.lock`. One shared helper for run folders.
- **Tests:** Config loads. A command-line override changes one value. Run folder contains all required files.
- **Demo:** `uv run python scripts/phase0_baseline.py --help` prints options. A dev run creates `experiments/dev_001/` with a resolved config.

### Task 3: Ground-truth cleaning
- **Objective:** Clean positive polygons and points from V20260203.
- **Guidance:** Print column names and value counts first. Filter to the four positive location classes. Apply configurable quality filters: `geo_accuracy == 1`, `area_related == 1`, `area_accuracy == 1`, minimum area from `gt.min_area_ha`. Print the original value counts and the count after each successive filter. Join points to polygons on `area_id` where possible. Write `data/processed/gmpv_positives.gpkg` and `.parquet`. Build a negative zone: land more than 2 km from any positive.
- **Tests:** Synthetic GeoDataFrame checks each filter, minimum area, join, and 2 km buffer. Output columns checked.
- **Demo:** Script prints per-filter counts and writes both output files.

### Task 4: Spatial splits from VG250
- **Objective:** Assign every positive to a region and a split, with no nearby sites crossing splits.
- **Guidance:** List layers in `DE_VG250.gpkg`. Use the Bundesland layer (`LAN`) and confirm the name field values, including "Niedersachsen" and "Bayern". Assign each positive by point-in-polygon. Phase 0 validation split comes from `split.val_bundeslaender`. Also compute 5-fold contiguous block assignment now, for reuse in Phase 4. Read `nutzungsbedingungen_vg250.pdf` and record its terms for the README.
- **Tests:** Each positive in exactly one split. Same seed gives the same assignment.
- **Demo:** Table of positive counts per split and per Bundesland, and a map saved as PNG.

### Task 5: Sentinel-2 access, one scene
- **Objective:** Read one RGB Sentinel-2 L2A scene over a known solar park from Planetary Computer.
- **Guidance:** `pystac-client` searches `sentinel-2-l2a`. Sign items with `planetary_computer.sign`. Read B04, B03, B02 at 10 m with `odc-stac` in the scene CRS. Check value range and CRS. Cache requests locally.
- **Tests:** Mocked STAC response checks item filter and signing. Network test is skipped when offline.
- **Demo:** PNG of the scene with the ground-truth outline drawn on top.

### Task 6: Cloud-masked composite per tile
- **Objective:** One cloud-free RGB composite per MGRS tile for the configured summer window.
- **Guidance:** Mask with SCL. Keep vegetation, bare soil, water, and unclassified land. Drop cloud, shadow, snow. Median over `composite.start` to `composite.end` for `composite.year`. Save one COG per tile. Fallback to most recent complete summer if the window has no usable scenes.
- **Tests:** Masked pixels are excluded from the median. All-masked pixel stays nodata.
- **Demo:** Preview PNG of one tile with no visible clouds.

### Task 7: Chip generation (pilot area)
- **Objective:** 512 px chips centered on positives with random jitter, plus balanced hard negatives.
- **Guidance:** Chips cover 5.12 km at 10 m. Clip polygons to chip extent and drop fragments under a minimum pixel area. Save master chips as uint8 GeoTIFF. Write `chips_index.parquet` with chip ID, bounding box, CRS, split, and positive flag. Fixed seed. Run on a pilot Bundesland first.
- **Tests:** Shape 512×512×3. Geotransform matches bounding box. Clipped polygons inside chip. Negatives contain no positives and sit more than 2 km away. Index identical across two runs with the same seed.
- **Demo:** Grid of 20 chips with outlines, saved as PNG.

### Task 8: Full-Germany chip build
- **Objective:** Complete chip set for Germany with resume support.
- **Guidance:** Process one MGRS tile at a time. Skip existing tiles and chips. Log progress and disk use. Stop with a clear error if free disk space is under a configured threshold.
- **Tests:** Running twice produces no duplicates. Simulated interruption resumes without rebuilding finished tiles.
- **Demo:** Chip counts per split and total disk use printed.

### Task 9: YOLO-seg dataset export (PNG)
- **Objective:** Export chips and polygons in YOLO segmentation format, one class `gmpv`, PNG images.
- **Guidance:** Each label line: class index then normalized polygon coordinates. Negatives get empty label files. Write `dataset.yaml` with train and val paths. PNG copies are written from the master GeoTIFF chips, and the chip index keeps the georeference.
- **Tests:** Polygon normalization round-trips. Negatives produce empty label files. Every path in `dataset.yaml` exists.
- **Demo:** Script draws label outlines on 10 random chips and saves them.

### Task 10: Evaluation metrics
- **Objective:** Pixel metrics (IoU, Dice, precision, recall) and object metrics (precision, recall, F1 at IoU 0.3 and 0.5, size strata).
- **Guidance:** Convert each predicted mask and ground-truth polygon to a binary mask. Build IoU matrix per chip. Primary result: Hungarian matching (`scipy.optimize.linear_sum_assignment`) at IoU 0.5. Greedy COCO-style matching is a secondary column only. Unmatched predictions are FP, unmatched ground truth is FN. Size strata: small under 1 ha, medium 1 to 5 ha, large over 5 ha.
- **Tests:** Perfect match gives F1 of 1. No overlap gives 0. One prediction covering two objects counts as one match and one FN. Duplicate prediction counts as FP.
- **Demo:** Ground truth scored against itself gives 1.0. Shifted masks give expected numbers, printed as a table.

### Task 11: Training wrapper for YOLO11s-seg
- **Objective:** Train YOLOv11s-seg with blueprint defaults mapped to Ultralytics.
- **Guidance:** `imgsz=512`, batch 6, AdamW, lr 1e-4, weight decay 0.01, cosine schedule, patience 12, up to 80 epochs, AMP. Gradient accumulation through Ultralytics `nbs`. Log VRAM peak per epoch. Save `last.pt`. Resume from `last.pt`. The custom callback in Task 12 writes `best_object_f1.pt` and is the source of truth for "best".
- **Tests:** Config mapping unit test. One-epoch smoke test on 8 chips finishes and writes checkpoints.
- **Demo:** One-epoch pilot run finishes with peak VRAM printed (target under 7 GB).

### Task 12: Per-epoch object-F1 callback and checkpoint choice
- **Objective:** Log object F1, precision, recall each epoch. Keep the checkpoint with the best object F1.
- **Guidance:** Callback runs Task 10 metrics on the validation split after each epoch. Writes one row per epoch to `metrics.csv` and `metrics.json`. Copies the best checkpoint to `best_object_f1.pt`. Ultralytics' internal fitness is not used for reporting.
- **Tests:** One row per epoch. Selected checkpoint has the maximum F1.
- **Demo:** Pilot run writes a metrics table with one row per epoch.

### Task 13: Full Phase 0 baseline and report
- **Objective:** Train the full baseline and check it against F1 of 0.65.
- **Guidance:** Train on the full set. Evaluate `best_object_f1.pt` on the validation split at IoU 0.3 and 0.5, with size strata. Save 30 TP, FP, FN overlays. Test resume by stopping and restarting one run.
- **Tests:** Resume reproduces the same metrics row for the restarted epoch within a small tolerance.
- **Demo:** `experiments/phase0_yolov11s/report.md` with tables, overlays, and pass or fail against 0.65.

### Task 14: End-to-end Phase 0 entry point
- **Objective:** Run the full Phase 0 chain with one command.
- **Guidance:** `scripts/phase0_baseline.py` runs: GT cleaning, splits, chips, export, training, evaluation, report. Each stage is skipped when its output exists. Reproduction steps go in the README.
- **Tests:** Dry-run prints the stage plan without running. Integration test runs the pilot end to end.
- **Demo:** `uv run python scripts/phase0_baseline.py` finishes on the pilot configuration and writes the report.

---

## 6. Phase 1: Architecture Bake-off (outline, detail when started)

- **Task 15: SegFormer-B0 and B1 adapter.** Polygons rasterized to semantic masks. Hugging Face `transformers`. Same metric code. Tests: rasterization area matches polygon area. Demo: one epoch runs, metrics in the same table format.
- **Task 16: U-Net++ adapters (ConvNeXt-Tiny, EfficientNetV2-S).** `segmentation-models-pytorch`. Tests: output shapes. Demo: one epoch per variant.
- **Task 17: Bake-off run (M1 to M6).** Same data, splits, seed, and budget. Record VRAM and throughput. Tests: identical metric columns. Demo: comparison table (CSV and Markdown).

## 7. Phase 2: Input Modality and Temporal (outline)

- **Task 18: Multispectral input path.** Modified first layer for 10 m bands. Tests: 4-channel tensor passes through. Demo: 4-band run on pilot set.
- **Task 19: Indices and Sentinel-1 fusion.** NDVI, custom PV index, Sentinel-1 VV and VH. Tests: index formulas on known values. Demo: one run per input set.
- **Task 20: Temporal composites.** Single-date versus multi-temporal. Tests: date filters. Demo: modality comparison table.

## 8. Phase 3: Label and Scale Sensitivity (outline)

- **Task 21: Minimum-area ablation (0.1, 0.25, 0.5, 1.0 ha).** Tests: filter counts. Demo: table per threshold.
- **Task 22: Weak supervision (points only) and learning curves (10, 25, 50, 100%).** Tests: point-to-label conversion. Demo: learning curve plot.
- **Task 23: Agrivoltaics and floating as separate classes versus merged.** Tests: class mapping. Demo: per-class metrics table.

## 9. Phase 4: Spatial Generalization (outline)

- **Task 24: Leave-one-group-out and 5-fold block CV.** Tests: no fold overlap. Demo: fold metrics table.
- **Task 25: North to South and South to North transfer.** Tests: direction correct. Demo: transfer table.
- **Task 26: National inference and error analysis by Bundesland and size.** Tests: tile stitching without seams. Demo: national prediction map.

## 10. Phase 5: Efficiency and Release (outline)

- **Task 27: Speed benchmarks and ONNX or TensorRT export.** Tests: exported output matches PyTorch within tolerance. Demo: throughput table in km²/min.
- **Task 28: Model card, README, license check, release package.** Tests: links and license check. Demo: release folder passes checklist.

---

## 11. Status

Update this section as tasks finish. Newer sessions start at the first unchecked task.

- [x] Task 1: Project scaffold and environment (done; see session log)
- [ ] Task 2: Config and experiment folder
- [ ] Task 3: Ground-truth cleaning
- [ ] Task 4: Spatial splits from VG250
- [ ] Task 5: Sentinel-2 access, one scene
- [ ] Task 6: Cloud-masked composite per tile
- [ ] Task 7: Chip generation (pilot area)
- [ ] Task 8: Full-Germany chip build
- [ ] Task 9: YOLO-seg dataset export (PNG)
- [ ] Task 10: Evaluation metrics
- [ ] Task 11: Training wrapper for YOLO11s-seg
- [ ] Task 12: Per-epoch object-F1 callback and checkpoint choice
- [ ] Task 13: Full Phase 0 baseline and report
- [ ] Task 14: End-to-end Phase 0 entry point

Phase 0 gate: Tasks 1 to 14 done, and object F1 at IoU 0.5 is at least 0.65. Phase 1 does not start before the gate passes.

### Session log
- Planning complete. Decisions D1 to D16 locked. Plan written to this file. No code changes yet.
- Task 1 done. Python 3.12.13 venv in `.venv`. Torch 2.11.0+cu128 sees the RTX 2000 Ada (8188 MiB). Installed Ultralytics 8.4.215, geopandas 1.2.0, pyogrio, rasterio 1.5.2, odc-stac, pystac-client, planetary-computer, hydra-core, albumentations, scipy, pyarrow, pytest, ruff. `pytest` passes (2 tests), `ruff check` passes, `main.py` runs.
  - Deviation D17: CUDA index is `cu128`, not `cu124`. PyTorch's current Windows wheels for Python 3.12 are 2.9.x and newer with cu126, cu128, or cu130. The index is declared in `pyproject.toml` as `pytorch-cu128`.
  - Deviation D18: Ultralytics requires `opencv-python`, while albumentations requires `opencv-python-headless`. `pyproject.toml` overrides `opencv-python` out, so only the headless build remains. Both packages write to the same `cv2` folder, so do not run `uv sync` with the GUI build present. Reinstall the headless build with `uv sync --reinstall-package opencv-python-headless` if `cv2` goes missing.
  - Not installed yet, to be added when first used: `fiona` (replaced by `pyogrio`), `torchgeo` (Phase 1), `stackstac`, `tyro`, `rich`, `tqdm`, `earthengine-api`, `seaborn`, `plotly`, `wandb`, `jupyter`.
  - Folders created: `configs/`, `src/{data,models,utils}/` with `__init__.py`, `scripts/`, `tests/`, `experiments/`, `notebooks/`. `.gitignore` covers `experiments/`, `*.pt`, `*.onnx`, and cache folders.

## 12. How to continue

1. Read this file and `PROJECT_BLUEPRINT.md`.
2. Find the first unchecked task in Section 11.
3. Re-read that task's section here. Follow its Guidance, Tests, and Demo.
4. Check the decisions in Section 2 before changing any default.
5. After finishing a task, tick its box and add a line to the session log with the date and the demo result.
