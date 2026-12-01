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

## 6. Phase 1: Architecture Bake-off

Started 2026-11-20, after the Phase 0 gate passed (object F1 at IoU 0.5 = 0.666). Closed 2026-11-21.

### Decisions (accepted 2026-11-20)

- **O1 Test split.** Validation: Niedersachsen and Bayern (checkpoint choice). Test: Baden-Württemberg (612 positive polygons) and Sachsen-Anhalt (839), held out from training. The bake-off table reports the test split only. Config: `configs/phase1_bakeoff.yaml`.
- **O2 Model list.** M1 YOLO11s-seg (Phase 0 reference, retrained on the Phase 1 split), M2 SegFormer-B0, M3 SegFormer-B1, M4 U-Net++ ConvNeXt-Tiny, M5 U-Net++ EfficientNetV2-S, M6 YOLO11m-seg.
- **O3 Semantic output to instances.** Sigmoid threshold 0.5, connected components (8-connectivity), fragments under `chips.min_fragment_px` pixels dropped. Same object metrics as Phase 0.
- **O4 Training budget.** 80-epoch cap, AdamW, batch 6 with gradient accumulation to nbs 24, AMP, cosine learning rate, and early stopping on object F1 (patience 12) for all six models. Phase 0 used Ultralytics' own fitness for early stopping, so the two budgets are not identical. The report states this.

### Tasks

- **Task 15: SegFormer-B0 and B1 adapter.** Done (2026-11-21). `src/models/adapters.py` (common interface, output at input size), `src/data/semantic_masks.py` (polygon to mask), and `src/models/semantic_train.py` (BCE plus Dice loss, AdamW, cosine schedule, AMP, object-F1 early stopping). Tests: rasterized area within 3% of polygon area. One-epoch smoke test passed.
- **Task 16: U-Net++ adapters (ConvNeXt-Tiny, EfficientNetV2-S).** Done (2026-11-21). Same adapter file and training loop. Tests: output shape for all four architectures. One-epoch smoke test passed for both variants.
- **Task 17: Bake-off run (M1 to M6).** Done (2026-11-21). Same data, splits, seed, and budget for every model. Results below. Throughput and VRAM come from the controlled benchmark (`scripts/phase1_benchmark.py`, `experiments/phase1_bakeoff/benchmark.md`), not from the bake-off logs.

### Phase 1 results (closed 2026-11-21)

Test split: Baden-Württemberg and Sachsen-Anhalt (2,786 chips). Checkpoint chosen on validation object F1 at IoU 0.5. Hungarian matching unless noted. Object metrics as in Phase 0. One training run per model.

| Model | Val F1@0.5 | Test P@0.5 | Test R@0.5 | Test F1@0.5 | Test F1@0.3 | Test F1 greedy@0.5 | Test pixel IoU | Train img/s | Peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|
| M6 yolo11m_seg | 0.673 | 0.589 | 0.578 | **0.583** | 0.663 | 0.584 | 0.697 | 50.2 | 2.56 |
| M1 yolo11s_seg | 0.656 | 0.607 | 0.553 | 0.579 | 0.659 | 0.579 | 0.678 | 92.0 | 1.32 |
| M5 unetpp_efficientnetv2_s | 0.472 | 0.562 | 0.295 | 0.387 | 0.492 | 0.387 | 0.684 | 26.8 | 4.22 |
| M4 unetpp_convnext_tiny | 0.478 | 0.525 | 0.283 | 0.368 | 0.476 | 0.368 | 0.706 | 22.1 | 3.60 |
| M3 segformer_b1 | 0.432 | 0.556 | 0.245 | 0.340 | 0.457 | 0.340 | 0.720 | 45.8 | 2.50 |
| M2 segformer_b0 | 0.413 | 0.547 | 0.232 | 0.326 | 0.439 | 0.326 | 0.661 | 57.1 | 1.74 |

Findings:
- YOLO models lead on object F1. M6 and M1 are 0.004 apart on test, with one run each. The validation gap (0.017) mostly disappeared on test, so neither model is clearly better.
- SegFormer and U-Net++ have pixel IoU of 0.66 to 0.72, which is close to or above YOLO. Their object recall is 0.23 to 0.30. Correction (T1.1 and T1.2): the Phase 1 wording above said this gap comes from the instance step, not from the masks. That is wrong. With perfect ground-truth masks, the connected-component step reaches test F1@0.5 0.593 (recall 0.448). The semantic models reach 0.33 to 0.39 (0.39 for U-Net++ after the T1.2 tuning). Most of their gap is therefore mask quality on small and medium sites. Pixel IoU is dominated by large sites, so it hides that. The instance step still limits every model: its ceiling (0.593) is close to YOLO's score (0.58), which shows how many ground-truth sites touch each other.
- Throughput: the benchmark times training steps only. The bake-off's semantic-model throughput agrees with it to within 10%. The bake-off's YOLO throughput included Ultralytics validation, so it is not used.
- Peak VRAM from the bake-off (2.9 to 5.2 GB) included validation and prediction. The benchmark value is the training peak.

Caveats:
- One training run per model. No confidence intervals, so differences under about 0.01 F1 are not meaningful.
- Phase 0's checkpoint was also chosen on its validation split, so the Phase 0 score of 0.666 is optimistic. Phase 1's test split is held out.
- Epochs run and best epoch: M1 41 and 29, M6 41 and 28, M2 26 and 14, M3 38 and 26, M4 20 and 8, M5 21 and 9. Early stopping (patience 12 on object F1) ended each run.

## 7. Phase 2: Input Modality and Temporal (outline)

- **Task 18: Multispectral input path.** Input: B02, B03, B04, B08 (10 m). Modified first layer for 4 channels. The B08 composite is built in `data/composites_b08/` with the same scenes and cloud threshold as the RGB composites (`composite.bands=[B08]`). Tests: 4-channel tensor passes through. Demo: 4-band run on pilot set.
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
- [x] Task 2: Config and experiment folder
- [x] Task 3: Ground-truth cleaning
- [x] Task 4: Spatial splits from VG250
- [x] Task 5: Sentinel-2 access, one scene
- [x] Task 6: Cloud-masked composite per tile (done: 69 of 69 tiles on disk, Option A: cloud < 30%)
- [x] Task 7: Chip generation (pilot 31UGQ done; full Germany build not started)
- [x] Task 8: Full-Germany chip build (18,251 chips, 69 tiles)
- [x] Task 9: YOLO-seg dataset export (PNG)
- [x] Task 10: Evaluation metrics
- [x] Task 11: Training wrapper for YOLO11s-seg
- [x] Task 12: Per-epoch object-F1 callback and checkpoint choice
- [x] Task 13: Full Phase 0 baseline and report (object F1 at IoU 0.5 = 0.666, gate passed)
- [x] Task 14: End-to-end Phase 0 entry point

Phase 0 gate: Tasks 1 to 14 done, and object F1 at IoU 0.5 is at least 0.65. Phase 1 does not start before the gate passes.

### Session log
- Planning complete. Decisions D1 to D16 locked. Plan written to this file. No code changes yet.
- Task 1 done. Python 3.12.13 venv in `.venv`. Torch 2.11.0+cu128 sees the RTX 2000 Ada (8188 MiB). Installed Ultralytics 8.4.215, geopandas 1.2.0, pyogrio, rasterio 1.5.2, odc-stac, pystac-client, planetary-computer, hydra-core, albumentations, scipy, pyarrow, pytest, ruff. `pytest` passes (2 tests), `ruff check` passes, `main.py` runs.
  - Deviation D17: CUDA index is `cu128`, not `cu124`. PyTorch's current Windows wheels for Python 3.12 are 2.9.x and newer with cu126, cu128, or cu130. The index is declared in `pyproject.toml` as `pytorch-cu128`.
  - Deviation D18: Ultralytics requires `opencv-python`, while albumentations requires `opencv-python-headless`. `pyproject.toml` overrides `opencv-python` out, so only the headless build remains. Both packages write to the same `cv2` folder, so do not run `uv sync` with the GUI build present. Reinstall the headless build with `uv sync --reinstall-package opencv-python-headless` if `cv2` goes missing.
  - Not installed yet, to be added when first used: `fiona` (replaced by `pyogrio`), `torchgeo` (Phase 1), `stackstac`, `tyro`, `rich`, `tqdm`, `earthengine-api`, `seaborn`, `plotly`, `wandb`, `jupyter`.
  - Folders created: `configs/`, `src/{data,models,utils}/` with `__init__.py`, `scripts/`, `tests/`, `experiments/`, `notebooks/`. `.gitignore` covers `experiments/`, `*.pt`, `*.onnx`, and cache folders.
- Task 2 done. `configs/phase0_baseline.yaml` holds all Phase 0 settings. `src/utils/run.py` writes `config.yaml` and `metadata.json` (git commit, uv.lock hash, hardware, seed). Run with `uv run python scripts/phase0_baseline.py exp_id=dev_001`. Tests: 5 pass.
  - Git commit shows `unknown` because the repo has no commits yet.
- Task 3 done. `src/data/prepare_gt.py`. Ground truth: points and polygons are EPSG:4326. The polygon `area_size` is in hectares and matches geometry areas in EPSG:3035. Every point is in a positive class, so the location filter removes nothing. There is no rooftop class in this file. Rooftop PV is unlabelled, so rooftop-heavy areas may produce false positives in evaluation. Report this as a caveat.
  - Output: 9,133 polygons after filters (from 10,984), 12,493 points. Files in `data/processed/`: `gmpv_positives.gpkg` (layers `polygons`, `points`), `gmpv_positives.parquet`, `negative_zone.gpkg` (277,824 km2), `gt_filter_report.csv`. All in EPSG:3035.
  - Germany outline comes from `vg250_sta` with `GF == 4` (land). Other `GF` values are sea and water, and including them made the zone wrong (381,629 km2 instead of 357,185 km2).
  - 8 polygons have points with conflicting locations. The most frequent location is used.
  - Tests: 7 pass.
- Task 4 done. `src/data/splits.py`. Bundesland names come from `vg250_lan`, `GF == 4` (16 states). Each polygon uses its representative point. Border points go to the alphabetically first state. 5 polygons lie outside every state and go to the nearest state.
  - Phase 0 split: validation 3,821 polygons (Bayern 3,378, Niedersachsen 443), training 5,312. Bayern is 88% of validation.
  - Block folds: k-means in km on representative points, k=5. Clusters are compact but not guaranteed contiguous.
  - Outputs: `data/processed/gmpv_splits.parquet`, `split_summary.csv`, `split_map.png`.
  - Tests: 4 pass.
- Task 5 done. `src/data/stac.py`. Reflectance offset -1000 applies for processing baseline 04.00 and later. Preview at `data/processed/previews/scene_check.png` was checked by eye: the ground-truth outlines sit on the solar park fields.
  - Network test is skipped unless `RUN_NETWORK_TESTS=1`.
- Task 6 code and checks done. `src/data/composites.py`.
  - Tiles are processed in 2048 px blocks. Tile search filters on `s2:mgrs_tile`, which is much faster than a bounding-box search.
  - Timing on T32UQV with 8 scenes (cloud < 30%): about 30 s per block, so about 18 min per tile (36 blocks). Output is about 15 MB per block, so about 0.5 GB per tile.
  - Quality check: the composite is cloud-free and shows clean field, forest, and road detail. Preview at `data/composites/previews_32UQV_topleft.png`.
  - Full Germany touches 96 tiles with cloud < 30%, so about 29 h of compute and about 50 GB on disk. Waiting on the user to choose the scene budget (cloud threshold) and run schedule.
  - Tests: 7 pass.
- Environment fixes needed in every shell that runs network or raster code. These are machine-level variables pointing at a PostgreSQL install:
  - `CURL_CA_BUNDLE` points to a missing file. This breaks Planetary Computer requests.
  - `PROJ_LIB` and `GDAL_DATA` point to PostgreSQL's PROJ and GDAL data. This breaks rasterio writes (missing `proj.db`).
  - Clear them for the session with `Remove-Item Env:CURL_CA_BUNDLE, Env:PROJ_LIB, Env:GDAL_DATA`. Do not change the machine's global settings without asking. Document this in the README.
- Task 6 running (Option A approved by the user). Full run started as a background process, which writes `data/composites/<tile>_2024_summer.tif`. Each tile takes about 23 min.
  - Restart the build: `Start-Process uv -ArgumentList 'run','python','-m','src.data.composites'` with stdout and stderr logged to `data/composites/`. Finished tiles are skipped. Failed tiles are logged in `build_log.csv` and retried on the next run.
  - First run failure: tile 31UFS has two scenes at the same acquisition time. Odc merges them and the offsets break. Fixed by keeping one scene per timestamp (newer processing baseline, then less cloud). Test added.
  - Selected tiles: 69 (1 km2 overlap with the land outline). 65 of 69 contain positives. 31UFS, 31UFT, 31UFU, and 31UFV contain none.
- Task 7 code written in `src/data/chips.py`, with 6 synthetic-grid tests passing.
  - Chips are built one tile at a time. Positive chips are 512 px, centred on each polygon's representative point, with ±128 px jitter. Negatives are fully inside the 2 km negative zone and get a split by Bundesland.
  - Stretch: fixed 0.20 reflectance maps to 255. The 99th percentile of red in the pilot composite is 0.198.
  - Leakage control: train chips that overlap any val chip window are dropped at merge time (`finalize_index`). This needs the merge step, which is part of Task 8.
  - Pilot must use a tile with positives. 31UFS has none. The next positive tile in the build order is 31UGQ (95 positives).
- Task 6 closed (checked 2026-11-19). 69 of 69 selected tiles are on disk. The selection was recomputed with the same STAC query and matches the files exactly. No `.part.tif` files remain. Every file is 10980 x 10980, uint16, 3 bands, nodata 0. `build_log.csv` has 67 rows. 31UFS and 31UFT have no rows, but their files are complete.
  - Correction: 31UFU and 31UFV are not in the selected list. The earlier note that they were selected was wrong.
- Task 7 pilot done on 31UGQ (Saarland and Rheinland-Pfalz, all train split, so the pilot has no validation chips). 95 positive and 95 negative chips. Checks pass: shape, dtype, geotransform, labels inside chips, negatives at least 2.1 km from any positive, identical index on rerun with seed 42. Preview: `data/chips/previews/pilot_31UGQ_grid.png`. Full Germany chip build (Task 8) was approved and run; see the next entry.
- Task 8 done (2026-11-19). Full build: 69 tiles, 18,251 chips (9,130 positive, 9,121 negative), 12.15 GB of chip GeoTIFFs. After the leakage check, 18,029 chips are kept. Master index `data/chips/chips_index.parquet`, labels `data/chips/chip_labels.parquet` (EPSG:3035).
  - Bug found and fixed: MGRS footprints overlap by about 5 km, so one polygon near a tile edge got a positive chip in each tile. The first build had 13,577 positive chips for 9,130 polygons. Each polygon now has one owner tile (nearest footprint centre among footprints that contain it). Only the owner tile anchors the chip. Labels still come from all positives. The old output was deleted during cleanup (2026-11-19).
  - Added `chips.min_free_gb: 20`. The build stops before a tile when free space on the chips drive is below this. Each tile failure is logged to `data/chips/build_log.csv` and does not stop the run.
  - Tile 33UVP has a 512 px negative zone with room for only 9 windows. It gets 9 negatives, not 22. The positive count is unchanged.
  - Tiles 31UFS, 31UFT, 32UMG, and 33UWS have no positives. They have empty indexes and are skipped on resume. Tile 33TUN has 4 positives in its footprint, but its owner tiles are neighbours, so it gets no chips. Negatives are only sampled in tiles that own a positive. Tile 33TUN's 1,199 km² of negative zone is therefore unused. Left as is, by user decision.
  - Three positive polygons lie outside every composite footprint, so they have no chip.
  - Rerun: all 69 tiles are skipped, and the totals match the first run. Tests: 37 pass, 1 skipped (network).
  - Not done: a deliberate interruption test. Resume is by index file, so an interrupted tile is rebuilt on the next run.
- Phase 0 complete (2026-11-19 to 2026-11-20).
  - Task 9: PNG export of 18,029 kept chips (train 10,488, val 7,541). Label files are in chip pixels, normalized. Output in `data/yolo/`.
  - Task 10: `src/utils/metrics.py`. Hungarian matching is primary and greedy is secondary. Pixel metrics are chip-level unions.
  - Task 11: `src/models/yolo_train.py`. YOLO11s-seg with the Phase 0 settings. `nbs=24` with batch 6 gives 4 gradient steps.
  - Task 12: per-epoch callback scores `last.pt` on validation. It writes one row per epoch to `metrics.csv` and copies the best checkpoint to `checkpoints/best_object_f1.pt`.
  - Bug found and fixed during training: passing all 7,541 val paths to `predict` at once ran out of GPU memory. Predictions now go in chunks of 64. The first training attempt was restarted from scratch.
  - Task 13: run `phase0_yolov11s`. Stopped by Ultralytics early stopping (patience 12 on its own fitness) after epoch 44. Best checkpoint is epoch 41, object F1 at IoU 0.5 = 0.6656. Report at `experiments/phase0_yolov11s/report.md`. Gate passed.
  - Resume test (on the 12-chip smoke set): run stopped after epoch 2's checkpoint. Resume continued correctly. Epoch 2's metrics row was missing, so the resume path now scores the checkpoint's epoch when its row is absent. Epoch 3 losses differ between straight and resumed runs (2.48 vs 5.48) because the augmentation random state is not saved. Epochs 1 and 2 matched exactly.
  - Resume bug fixed: a finished checkpoint stores `epoch = -1`, which the helper read as epoch 0. Finished checkpoints are now skipped.
  - Task 14: `scripts/phase0_baseline.py` runs each stage in order and skips a stage whose output exists. `--dry-run` prints the plan. The end-to-end run was checked on the existing outputs. A full from-scratch run was not repeated.
  - Known caveats are listed in `README.md`. The checkpoint was chosen on the same validation split it is reported on, so 0.666 is optimistic.
  - Tests: 61 pass, 1 skipped (network).
- Phase 1 started (2026-11-20). Added `transformers`, `segmentation-models-pytorch`, and `timm` with `uv add`. Phase 0 committed first (commit 19a8aba).
  - Test split implemented (`split.test_bundeslaender`, Phase 1 config only). Positive chips follow their labels, negative chips their Bundesland. Leakage check covers test over val over train. Chip index re-split in place with `chips.resplit_tiles`. Chip GeoTIFFs unchanged. Counts: train 7,631, val 7,409, test 2,786 chips (YOLO export in `data/yolo_p1`).
  - Phase 0 stays reproducible: its config has an empty test list. Running `phase1_bakeoff.yaml` rewrote `data/processed/gmpv_splits.parquet` and the chip index split columns.
  - Adapters: fixed the timm U-Net++ encoders. `encoder_weights=True` loads the pretrained weights. The earlier value `"imagenet"` only gave a warning and random weights.
  - Semantic training loop (`src/models/semantic_train.py`): BCE plus Dice, AdamW, cosine schedule, AMP, gradient accumulation to nbs 24, object-F1 early stopping (patience 12). YOLO models use the same early-stop rule when `eval.early_stop_patience` is set.
  - One-epoch smoke test for all six models (separate folder, deleted afterwards). Peak VRAM under 6 GB for every model. Full bake-off started: `scripts/phase1_bakeoff.py`, log `data/p1_bakeoff.log`.
  - Bake-off progress (2026-11-20): M1 YOLO11s-seg early stopped after epoch 41 (best epoch 29, object F1 0.656 on validation). M2 SegFormer-B0 early stopped after epoch 26 (best 0.413). M3 running.
  - Found and fixed during the run: (a) Ultralytics calls the epoch hook again after early stopping, which wrote a duplicate last row (also explains the Phase 0 epoch 44 row). The callback now skips a call when last.pt is unchanged. (b) The "already trained" check treated any best checkpoint as finished. A model is now finished only when `DONE` exists, written after training returns. (c) GPU was idle during each epoch's CPU scoring. Scoring now rasterizes each chip once and reuses its IoU matrix, and instance tracing works inside each component's bounding box. GPU mean use went from about 50% to 62%, with training at 80 to 99%.
  - Finding: SegFormer-B0 pixel IoU (0.61) is close to YOLO's (0.65), but object recall is 0.30 against 0.61. The gap is in the instance step (touching installations merge into one component), not in the masks. Correction: this Phase 0 reading was repeated in Phase 1 and is wrong for the masks. See the Phase 1 findings above.
  - Throughput in the table is not like-for-like yet. Ultralytics' epoch time includes its own validation, and the semantic models time only training. A controlled speed benchmark is needed before comparing throughput.
- Open decision (blocking the full Task 6 run): scene budget and schedule.
  - Option A: cloud < 30%, about 8 scenes per tile, about 29 h total, best coverage.
  - Option B: cloud < 15%, about 4 to 5 scenes per tile, about 15 h, more gaps in cloudy areas, which need a fallback.
  - Option C: run in the background overnight with resume at tile level.
- Plan wording: `IMPLEMENTATION_PLAN.md` still refers to a "tile composite COG" and does not mention blockwise processing. Update that wording when the run is approved.

## 12. How to continue

1. Read this file and `PROJECT_BLUEPRINT.md`.
2. Find the first unchecked task in Section 11.
3. Re-read that task's section here. Follow its Guidance, Tests, and Demo.
4. Check the decisions in Section 2 before changing any default.
5. After finishing a task, tick its box and add a line to the session log with the date and the demo result.


### Session update: Task 6 full run (composites)
- Full run uses Option A (cloud < 30%, 69 tiles selected, 65 of them contain positives). It runs in the background and writes `data/composites/<tile>_2024_summer.tif`.
- Errors found and fixed during the run:
  - HTTP 403 after about 45 min: the scene list was fetched once and its signed URLs expired. Each tile now fetches its own scene list in its own worker process.
  - `CURL_CA_BUNDLE` pointed to a missing file, so a relaunched build failed at start. Launch with `Remove-Item Env:CURL_CA_BUNDLE, Env:PROJ_LIB, Env:GDAL_DATA` in the same command.
  - Transient "Read failed" errors with 64 parallel reads. GDAL retries are set (6 retries, 3 s delay), and each block load retries 4 times with backoff.
- Throughput: about 0.2 tiles/min with 4 or 8 tile workers. Blob storage bandwidth is the limit, not CPU. Expect about 5 h for the remaining tiles.
- Block compositing uses a sort-based median: 2.8x faster than nanmedian, same results, tests pass.
- Check: finished tiles have 100% valid pixels, except 32TLT (99.3%) and 32TQT (97.7%), where the swath ends.
- Restart after any failure: run `uv run python -m src.data.composites` with the env vars cleared. Finished tiles are skipped and failed tiles are retried. Log: `data/composites/build_log.csv`.
- Task 7 chips are still waiting for a finished positive tile to pilot on (31UGQ is finished).
- Phase 2 prep (2026-11-20). Phase 1 bake-off: M1 to M5 done, M6 yolo11m-seg running (epoch 5, object F1 0.645 on validation).
  - Pretrained weights for all six models are already in the Hugging Face and timm caches, so Phase 1 needs no more downloads.
  - Started the B08 (10 m NIR) composite build for the same 69 tiles, with the same scene selection (cloud below 30%) and SCL mask. Output: `data/composites_b08/`, one band, about 180 MB per tile. Command: `uv run python -m src.data.composites composite.bands=[B08] paths.composites=data/composites_b08`, tile_workers 4. Progress: `data/composites_b08/build_log.csv`. Expect about 4 to 5 h for 69 tiles.
  - `composite.bands` is now used by the code. The default (B04, B03, B02) gives the same output as before. Test added (single band equals the matching RGB band). Tests pass.
  - Check on tiles 31UFS and 31UGR: same transform and CRS as the RGB composites. NIR median reflectance 0.33 against red 0.04 to 0.05. NIR and red are negatively correlated (-0.2 to -0.3), as expected.
  - Not started: Sentinel-1 (Task 19). It needs a decision on orbit direction, polarization, date window, and how to resample the UTM-native RTC product to the MGRS grid.
  - Committed with the Phase 1 close-out: `src/data/composites.py` and `tests/test_composites.py` (band option), `scripts/phase1_benchmark.py`, and this plan.
- Phase 1 closed (2026-11-21).
  - M6 (yolo11m-seg) finished at epoch 41 (best epoch 28, validation object F1 0.673). The bake-off and its test scoring finished with all six rows, and no errors in the logs.
  - Controlled throughput benchmark written to `experiments/phase1_bakeoff/benchmark.md`. It times training steps only, same batch, AMP, accumulation, and workers for every model. Tests: 76 pass, 1 skipped (network). Ruff clean.
  - Test-split results and findings are in the "Phase 1 results" section above. Object F1@0.5 on test: M6 0.583, M1 0.579, M5 0.387, M4 0.368, M3 0.340, M2 0.326.
  - Experiments output lives in `experiments/`, which git ignores. The numbers above are the record.

## Status 2026-11-30 (runbook R4 and R5)

Tasks in the release stage are finished: model card, licence, citation metadata, third-party notes, checksums, README,
audit script, and the tag v1.0.0. The results and their status are in docs/RESULTS.md.

Cut or not done (stated in the final report): min area 0.1 ha (needs a chip rebuild), RGB+NIR as four YOLO channels (T2.3),
semantic RGB vs RGB+NIR (T2.4), separate-class training, in-domain baseline for the N/S transfer, seed repeats except the RGB
baseline, Sentinel-1, multi-temporal composites, 20 m bands, TensorRT, distillation, and Tier-2 models.
