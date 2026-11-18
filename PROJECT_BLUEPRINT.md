# MotionCB – Complete Autonomous Ablation Study Blueprint
## (Designed for Claude Code / autonomous agent execution • Full Germany • Open Source • `uv` managed)

**Version:** 1.0  
**Date:** 2026-11-18  
**Hardware target:** Intel i7-13800H (20 threads) + RTX 2000 Ada 8 GB VRAM + 32 GB RAM + Windows  
**Python environment:** managed exclusively with `uv`

---

### 1. Project Goal

Perform a rigorous, fully reproducible ablation study on **detection + segmentation** of ground-mounted solar installations (GMPV) across **all of Germany** using only open satellite imagery (Sentinel-1/2).

**Positive class (locked):**  
All installations that are **not** rooftop or building-mounted:
- Ground-mounted
- Agrivoltaics
- Big parking lot
- Floating-mounted

**Primary metrics (in priority order):**
1. Object-level Precision / Recall / F1 (IoU thresholds 0.3 and 0.5, size-aware matching)
2. Pixel-level IoU and Dice (positive class)
3. Boundary quality (optional but recommended)
4. Inference throughput (km²/min) and model size

Everything must be clean, well-documented, and ready for public release (GitHub + Zenodo).

---

### 2. Environment Setup (must use `uv`)

```bash
# Create and activate project
uv init MotionCB # (ignore if already done)
cd MotionCB # (ignore if already done)
uv venv --python 3.12
# On Windows PowerShell:
.venv\Scripts\activate

# Core dependencies (agent must pin sensible versions)
uv add torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
uv add torchgeo lightning segmentation-models-pytorch ultralytics
uv add rasterio geopandas shapely pyproj fiona
uv add planetary-computer pystac-client odc-stac stackstac
uv add earthengine-api          # GEE credentials will be supplied
uv add albumentations opencv-python-headless
uv add hydra-core omegaconf
uv add pandas polars pyarrow
uv add matplotlib seaborn plotly
uv add wandb                    # optional; prefer CSV+JSON if offline
uv add rich tqdm tyro
uv add jupyter ipykernel        # for optional exploration

# Development / quality
uv add --dev ruff black mypy pytest pre-commit
```

Create `pyproject.toml` and `uv.lock`. All scripts must be runnable via `uv run ...`.

---

### 3. Data Sources

| Source | Role | Access |
|--------|------|--------|
| **V20260203** | Ground truth (points + polygons) | Already provided |
| **VG250** (`DE_VG250.gpkg`) | Administrative boundaries for spatial CV | Already provided |
| **Microsoft Planetary Computer** | Primary Sentinel-1/2 source | No signup required |
| **Google Earth Engine** | Secondary / fallback | Credentials will be provided |
| AWS Earth / open data | Optional fallback | No signup |

**No DOP / aerial orthophotos** are allowed.

---

### 4. Ground Truth Processing (exact rules)

**File:** `src/data/prepare_gt.py`

1. Load `Solar_Energy_V20260203.csv` / `.gpkg` and `Solar_Energy_Polygons_V20260203`.
2. Positive class filter:
   ```python
   POSITIVE_LOCATIONS = {"Ground-mounted", "Agrivoltaics", "Big parking lot", "Floating-mounted"}
   ```
3. Recommended quality filters (make configurable via YAML):
   - Prefer `geo_accuracy == 1`
   - Prefer `area_related == 1` and `area_accuracy == 1`
   - Default minimum area: **0.25 ha** (ablate 0.1 / 0.25 / 0.5 / 1.0 ha later)
4. Join points ↔ polygons via `area_id` where possible.
5. Output clean GeoPackage + GeoParquet:
   - `data/processed/gmpv_positives.gpkg`
   - `data/processed/gmpv_positives.parquet`
6. Create a hard-negative sampling mask (areas > 2 km from any positive).

---

### 5. Spatial Splits (using VG250)

**File:** `src/data/splits.py`

Use `DE_VG250.gpkg` layers (Bundesländer / LAN recommended as primary unit).

**Required split schemes:**
- **Spatial Block CV** (5 folds, geographically contiguous)
- **Leave-one-Bundesland-group-out** (group small states)
- **North vs South** transfer
- Stratified reporting by Bundesland and by size class

Never use purely random tile splits for final reported numbers.

---

### 6. Imagery Pipeline

**Primary backend:** Microsoft Planetary Computer (STAC + odc-stac / stackstac)

**Recommended default product:**
- Sentinel-2 L2A
- Bands: B02, B03, B04, B08 (10 m) + B05, B06, B07, B8A, B11, B12 (20 m → resampled)
- Multi-temporal: seasonal median or annual percentile composites (make configurable)
- Optional: Sentinel-1 GRD (VV, VH) for modality ablation

**Chip generation:**
- Default size: **512 × 512** pixels at 10 m
- Centered on positives with random jitter + balanced hard negatives
- Store as Zarr or COG + index (TorchGeo compatible)
- Fallback sizes: 384 → 256 if VRAM pressure

**File:** `src/data/chips.py` + `src/data/composites.py`

---

### 7. Modern Model Matrix (2026)

#### Tier 1 – Must run (core bake-off)

| ID  | Model                        | Task                  | Notes |
|-----|------------------------------|-----------------------|-------|
| M1  | YOLOv11n-seg                 | Instance + Detection  | Ultra efficient baseline |
| M2  | YOLOv11s-seg                 | Instance + Detection  | Strong accuracy/speed |
| M3  | SegFormer-B0 (MiT-B0)        | Semantic              | Modern transformer, very light |
| M4  | SegFormer-B1                 | Semantic              | Best accuracy/VRAM trade-off |
| M5  | U-Net++ + ConvNeXt-Tiny      | Semantic              | Strong modern CNN |
| M6  | U-Net++ + EfficientNetV2-S   | Semantic              | Alternative strong CNN |

#### Tier 2 – Run if time permits
- RT-DETRv2 (small/medium)
- YOLOv10n/s or latest YOLO
- Mask2Former (tiny backbone only)
- TorchGeo models with Sentinel-2 pretrained weights

**VRAM rules (strict):**
- FP16 / BF16 + gradient accumulation
- Peak VRAM target < 7.0 GB
- Auto-reduce batch size / chip size on OOM
- Default batch size start: 4–8

---

### 8. Phased Experiment Matrix

**Phase 0 – Infrastructure & Strong Baseline** (must succeed before anything else)
- Full GT cleaning + VG250 splits
- Chip generation pipeline working
- One strong baseline (prefer **YOLOv11s-seg** or **SegFormer-B1**)
- Verify metrics, logging, checkpointing, resume

**Phase 1 – Architecture Bake-off**
Run all Tier 1 models under **identical** data, splits, and training budget.  
This is the main “modern architecture comparison” result.

**Phase 2 – Input Modality & Temporal**
Best 1–2 architectures ×:
- S2 RGB only
- S2 10 m bands
- S2 10 m + 20 m
- S2 + indices (NDVI + custom PV index)
- S2 + Sentinel-1
- Single-date vs multi-temporal composites

**Phase 3 – Label & Scale Sensitivity**
- Minimum area thresholds
- Weak supervision (points only)
- Learning curves (10/25/50/100% of positives)
- Agrivoltaics / Floating as separate classes vs merged

**Phase 4 – Spatial Generalization**
- Leave-one-group-out
- North → South and South → North
- Full national inference + error analysis by Bundesland and size

**Phase 5 – Efficiency & Release**
- Speed benchmarks
- ONNX / TensorRT export
- Model card + final public weights
- Distillation (optional)

---

### 9. Training Protocol (defaults)

```yaml
# Example config structure (Hydra)
chip_size: 512
batch_size: 6
accumulate_grad_batches: 4
precision: 16-mixed
max_epochs: 80
early_stopping_patience: 12
optimizer: AdamW
lr: 1e-4
weight_decay: 0.01
scheduler: cosine
augmentation: medium          # albumentations
```

- Always use spatial validation split
- Log every epoch: loss, IoU, Dice, object F1/P/R, LR, VRAM, time
- Save best checkpoint on validation object F1 (or IoU)
- Resume capability mandatory

---

### 10. Evaluation Protocol

**Pixel metrics:** IoU, Dice, Precision, Recall (positive class)

**Object metrics:**
- Extract instances (connected components or model-native)
- Match with Hungarian / greedy at IoU ≥ 0.3 and ≥ 0.5
- Size-stratified (small < 1 ha, medium 1–5 ha, large > 5 ha)
- Report per Bundesland where possible

**Always produce:**
- Quantitative tables (CSV + Markdown)
- 30–50 qualitative examples (TP / FP / FN) with overlays
- Confusion analysis of common failure modes

---

### 11. Project Structure (mandatory)

```
MotionCB/
├── configs/                    # Hydra YAML configs
├── data/
│   ├── raw/                    # V20260203 + VG250
│   ├── processed/
│   └── chips/
├── src/
│   ├── data/
│   ├── models/
│   ├── train.py
│   ├── evaluate.py
│   ├── inference.py
│   └── utils/
├── scripts/                    # phase0.py, phase1.py ...
├── experiments/                # results, logs, checkpoints, plots
├── notebooks/
├── tests/
├── pyproject.toml
├── uv.lock
├── README.md
├── LICENSE                     # recommend Apache-2.0 or MIT
└── MODEL_CARD.md
```

All entry points must work with:
```bash
uv run python scripts/phase0_baseline.py
uv run python src/train.py experiment=phase1_yolov11s
```

---

### 12. Logging & Reproducibility Standard

Every run must write:
- `experiments/<exp_id>/config.yaml` (resolved)
- `experiments/<exp_id>/metrics.csv`
- `experiments/<exp_id>/metrics.json`
- `experiments/<exp_id>/checkpoints/`
- `experiments/<exp_id>/visualizations/`
- Hardware info, git commit, `uv.lock` hash, random seeds

At the end of each phase and at the very end generate a clean Markdown summary report.

---

### 13. Agent Execution Rules

1. Start **only** with Phase 0. Do not proceed until baseline is verified and metrics look reasonable.
2. Prefer Planetary Computer. Fall back to GEE only when necessary.
3. Never exceed ~7 GB VRAM peak. Implement automatic fallback.
4. Make every important choice configurable via Hydra YAML.
5. Implement graceful resume for all long training runs.
6. After every major experiment write a short human-readable summary of findings.
7. Keep intermediate storage under control.
8. Code must be clean, typed where helpful, and fully documented for public release.
9. Use `uv` for **all** environment and dependency management. No `pip install` outside `uv`.

---

### 14. Final Deliverables (success criteria)

- Complete runnable repository
- All Phase 0–4 results tables
- Best model weights + config
- Full national prediction example (or large regional)
- Clear README with exact reproduction steps
- Model card
- Ready for open-source publication

---
