# MotionCB

Detection and segmentation of ground-mounted solar installations in Germany, using open Sentinel-2 imagery
(RGB, 10 m) and the V20260203 solar ground truth.

Status: Phases 0 and 1 are complete. Phase 2 (input modality) is done for RGB and NRG, and Phases 3 and 4 are queued.
See `IMPLEMENTATION_PLAN.md` for decisions and task status, and `docs/RESULTS.md` for numbers.

## Phase 0 result

YOLO11s-seg, trained on the Phase 0 split (training: all Bundesländer except Niedersachsen and Bayern;
validation: Niedersachsen and Bayern). Checkpoint selected by object F1 on validation (epoch 41 of 44).

| Metric (validation, 7,541 chips) | IoU 0.3 | IoU 0.5 |
|---|---|---|
| Object F1, Hungarian matching | 0.727 | 0.666 |

Gate from the plan: object F1 at IoU 0.5 of at least 0.65. Result: pass.

Full tables, size strata, and overlays: `experiments/phase0_yolov11s/report.md`.

Caveat: the checkpoint was chosen on the same validation split it is reported on, so 0.666 is optimistic.
A separate held-out split is needed for an unbiased number.

## Correction to the Phase 1 findings

The Phase 1 plan said that the semantic models' low object recall (0.23 to 0.30) comes from the instance step, not from
the masks. Task T1.1 refutes this. With perfect ground-truth masks, the connected-component step reaches test F1@0.5 of
0.593. The semantic models score 0.33 to 0.39 (0.39 after the T1.2 tuning). So most of their gap is mask quality on
small and medium sites, not instance merging. Pixel IoU is dominated by large sites. The component ceiling (0.593) is
close to the YOLO score (0.58), which shows how many ground-truth sites touch each other. Details: `docs/RESULTS.md`.

## Setup

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), an NVIDIA GPU with a CUDA build of PyTorch
(this project used CUDA 12.8 wheels, see `pyproject.toml`).

```powershell
uv sync
uv run pytest
```

Use `uv` for every Python command. Do not use `pip install` in this environment.

### Environment note (Windows, this machine)

Machine-level variables from a PostgreSQL install break network and raster code:

- `CURL_CA_BUNDLE` points to a missing file, which breaks Planetary Computer requests.
- `PROJ_LIB` and `GDAL_DATA` point to PostgreSQL's PROJ and GDAL data, which breaks rasterio writes.

Clear them in each PowerShell session before running the pipeline:

```powershell
Remove-Item Env:CURL_CA_BUNDLE, Env:PROJ_LIB, Env:GDAL_DATA -ErrorAction SilentlyContinue
```

The machine settings are unchanged. Remove the variables from the system only if they are not needed elsewhere.

## Data

Place the inputs under `data/raw/`:

- `data/raw/V20260203/gpkg/Solar_Energy_V20260203.gpkg` and `Solar_Energy_Polygons_V20260203.gpkg`
- `data/raw/bkg_vg250/vg250_ebenen_0101/DE_VG250.gpkg` (BKG VG250)

Sentinel-2 L2A scenes come from Microsoft Planetary Computer and need no account.

Credits and licences:

- Ground truth: V20260203, licence dl-de/by-2-0, by Manske and UFZ. Cite the authors in any use.
- Administrative boundaries: BKG VG250, under the BKG terms of use (`nutzungsbedingungen_vg250.pdf`).
- Imagery: Copernicus Sentinel-2 data via Microsoft Planetary Computer.

Code licence: AGPL-3.0, because Ultralytics is AGPL-3.0 (decision D12).

## Derived data

- `data/chips/chips_index.parquet`: one row per chip, 18,251 rows, of which 17,826 are kept (`keep == True`).
  `keep == False` marks a train chip whose window overlaps a validation or test window.
- `data/chips_b08/<tile>/<chip_id>.tif`: near-infrared (B08) chips for the 17,826 kept chips. Single band, uint8,
  512 x 512, same grid as the RGB chip. Regenerate with:
  `uv run python -m src.data.chips_b08 build --out data/chips_b08 --stretch 0.55`.
  The stretch is the 99th percentile of B08 reflectance over 500 sampled chips (0.531), rounded to 0.05.
  An earlier set used 0.50. The replaced set is kept only in the local backup.
- `data/processed/exp_assignments.csv`: `fold` and `half` for each kept chip.
  - `fold`: the `block_fold` of the nearest positive polygon anchor. A positive chip takes its own polygon.
  - `half`: N if the chip latitude is above the median chip latitude (50.4535), otherwise S.
  - Checked by `scripts/check_exp_assignments.py`. Numbers are in `experiments/summary/data_checks.md`.

## Pipeline

The end-to-end entry point runs each stage in order and skips a stage whose output exists:

```powershell
uv run python scripts/phase0_baseline.py --dry-run          # print the stage plan
uv run python scripts/phase0_baseline.py exp_id=phase0_yolov11s
```

Stages: `gt` (ground truth), `splits` (VG250 split), `composites` (Sentinel-2 summer composites per tile),
`chips` (512 px chips and master index), `export` (YOLO-seg dataset, PNG images), `train`, `report`.

Settings live in `configs/phase0_baseline.yaml`. Override any value on the command line, for example
`gt.min_area_ha=0.5`. Each run writes `experiments/<exp_id>/config.yaml`, `metadata.json`, and the
checkpoints, `metrics.csv` (one row per epoch), and `report.md`.

Training runs on the GPU in the background. Redirect its output to a log file.

## Known limitations

- The ground truth has no rooftop class. Rooftop PV is unlabelled, so rooftop-heavy areas can show
  false positives that are real panels.
- Negative chips are sampled only from tiles that own a positive polygon. Tile 33TUN has 1,199 km² of
  negative zone and receives no negatives.
- Three positive polygons lie outside all composite footprints and have no chip.
- Resuming an interrupted run restores the model and optimizer, but not the augmentation random state.
  The resumed epoch is therefore equivalent, not bit-identical.
- Epoch 44 of `phase0_yolov11s` is a duplicate of epoch 43 on every metric. It was logged by the final
  evaluation after early stopping. It does not affect the selected checkpoint (epoch 41).
- Validation is 88% Bayern, so the result describes that region most.

## Known issues and fixes

| Issue | Status | Fix or workaround |
|---|---|---|
| Earlier runs rewrote master files in place: `data/processed/gmpv_splits.parquet` (via `splits.run`), `data/chips/chips_index.parquet` and `chip_labels.parquet` (via `chips.resplit_tiles`), and `data/yolo_p1/`. | Phase 1 files are preserved in the backup (`C:\Users\shaik53\motioncb_backup`, manifest checked). | Experiments use their own split tables and dataset folders. Do not call `splits.run` or `resplit_tiles` again. |
| The generators for `data/chips_b08/` and `data/processed/exp_assignments.csv` were missing from the repo. | Fixed in T0.3. | `src/data/chips_b08.py` regenerates the B08 chips. `exp_assignments.csv` passed its checks and is kept (`scripts/check_exp_assignments.py`). |
| Phase 0 checkpoint is chosen on the validation split it is reported on. | Known. | Phase 2 onward chooses checkpoints on validation and reports on test. |
| Running `configs/phase1_bakeoff.yaml` with the split or chip stages rewrites the split table and the chip index split columns. | Known (noted in the config header). | Run only the train and eval stages of that config, or use the Phase 2 onward per-experiment split tables. |
