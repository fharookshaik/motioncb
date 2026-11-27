# MotionCB – Autonomous Finish Runbook (Phase 1.5 to release)

Audience: the local coding agent (claude-haiku-5.5 on kiro-cli). Place this file in the repo root.
Read order at every session start: this file, then `STATE.md`, then (only if needed) `IMPLEMENTATION_PLAN.md`.
Where this runbook and `IMPLEMENTATION_PLAN.md` / `PROJECT_BLUEPRINT.md` differ, **this runbook wins**.

Goal: finish the project end to end with no human input: remaining ablations, national inference, efficiency
numbers, and a release-ready repository. The human is tired and wants this DONE, not perfect.
Every decision you might need is already made below. Do not ask questions. Apply the rule, log it, continue.

---

## 0. Operating rules (read twice)

### 0.1 When you may stop and wait for the human (only these four)
- S1. Free disk space < 15 GB after the allowed deletions in 0.5.
- S2. Something needs a login, credential, or payment (GitHub push, Zenodo). Prepare everything, then stop at that step.
- S3. GPU or driver is unusable after 3 retries (retry = wait 5 min, `nvidia-smi`, restart the job).
- S4. The canary gate (T0.5) fails twice even after the fallback protocol. Write a diagnosis into `STATE.md`.

Everything else: choose by the rules, record the choice in the Decision log in `STATE.md`, move on.
A failed gate means "use the fallback listed for that gate", not "ask".

### 0.2 Session hygiene (you have a small context window)
- Start every session by reading `STATE.md`. Continue at the first task that is not `[x]` and not `[!]`.
- After every task: update `STATE.md` (status, one-line result, date), run `uv run pytest -q` and `uv run ruff check .`,
  then `git add` only code, configs, docs, tests. Commit locally with message `T<id>: <what>`.
- Never `git push`, never rewrite history, never `git add data/ experiments/ backup/ *.pt *.onnx`.
- Never paste big logs into the conversation. Use `Get-Content <log> -Tail 30`.
- Long jobs always run detached (0.3). A command that takes more than ~5 minutes must never run in the foreground.

### 0.3 Environment (Windows, PowerShell; translate if your shell differs)
Run this at the start of every shell, and put the same lines at the top of any launcher script:
```powershell
Remove-Item Env:CURL_CA_BUNDLE, Env:PROJ_LIB, Env:GDAL_DATA -ErrorAction SilentlyContinue
$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"
```
Use only `uv run ...` and `uv add ...`. No `pip install`. Do not change machine-level settings.
Detached launch pattern (stdout and stderr need separate files):
```powershell
Start-Process -FilePath uv -ArgumentList 'run','python','scripts/run_queue.py' -WindowStyle Hidden `
  -RedirectStandardOutput data/queue.log -RedirectStandardError data/queue.err.log
```
Polling pattern: `Start-Sleep -Seconds 1500` (25 min), then check `STATE.md` jobs, `data/queue.log` tail, `nvidia-smi`.
While waiting for the GPU, work on CPU tasks from the task list below. Do not sit idle.

### 0.4 Data safety
- `data/` and `experiments/` are not in git. Task T0.1 makes a backup first. Do nothing destructive before it is done.
- **Never overwrite shared master files again**: `data/chips/chips_index.parquet`, `data/processed/gmpv_splits.parquet`,
  `data/yolo_p1/`. Earlier Phase 1 code rewrote them in place (`chips.resplit_tiles`). From now on every experiment gets
  its own split table and dataset folder (T0.4). Do not call `resplit_tiles` or `phase1_bakeoff.yaml` stages that write masters.
- Experiment results go only in `experiments/<exp_id>/`. Never reuse an `exp_id`.

### 0.5 Allowed deletions (only when free space < 30 GB, log each one)
`__pycache__/`, `.pytest_cache/`, `.ruff_cache/`, `data/yolo/` (Phase 0 dataset, superseded and reproducible),
and per-experiment dataset folders under `data/exp_ds/` whose run has a `DONE` file. Nothing else.

### 0.6 VRAM and speed
Peak VRAM must stay < 7 GB. Training of YOLO11s uses about 1.3 GB, so a second GPU job (inference, benchmark) may run next
to the queue if its estimated peak is < 3 GB. Never run two training jobs at once.

### 0.7 Honesty rules for results
- Choose anything (checkpoint, threshold, recipe) on the **validation** split only. The test split (Baden-Württemberg,
  Sachsen-Anhalt) is for reporting. Never tune on test.
- Every comparison is against a baseline rerun under the same protocol, never against Phase 1 numbers.
- A difference smaller than the noise band (T2.1) is reported as "no detectable difference".
- Report negative results. Report everything that was cut (section 6) as "not done".

---

## 1. Frozen decisions (do not revisit)

| ID | Decision |
|---|---|
| F1 | **Model for all later phases: YOLO11s-seg (M1).** Reason: M6 (yolo11m) is only +0.004 test F1 (within noise) at half the speed. Rule applied: within 0.01 F1, take the smaller and faster model. |
| F2 | Split for Phases 2 and 3 is the Phase 1 split (train / val = Niedersachsen + Bayern / test = Baden-Württemberg + Sachsen-Anhalt). 7,631 / 7,409 / 2,786 chips. |
| F3 | **Fast protocol P2** for every new run: `train.epochs=40`, `eval.early_stop_patience=8`, checkpoint chosen on a fixed **validation subset of 2,500 chips** (seed 42, stratified to keep the positive/negative ratio, saved to `data/splits/val_subset_2500.txt`). After training, the best checkpoint is scored once on the **full validation split** and once on the **full test split**. All else as `configs/phase1_bakeoff.yaml` (AdamW, lr 1e-4, batch 6, nbs 24, AMP, imgsz 512, seed 42 unless stated). |
| F4 | Fallback protocol P1-exact (only if the canary fails): `train.epochs=80`, patience 12, full validation split. Slower, about 2x. |
| F5 | Noise band: the baseline is trained with seeds 42, 43, 44. `noise = max(0.015, 2 x std of the 3 full-validation F1@0.5 values)`. A variant is "better" only if its full-val F1@0.5 exceeds the baseline mean by more than `noise`. Otherwise "no detectable difference". |
| F6 | Recipe choice (auto rule): candidates RGB, NRG, RGBN. Winner = highest full-val F1@0.5 among variants that are "better" than the RGB mean per F5; if none, **RGB**. Write the result to `configs/recipe.yaml`. Phases 3 and 4 use this recipe. |
| F7 | Primary metric stays object F1 @ IoU 0.5, Hungarian matching. Also report IoU 0.3, greedy, pixel IoU, and size bins. |
| F8 | Sentinel-1, multi-temporal composites, 20 m bands (B05-B07, B8A, B11, B12), 0.1 ha minimum area, TensorRT, distillation, Tier-2 models: **out of scope**. List them in the final report as "not done, reason: time". |
| F9 | Code licence AGPL-3.0 (Ultralytics). Data credits: V20260203 (dl-de/by-2-0, Manske / UFZ), BKG VG250 (terms of use), Copernicus Sentinel-2 via Microsoft Planetary Computer. Raw GT and VG250 files are **not** redistributed in the release. |
| F10 | Final weights are the Phase-2 recipe model trained under protocol P2 on the train split (test stays held out). No retraining on train+val. |

---

## 2. Compute plan (estimates; measure in T0.4 and update `STATE.md`)

About 15 to 20 YOLO11s runs at roughly 1 to 2 h each, plus CPU stages. Expected wall time 3 to 4 days if nothing breaks.
Hard cap: **6 days after T0.1 started**. At the cap, stop starting new runs, write the report with what exists.

Priority tiers: **MUST** (needed for a credible release) > **SHOULD** > **COULD**.
If the measured time per run in T0.4 projects beyond the cap, cut in this order: LOGO groups (E3), semantic runs (T2.4),
learning-curve 10 %, the second min-area value, NDVI variant.

---

## 3. Job machinery (build in T0.4, reuse everywhere)

1. `scripts/run_experiment.py <exp_id> [hydra overrides]`: builds the experiment dataset if missing, trains (resumable),
   scores the best checkpoint on full val and full test, writes `experiments/<exp_id>/result.json` and a `DONE` file.
   `result.json` holds: exp_id, recipe, seed, split name, best_epoch, val/test F1@0.3/0.5, precision, recall, pixel IoU, size bins,
   train minutes, peak VRAM.
2. `queue.yaml`: ordered list of jobs `{exp_id, overrides, tier, depends_on}`.
3. `scripts/run_queue.py`: reads `queue.yaml` **before every job** (so you can append jobs while it runs), skips jobs with `DONE`,
   runs the next job, retries once on failure (resume), marks it failed in `data/queue_status.md`, and continues.
   When no job is pending it sleeps 5 min and checks again, until a file named `queue.stop` exists.
   It calls `ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)` at start so Windows does not sleep (no global setting changed).
4. Per-experiment data (no master file is modified):
   - split table `data/splits/<name>.parquet`: `chip_id, split` (train/val/test/dropped) from an assignment rule, using the
     leakage logic of `chips.finalize_index` (a train chip whose window overlaps a val or test chip is dropped; val vs test likewise);
   - dataset folder `data/exp_ds/<exp_id>/` with `images/all` as **hard links** (`os.link`, copy if that fails) to the existing
     PNGs, `labels/all` (own labels when a label variant is used), `train.txt`, `val.txt`, `test.txt`, `dataset.yaml`.
     Ultralytics maps `/images/` to `/labels/` in the path, so keep that layout.
5. `scripts/make_tables.py`: reads all `result.json` and writes `experiments/summary/<phase>.csv` and `.md`, with deltas versus
   the baseline and the noise band.

Unit tests for the split logic (no leakage, deterministic), the label filters, and the dataset builder. Keep the suite green.

---

## 4. Tasks

Status symbols in `STATE.md`: `[ ]` open, `[~]` running, `[x]` done, `[!]` failed with fallback applied.

### Stage 0: setup (CPU; do first, no GPU time wasted)

**T0.1 Backup and baseline snapshot (MUST)**
- Do: create `backup/` on the **largest drive with free space**, outside the repo if possible. Copy: `data/processed/` (23 MB),
  `data/chips/chips_index.parquet`, `data/chips/chip_labels.parquet`, `experiments/phase0_yolov11s/` (without `train/`),
  `experiments/phase1_bakeoff/` **without** `weights/last.pt` and `train/` (keep `checkpoints/best_object_f1.pt`, metrics, test_scores, md/csv),
  all `*.log` files in `data/`. Expect < 3 GB. Write `backup/MANIFEST.txt` with sizes and SHA-256 of every `.pt` file.
- Also record free disk space and `nvidia-smi` output in `STATE.md`. Create `STATE.md` from the template in section 7.
- Done when: manifest exists, hashes of the six Phase 1 checkpoints match the originals.
- If it fails: the backup drive is full, use a smaller subset (checkpoints + `data/processed`), log it, continue.

**T0.2 Housekeeping (MUST)**
- Do: move `build_chips_v3*.log` from `data/composites/` to `data/chips/`. Regenerate `experiments/phase1_bakeoff/comparison.md`
  and `data/processed/split_summary.csv` with `PYTHONUTF8=1` so umlauts are correct; match state names from `gmpv_splits.parquet`.
  Add a short "Known issues" fix list to `README.md`. Add `backup/` and `data/` to `.gitignore` if missing.
  Make sure all code is committed (`git status`): the repo must contain everything needed to reproduce results.
- Done when: `grep` finds no `A�` in those files; `git status` is clean of code changes.

**T0.3 Data integrity and the two missing generators (MUST)**
Two data products exist on disk but their generating code is **not in the repository**: `data/chips_b08/` and `data/processed/exp_assignments.csv`.
- B08 chips. Check (script `scripts/check_chips_b08.py`): the set of stems equals the set of kept RGB chips (17,826); same
  shape (512x512), CRS, transform as the RGB chip of the same stem; no all-zero chips; report the fraction of zero pixels and
  the 1st/50th/99th percentile of B08 over a random sample of 500 chips. Then write `src/data/chips_b08.py` that
  regenerates the B08 chips **deterministically** from `data/composites_b08/` and `chips_index.parquet` windows (`col_off,row_off,size_px`),
  with `stretch_max_reflectance_b08` in the config (default 0.50, round the sample's 99th percentile to the nearest 0.05 and use that).
  Compare the regenerated chips with the existing ones on 200 random stems (mean absolute difference < 2 grey levels, else keep
  the regenerated set as the truth and replace `data/chips_b08/`). Add a test on a synthetic grid.
- `exp_assignments.csv`. Verify (a) 17,826 rows equal the kept chips; (b) for positive chips, `fold` equals
  `gmpv_splits.block_fold` of `anchor_area_id` in ≥ 99 % of cases; (c) `half` is N where latitude is above the median chip latitude.
  If all three hold, keep the file and document its rule in `README.md`. If not, regenerate both columns with
  `src/data/assignments.py` using the rule: positive chips take the polygon's `block_fold`; negative chips take the nearest k-means
  cluster centre (store the centres in `data/splits/block_centres.csv`); `half` = N if chip latitude ≥ median latitude of positive chips, else S.
- Done when: both checks produce a report in `experiments/summary/data_checks.md`, tests pass.

**T0.4 Experiment machinery and timing (MUST)**
- Do: build section 3 items 1 to 5. Build the val subset list. Make Ultralytics validation and the custom per-epoch scorer both
  use the val subset (dataset.yaml `val:` points to `val.txt`; check how `src/models/yolo_train.py` reads validation paths and fix it).
- Timing: run `train.epochs=2` on the baseline experiment (`exp_id=p2_smoke`, delete afterwards), note minutes per epoch and the
  split between training and validation. If validation takes more than 40 % of epoch time, test `val=False` in Ultralytics with the
  custom callback doing all scoring and early stopping; accept only if a 3-epoch run gives per-epoch F1 within ±0.01 of the normal run
  and checkpoints still save. Otherwise keep it as is.
- Compute: `projected_hours = (runs in queue) x (epochs ~30) x (min/epoch) / 60`. Write it to `STATE.md`. Apply the cut order of section 2 if it exceeds the cap.
- Done when: smoke run finishes, `result.json` is written, projected hours logged, tests pass.

**T0.5 Canary (MUST, first job in the queue)**
- Job `p2_rgb_s42`: baseline recipe RGB, seed 42, protocol P2.
- Gate G0: test F1@0.5 in **[0.53, 0.63]** and test chips = 2,786 (Phase 1 gave 0.579 for the same model).
- If it fails: run `p1x_rgb_s42` under protocol P1-exact (F4). If that is in the band, adopt F4 as protocol for all later runs and note the cost.
  If that fails too: S4.

### Stage 1: fix the semantic instance step (Phase 1.5, evaluation only, no retraining)

Context: SegFormer and U-Net++ have pixel IoU 0.66 to 0.72 but object recall 0.23 to 0.30 because connected components merge
touching installations. This stage measures how much of the gap is the instance step.

**T1.1 Oracle diagnostic (MUST)**
- Do: for the test and validation splits, rasterize the **ground-truth union** per chip, run the Phase 1 instance step
  (`probability_to_polygons`, threshold 0.5, min fragment from config), score the result against the ground-truth instances with
  `score_dataset`. This gives the maximum F1 the connected-component step can reach even with perfect masks.
- Done when: `experiments/phase1_bakeoff/instance_oracle.md` has F1@0.5 and recall for val and test.

**T1.2 Better instance extraction, tuned on validation (SHOULD)**
- Do: add `src/models/instances.py` with (a) threshold sweep {0.3, 0.4, 0.5, 0.6, 0.7}; (b) distance-transform watershed splitting
  (parameters: peak `min_distance` in {5, 8, 12} px, `h` fraction of max distance in {0.3, 0.5}). For M2 to M5 compute probability maps once per split
  and cache them as float16 `.npy` in `data/cache/probs_<model>_<split>/` (delete after the stage, they are large). Choose the best setting per model on **val**. Score on test.
- Done when: `experiments/phase1_bakeoff/instance_addendum.md` shows old and new test F1@0.5 per semantic model, with the chosen settings. Keep the old comparison table unchanged.

**T1.3 Decision (MUST)**
- Rule: if the best semantic model after T1.2 has test F1@0.5 ≥ (YOLO11s test F1 − 0.03) → set `semantic_competitive: true` in `STATE.md`;
  Stage 2 then also runs T2.4. Otherwise skip T2.4 and report semantic models as "pixel-good, instance-limited".
- Done when: the flag is written with the numbers.

### Stage 2: Phase 2, input modality (all runs YOLO11s, protocol P2)

**T2.1 RGB baseline and noise band (MUST)**
- Jobs: `p2_rgb_s42` (T0.5), `p2_rgb_s43`, `p2_rgb_s44`. Compute mean, std, noise band (F5). Write `experiments/summary/phase2.md`.

**T2.2 NRG false-colour (MUST)**
- Variant `nrg`: 3 channels (R = B08 near-infrared, G = B04 red, B = B03 green). No change to the model. Build PNGs from the
  verified B08 chips and RGB chips into `data/images_nrg/`, then the experiment dataset. Job `p2_nrg_s42`.
- Done when: `result.json` exists. Add a 10-chip visual check PNG `experiments/summary/nrg_check.png`.

**T2.3 RGB+NIR 4 channels in YOLO (SHOULD, time-box 3 h of agent work)**
- Ultralytics expects 3-channel images by default. The earlier scratch test (`ultra_4ch_test.py`) only proved that a 4-channel model
  trains; it returned no masks and measured no accuracy.
- Approach: first read the installed Ultralytics source (`channels`/`ch` handling in the dataset loader and model builder). Store chips as
  4-channel PNG (RGBA order = R,G,B,NIR; remember OpenCV reads BGRA). Set `channels: 4` in `dataset.yaml`, widen the first conv, disable colour
  augmentations that assume 3 channels (`hsv_h=hsv_s=hsv_v=0`), patch the image loader only as far as necessary.
- **Gate G-4CH:** overfit test on 64 training chips: 40 epochs, then predict the same 64 chips; at least 50 % of their ground-truth objects
  matched at IoU 0.5. If it passes, run `p2_rgbn_s42`.
- If the gate fails after 3 attempts or 3 hours: mark `[!]`, log "YOLO 4-channel not supported cleanly", do **not** keep trying. The recipe
  candidates are then RGB and NRG only. (The semantic path in T2.4 can still test 4 channels.)

**T2.4 Semantic model, RGB vs RGB+NIR (SHOULD, only if `semantic_competitive`)**
- Best semantic architecture by T1.2 validation F1. `smp` U-Net++ accepts `in_channels=4` (adapts the first conv); for SegFormer patch the first
  patch-embedding conv by copying mean RGB weights into the fourth channel. Use the T1.2 instance settings. Jobs `p2s_<arch>_rgb_s42`, `p2s_<arch>_rgbn_s42`.
  The `ChipDataset` must read the 4-channel PNGs. Done when both `result.json` files exist.

**T2.5 Recipe decision (MUST, automatic)**
- Apply F6. Write `configs/recipe.yaml` (`recipe`, `channels`, `images_dir`, reason with numbers). Write the Phase 2 summary with the noise band.
  Append the Stage 3 and 4 jobs to `queue.yaml` using that recipe.

### Stage 3: Phase 3, labels and scale (recipe from T2.5, protocol P2)

Phase 3 jobs run on the same chips. Only the **training labels** change; evaluation always uses the standard 0.25 ha ground truth
(plus a second report against a stricter ground truth where noted).

**E1 Minimum area, training labels only (MUST)**
- Jobs `p3_minarea0.5_s42`, `p3_minarea1.0_s42`: drop training (and validation-subset) polygons below the threshold from the label files; chip images and the
  evaluation ground truth stay as is. Also report each model against test ground truth filtered to ≥ the same threshold.
  (0.1 ha is not possible without a rebuild: those polygons were removed before chip building. Log as not done.)

**E2 Points only, weak supervision (MUST)**
- Job `p3_points_s42`: one point per training polygon (its representative point), converted to a circular pseudo-label (24 vertices) with the radius
  of a circle that has the **median training-polygon area**: `r = sqrt(median_area_m2 / pi)`. Evaluate on the real polygons.

**E3 Learning curves (MUST for 25 % and 50 %, SHOULD for 10 %)**
- Jobs `p3_lc10_s42`, `p3_lc25_s42`, `p3_lc50_s42`: keep a random (seed 42) fraction of the **training positive chips** with a proportional number of negatives.
  Validation and test unchanged. 100 % is the baseline. Make a plot `experiments/summary/learning_curve.png` (matplotlib; F1@0.5 vs number of training polygons).

**E4 Location classes (MUST, no training)**
- Join test ground-truth polygons to their `location` (Ground-mounted, Agrivoltaics, Big parking lot, Floating-mounted) through `area_id`. Report counts per class in
  train, val, test, and the baseline model's recall by class. Separate-class training only if a class has ≥ 150 training polygons **and** ≥ 30 test polygons; otherwise write
  "too few samples for a separate class" with the counts. Training a multi-class model is COULD.

### Stage 4: Phase 4, spatial generalisation (recipe, protocol P2) and national inference

**E5 Five-fold block cross-validation (MUST)**
- For fold k in 0..4: test = chips of fold k, validation = fold (k+1) mod 5, train = the rest (leakage rule applied, per-experiment split table).
  Jobs `p4_block_f0..f4`. Table: F1@0.5 per fold and mean ± std. Note that fold test sets contain training states of other phases; that is fine here.

**E6 North/South transfer (MUST)**
- Use `half` from T0.3. Job `p4_n2s`: train on N, validation = one block fold inside N (choose the fold whose chip count is closest to 15 % of N), test = all S.
  Job `p4_s2n`: reverse. Apply the leakage rule inside the training half versus the validation fold. Report both directions plus the in-domain baseline.

**E7 Leave-one-region-group-out (SHOULD, last in the queue)**
- Four groups: North (Schleswig-Holstein, Hamburg, Bremen, Niedersachsen), East (Berlin, Brandenburg, Mecklenburg-Vorpommern, Sachsen, Sachsen-Anhalt, Thüringen),
  West (Nordrhein-Westfalen, Hessen, Rheinland-Pfalz, Saarland), South (Bayern, Baden-Württemberg). For each group: test = the group; validation = a
  block fold (by `block_fold`) not in the group, whichever is largest; train = all other states. Jobs `p4_logo_north/east/west/south`.

**N1 National inference code (MUST, develop while the GPU queue runs)**
- File `src/models/inference.py` and `scripts/predict_national.py`. For each composite in `data/composites/`: slide 512 px windows with stride 384 over the tile,
  apply the **same stretch as the chips** (`stretch_to_uint8`, recipe channels), predict at `conf` from the config, rasterize predicted masks into a tile-level binary
  mask (union over windows), connected components (8-connectivity) → polygons, drop fragments < `chips.min_fragment_px`, write GeoParquet per tile (EPSG:3035) with
  confidence = max of merged instances. Skip the nodata border. Resume per tile (skip tiles with an output file). Merge all tiles, drop duplicates in the ~5 km tile overlaps
  (union, then keep the polygon from the tile that contains its centroid).
- Tests: a synthetic rectangle that spans two windows comes out as **one** polygon (no seam); a polygon in the tile overlap is not counted twice.
- Gate G-NAT: on tile 31UGQ (small, many positives) the pipeline finishes in < 15 min and the number of detections is between 0.5x and 3x the number of ground-truth polygons in the tile.
  If outside that range: print a table of confidence values and chip-level agreement, fix the stitching or the stretch (the usual cause is a wrong stretch or channel order). Time-box 4 h. If still wrong, fall back to non-overlapping 512 px tiling (stride 512) and document the border effect.

**N2 National run and error analysis (MUST)**
- Run N1 on all 69 tiles with the F10 model (concurrent with the queue, only if VRAM total < 7 GB, else after).
- Report (`experiments/summary/national.md`, `national_map.png`, `by_bundesland.csv`):
  - match predictions to ground-truth polygons (STRtree, IoU ≥ 0.3 and ≥ 0.5, greedy by IoU), recall and precision per Bundesland and per size bin;
  - mark each state as train, validation, or **test** (BW, ST). Headline national numbers use **test states only**; other states are labelled "seen during training or checkpoint selection";
  - false alarms per 1,000 km² of negative zone for conf in {0.25, 0.35, 0.5, 0.65};
  - top 20 false-positive clusters and 20 false negatives as overlay PNGs (30 to 50 qualitative examples in total), with a short list of failure modes you actually saw.
  - caveat text: rooftop PV and some real ground-mounted parks are unlabelled, so precision is a lower bound.

### Stage 5: efficiency and release

**R1 Inference speed and size (MUST)**
- Script `scripts/benchmark_inference.py`: for M1 to M6 (Phase 1 checkpoints) and the final model: 200 test chips, 20 warm-up, batch 8, FP16 where supported.
  Report km²/min (one chip = 5.12 km x 5.12 km = 26.2 km²), peak VRAM, parameters, checkpoint size in MB. Output `experiments/summary/efficiency.md`.

**R2 ONNX export (MUST)**
- `uv add onnx onnxruntime` (add `onnxruntime-gpu` only if it installs cleanly). Export the final model with Ultralytics (`format="onnx"`, `imgsz=512`, `opset=17`).
  Parity test on 50 test chips: mean pixel IoU between PyTorch and ONNX masks ≥ 0.95 and detection count within ±5 %. Also report ONNX CPU and (if available) CUDA speed in km²/min.
  If parity fails after 2 attempts (e.g. try `simplify=False`, `dynamic=False`), ship the PyTorch weights only and write "ONNX export did not reach parity" in the report. TensorRT: not done (F8).

**R3 Final report (MUST)**
- `experiments/FINAL_REPORT.md` and a copy `docs/RESULTS.md` (committed). Sections: summary table of all phases, Phase 1.5 addendum, Phase 2, Phase 3, Phase 4, national results, efficiency, limitations,
  "not done" list from F8. Each table cites its `result.json` source folders. Use the noise band wording from F5.

**R4 Release package (MUST)**
- `release/` (committed except weights): `MODEL_CARD.md` (intended use, data, training protocol, test numbers with caveats, failure modes, licences, attribution lines),
  `LICENSE` (AGPL-3.0 full text), `CITATION.cff`, `.zenodo.json` (metadata only), `THIRD_PARTY.md` (V20260203, BKG terms summarised from `nutzungsbedingungen_vg250.pdf`, Sentinel-2, Planetary Computer, Ultralytics),
  `SHA256SUMS.txt`. Weights (`best_object_f1.pt`, ONNX if it passed) go to `release/weights/` and are git-ignored. Rewrite `README.md`: result headline, setup, exact reproduction commands per stage, hardware and time estimates, known limitations.
  Update `IMPLEMENTATION_PLAN.md` status for Tasks 18 to 28 (mark cut items as not done).

**R5 Audit (MUST, last)**
- Script `scripts/check_numbers.py` recomputes every headline number in `README.md` and `docs/RESULTS.md` from the `result.json` / `test_scores.json` files and fails on any mismatch.
  Checks: no selection code reads the test split (grep `src/` and `scripts/` for the test split in checkpoint, threshold or recipe selection); `uv run pytest -q` and `ruff check .` pass; `git status` clean; the six Phase 1 checkpoints
  still match `backup/MANIFEST.txt`; release folder complete. Fix what fails. Then tag locally `git tag v1.0.0`.
- Then write `HANDOFF.md` for the human: the 4 manual steps in section 8. Stop (S2).

---

## 5. Order of execution (the queue)

1. Stage 0 (T0.1 to T0.4), then start the queue with the canary and baseline seeds (T0.5, T2.1) and the NRG job.
2. While the GPU runs: T1.1, T1.2, T1.3 (CPU, plus short GPU bursts under 3 GB), then T2.3 gate work.
3. When the Phase 2 jobs finish: T2.5, then append Stage 3 and 4 jobs. Order in queue: E1, E2, E3, E5, E6, T2.4 (if allowed), E7.
4. While the GPU runs Stage 3 and 4: N1 (develop, test, gate), then N2 as soon as the final model exists and N1 passes, R1, R2.
5. When the queue is empty: R3, R4, R5.

---

## 6. Scope cuts (state them in the final report)

Not done by design (F8): Sentinel-1 fusion, multi-temporal composites, 20 m bands, custom PV index, minimum area 0.1 ha, TensorRT, distillation, Tier-2 models (RT-DETR, Mask2Former, TorchGeo pretrained),
separate-class training (unless E4 allows), a seed repeat for anything except the RGB baseline. Also state: one run per variant (noise band from the baseline seeds only), GT has no rooftop class.

---

## 7. `STATE.md` template (create in T0.1)

```markdown
# STATE (agent progress ledger; update after every task)
Started: <date/time>   Hard cap: <date/time + 6 days>   Protocol: P2   Recipe: RGB (until T2.5)
## Machine
Free disk: <GB>   GPU: <name, VRAM>   Backup: <path>
## Tasks
- [ ] T0.1 ... (one line per task id from the runbook; add result in one line)
## Jobs (queue)
| exp_id | status | started | finished | val F1 | test F1 | note |
## Decision log (one line each: date, decision, rule used, numbers)
## Handoff (last 5 lines, rewritten at the end of every session: what is running, what is next, what to check)
```

---

## 8. What the human will do at the end (prepare `HANDOFF.md` with the exact commands)

1. Review `docs/RESULTS.md` (5 minutes).
2. `git push` the repository to GitHub (needs their credentials).
3. Upload `release/weights/` and `release/` to a GitHub release or Zenodo (needs their login), paste the DOI into `CITATION.cff` and `README.md`.
4. Optional: ask a stronger model for one independent review pass of `docs/RESULTS.md` and `MODEL_CARD.md`.
