# Results (final report, runbook R3)

Status: 2026-11-30. All planned training and inference runs are finished. This file replaces the earlier living document.
Numbers come from the `result.json`, `test_scores.json`, and summary files named in each table. Choices (checkpoint,
recipe, threshold) use the validation split only. The test split is for reporting. Unless a table says otherwise, F1 is
object F1 at IoU 0.5 with Hungarian matching (runbook F7).

Noise band (runbook F5): **0.015** on full-validation F1@0.5, from the three RGB baseline seeds (sample std 0.0040, so the
floor applies). A difference smaller than 0.015 is reported as "no detectable difference".

## Summary

| Phase | Question | Main result | Verdict |
|---|---|---|---|
| 1 (bake-off, not re-run) | Which model family | YOLO11s-seg is the model for all later phases (F1). | Adopted |
| 1.5 (instance step) | Is the gap in the instance step? | Perfect masks reach test F1 0.593 with connected components. | Partly: components cap the score |
| 2 (input) | RGB or NRG | RGB val 0.6561 (mean of 3 seeds), NRG val 0.6299. | RGB chosen |
| 3 (labels) | Min area, points, learning curve | Min-area labels: no detectable change. Points only: 0.246 val (much worse). 10 % of data: 0.600 val (lower). | Negative results |
| 4 (spatial) | Block folds, N/S transfer, leave-one-region-out | Folds vary from 0.536 to 0.658 val. Each held-out region gives its own F1. | Large spread |
| National | Whole-Germany inference | Test states, conf 0.25, IoU 0.5: precision 0.339, recall 0.507, F1 0.406. | Lower than chip-level |
| Efficiency | Speed and size | Model 96.7 MB, 0.26 GB VRAM. ONNX parity passed. | Done |

## Corrections to earlier reports

1. **G-NAT gate (tile 31UGQ) was wrongly reported as PASS.** The scripts used 250 pixels as the 0.25 ha threshold. At 10 m a
   pixel is 100 m2, so 250 pixels is 2.5 ha. Corrected to 25 pixels in `scripts/predict_national.py` and
   `scripts/analyse_national.py`.
   - At 384 px window stride (runbook N1): 293 detections of at least 0.25 ha against 94 ground-truth polygons, ratio
     **3.12**. Outside the band 0.5 to 3.0. **FAIL.**
   - At 512 px stride (runbook fallback, no window overlap): 278 against 94, ratio **2.96**. Inside the band. **PASS** on
     the area-matched count. The raw count is 293 (3.12) and is reported beside it.
   - Chip check: chip PNGs equal the composite windows, maximum pixel difference 0 on 12 chips. The stretch and the
     channel order are correct. Source: `experiments/national_s512/gate_31UGQ.md`, `experiments/national/gate_31UGQ.md`.
2. **National scores were wrong before the threshold fix.** At 2.5 ha, most small ground-truth polygons could never match.
   The corrected scores are below. The old recall (0.238) is not valid.
3. **Official national run uses stride 512.** The 384 px run is kept in `experiments/national/` and
   `experiments/summary/national.md`, labelled as the failed-gate run.

## Data notes

- **B08 chips use stretch 0.55.** The 99th percentile of 500 sampled chips was 0.531, rounded to 0.05. The old 0.50 set
  differed by a mean absolute 13.8 grey levels on 200 chips and was replaced. The old set is in the backup folder.
  Source: `STATE.md`, T0.3.
- **Negative-chip folds use the nearest positive anchor.** Positive chips match their polygon's `block_fold` in every case.
  Negative chips match the nearest-anchor rule in 100 % of cases. Source: `README.md`, `STATE.md`, T0.3.
- **Some detections fall outside all Bundesland polygons.** In the national analysis, 4,167 of 17,118 scored detections (24 %) have
  centroids outside the state layer. They are not assigned to a state and are not in the per-state table. The cause was not
  checked (possibly tile areas beyond the German border or gaps in the state layer). Their effect on the false-alarm rate is not measured.

## Phase 1 reference (not re-run)

- With perfect ground-truth masks, connected components (threshold 0.5) reach test F1@0.5 **0.593**, recall 0.448.
  Source: `experiments/phase1_bakeoff/instance_oracle.md`.
- The semantic models score 0.33 to 0.39 on test. After tuning on validation (T1.2), U-Net++ reaches 0.390.
  Source: `experiments/phase1_bakeoff/instance_addendum.md`.
- The component ceiling (0.593) is close to YOLO11s (0.58). Touching sites merge into one component even with perfect
  masks, which caps the component method.
- Decision T1.3: semantic models not competitive, so semantic RGB vs RGB+NIR (T2.4) was skipped.

## Phase 2: input modality (protocol P2, YOLO11s-seg)

| Run | Recipe | Val F1@0.5 (full, 7,409 chips) | Test F1@0.5 (2,786 chips) |
|---|---|---|---|
| p2_rgb_s42 | RGB | 0.6560 | 0.5815 |
| p2_rgb_s43 | RGB | 0.6602 | 0.5754 |
| p2_rgb_s44 | RGB | 0.6522 | 0.5558 |
| RGB mean | RGB | 0.6561 | 0.5709 |
| p2_nrg_s42 | NRG | 0.6299 | 0.5796 |

- NRG is 0.026 below the RGB mean on validation, so it is not better. Test is shown for reporting only.
- **Recipe decision: RGB** (`configs/recipe.yaml`, rule F6).
- RGB+NIR as four YOLO channels (T2.3) was not run. The gate test needed a second GPU training job, which the runbook
  forbids while the queue runs.

## Phase 3: labels and scale (protocol P2, RGB, one seed)

**E1, minimum area of training labels.** Standard evaluation (all polygons of at least 0.25 ha).

| Model | Val F1 (full) | Test F1 |
|---|---|---|
| Baseline (no change) | 0.6561 (3-seed mean) | 0.5709 (3-seed mean) |
| Train labels at least 0.5 ha | 0.6525 | 0.5717 |
| Train labels at least 1.0 ha | 0.6490 | 0.5702 |

Both changes are within the noise band. Test F1 against ground truth filtered to the same threshold (single seed, test
split; source `experiments/summary/minarea_report.md`):

| Model | Test F1 vs 0.25 ha (standard) | vs 0.5 ha GT | vs 1.0 ha GT |
|---|---|---|---|
| Baseline | 0.5815 | 0.6130 | 0.5105 |
| Min 0.5 ha labels | 0.5717 | 0.6089 | 0.5061 |
| Min 1.0 ha labels | 0.5702 | 0.6211 | 0.5411 |

The 0.1 ha setting was not run, because those polygons were removed before chip building.

**E2, points only (one point per polygon, circle of median area).** Validation F1 **0.2464**, test 0.2196. Early stop at
epoch 12, best epoch 3. This is a clear negative result. Source: `experiments/p3_points_s42/result.json`.

**E3, learning curve.** Source: `experiments/summary/learning_curve.md` and `learning_curve.png`. Polygon counts are
label instances per chip, which include pieces cut at chip edges.

| Training data | Train polygons | Val F1 | Test F1 | vs baseline (0.6561) |
|---|---|---|---|---|
| 10 % | 3,095 | 0.5998 | 0.5295 | -0.056, detectable |
| 25 % | 8,009 | 0.6426 | 0.5614 | -0.013, no detectable difference |
| 50 % | 15,393 | 0.6429 | 0.5657 | -0.013, no detectable difference |
| 100 % (3 seeds) | 30,554 | 0.6561 | 0.5709 | baseline |

Each learning-curve point is one seed (42), so a 0.013 change is not a firm result.

**E4, location classes.** Source: `experiments/summary/location_counts.md`. Polygon counts for train, val, and test:

| Location | Train | Val | Test |
|---|---|---|---|
| Ground-mounted | 3,816 | 3,768 | 1,415 |
| Agrivoltaics | 22 | 40 | 22 |
| Big parking lot | 7 | 6 | 7 |
| Floating-mounted | 16 | 7 | 7 |

Only Ground-mounted meets the rule for a separate class (150 train and 30 test polygons). The other three do not, so
no multi-class model was trained (COULD tier, not done). Per-class recall of the final model on the national test
states is given in the National section.

## Phase 4: spatial generalisation (protocol P2, RGB, one seed per run)

**E5, five-fold block cross-validation.** Source: `experiments/summary/block_folds.md`. Folds differ in size.

| Fold | Test chips | Val F1 | Test F1 | Best epoch / run |
|---|---|---|---|---|
| f0 | 2,688 | 0.6198 | 0.5314 | 21 / 30 |
| f1 | 2,377 | 0.5709 | 0.6067 | 37 / 40 |
| f2 | 2,499 | 0.5617 | 0.5510 | 19 / 28 |
| f3 | 4,010 | 0.6583 | 0.5514 | 36 / 40 |
| f4 | 6,252 | 0.5364 | 0.6570 | 40 / 40 (cap reached) |

Unweighted mean: validation 0.589 (std 0.049), test 0.580 (std 0.052). Fold 4 reached the epoch cap while still improving,
so it may be under-trained.

**E6, north-south transfer.** Trained on one half, tested on the other. Validation is one block fold of the training half.

| Direction | Val F1 | Test F1 (other half) |
|---|---|---|
| Train north, test south | 0.5964 | 0.6201 |
| Train south, test north | 0.5229 | 0.5253 |

The two test sets are different, so these are not directly comparable with the RGB baseline (test 0.5709). The in-domain
comparison in the runbook was not computed.

**E7, leave-one-region-group-out.** Source: each job's `result.json`. Only the held-out group is the test set.

| Held-out group | Test chips | Val F1 | Test F1 |
|---|---|---|---|
| North (SH, HH, HB, NI) | 1,698 | 0.6618 | 0.5914 |
| East (BE, BB, MV, SN, ST, TH) | 6,062 | 0.6582 | 0.5512 |
| West (NW, HE, RP, SL) | 2,415 | 0.6572 | 0.5210 |
| South (BY, BW) | 7,651 | 0.5447 | 0.6404 |

The spread is 0.52 to 0.64 on test. The South group is the largest test set and scores highest.

## National inference (N2, official run stride 512)

Run on all 69 Sentinel-2 composite tiles with the final model (p2_rgb_s42). Source: `experiments/summary_s512/national.md`.
Headline numbers use the test states Baden-Württemberg and Sachsen-Anhalt (1,451 ground-truth polygons). Other states were
seen during training or checkpoint selection.

**Test states, IoU 0.5 (headline)**

| Confidence | Precision | Recall | F1 | Detections |
|---|---|---|---|---|
| 0.25 | 0.339 | 0.507 | 0.406 | 2,167 |
| 0.35 | 0.383 | 0.489 | 0.430 | 1,852 |
| 0.50 | 0.458 | 0.433 | 0.445 | 1,371 |
| 0.65 | 0.535 | 0.313 | 0.395 | 849 |

At IoU 0.3 and conf 0.25: precision 0.436, recall 0.651, F1 0.522.

**Recall by ground-truth size (test states, conf 0.25, IoU 0.5)**

| Size | Ground truth | Matched | Recall |
|---|---|---|---|
| Under 1 ha | 543 | 201 | 0.370 |
| 1 to 5 ha | 622 | 360 | 0.579 |
| Over 5 ha | 286 | 174 | 0.608 |

**Recall by location class (test states, conf 0.25, IoU 0.5)**

| Location | Ground truth | Matched | Recall |
|---|---|---|---|
| Ground-mounted | 1,415 | 729 | 0.515 |
| Agrivoltaics | 22 | 4 | 0.182 |
| Big parking lot | 7 | 1 | 0.143 |
| Floating-mounted | 7 | 1 | 0.143 |

**False alarms per 1,000 km2** (scored detections with no match at IoU 0.3, negative zone 277,824 km2)

| Confidence | False alarms | Per 1,000 km2 |
|---|---|---|
| 0.25 | 2,271 | 8.17 |
| 0.35 | 1,490 | 5.36 |
| 0.50 | 734 | 2.64 |
| 0.65 | 261 | 0.94 |

**Per state (conf 0.25, IoU 0.5).** Test states are marked. Others were seen in training or checkpoint selection.

| State | Role | Recall | Precision |
|---|---|---|---|
| Baden-Württemberg | test | 0.479 | 0.260 |
| Sachsen-Anhalt | test | 0.527 | 0.426 |
| Bayern | seen | 0.512 | 0.460 |
| Brandenburg | seen | 0.507 | 0.354 |
| Hessen | seen | 0.478 | 0.311 |
| Mecklenburg-Vorpommern | seen | 0.555 | 0.383 |
| Niedersachsen | seen | 0.503 | 0.235 |
| Nordrhein-Westfalen | seen | 0.452 | 0.202 |
| Rheinland-Pfalz | seen | 0.521 | 0.355 |
| Saarland | seen | 0.520 | 0.382 |
| Sachsen | seen | 0.510 | 0.357 |
| Schleswig-Holstein | seen | 0.392 | 0.158 |
| Thüringen | seen | 0.516 | 0.429 |
| Berlin, Bremen, Hamburg | seen | small counts | small counts |

Precision is a lower bound. Rooftop PV and some ground-mounted parks are not in the ground truth.

**Comparison with chip-level test F1.** The chip evaluation (2,786 chips) scores 10,566 clipped polygon pieces. The
national evaluation scores 1,451 whole polygons. The two F1 values are not directly comparable. The small-polygon recall
is 0.34 at chip level and 0.37 nationally, so the two are close on that measure.

**Overlap check.** On the stride-512 detections, 733 of 839 Sachsen-Anhalt test polygons overlap a scored detection (87 %). All test ground-truth
polygons lie inside composite footprints. Shifting the ground truth by up to 300 m gains at most 6 polygons, so the spatial registration is not the cause of the remaining misses.

## Efficiency (R1) and ONNX (R2)

Source: `experiments/summary/efficiency.md` (200 test chips, batch 8, FP16 on CUDA, idle GPU):

| Model | Params (M) | Checkpoint (MB) | Peak VRAM (GB) | km2/min (model forward only) |
|---|---|---|---|---|
| YOLO11s-seg, final (P2 RGB seed 42) | 10.08 | 96.7 | 0.26 | 464,560 |
| YOLO11s-seg (M1) | 10.08 | 96.7 | 0.26 | 457,703 |
| YOLO11m-seg (M6) | 22.36 | 214.0 | 0.45 | 261,792 |
| SegFormer-b0 (M2) | 3.71 | 42.7 | 0.65 | 459,995 |
| U-Net++ ConvNeXt-T (M4) | 34.34 | 393.2 | 0.65 | 163,265 |

These rates are for the model forward pass with images already in memory. They are not end-to-end rates. The national run
took about 22 minutes for 69 tiles including tiling, masking, and merging, which is a much lower rate.

**ONNX export and parity (R2).** Export at image size 512, opset 17. On 50 test chips the mean pixel IoU between PyTorch and
ONNX is 0.9997, and the detection counts are 77 and 77. Parity passed (source `experiments/summary/onnx_parity.md`). The
ONNX speed (35,982 km2/min) is not verified: the installed providers are AzureExecutionProvider and CPUExecutionProvider,
and onnxruntime-gpu is not installed, so the speed run may have used the CPU.

## Limitations

- **Single seed** for every run except the RGB baseline (three seeds). Phase 3 and Phase 4 differences of about 0.015 or
  less are not resolved.
- **Block fold 4 reached the epoch cap** (40 epochs) while validation F1 was still rising.
- **Gate G-NAT at the runbook's 384 px stride failed.** The official national run uses the 512 px fallback. Its gate
  passes on the area-matched count, with the raw count still outside the band.
- **National precision is a lower bound.** Unlabelled rooftop PV and some ground-mounted parks count as false alarms.
- **Detections outside Bundesland polygons** (24 % of scored detections) are not assigned to a state.
- **Chip-level and national scores use different ground-truth units** (clipped pieces against whole polygons).
- **Efficiency is measured on the model forward pass only.**
- **ONNX speed provider is unclear** (see above).
- **Learning-curve and E1 comparisons use the test split** for reporting only. No choice was made on test.

## Not done (runbook section 6 and F8)

- Sentinel-1 fusion, multi-temporal composites, 20 m bands, custom PV index, TensorRT, distillation, Tier-2 models
  (RT-DETR, Mask2Former, TorchGeo): out of scope (F8, time).
- Minimum area 0.1 ha: not possible without a rebuild of the chips (E1).
- RGB+NIR as four YOLO channels (T2.3): not run (see Phase 2).
- Semantic RGB vs RGB+NIR (T2.4): skipped, semantic models not competitive (T1.3).
- Per-class recall on chip-level test predictions: not computed. Per-class recall is given from the national run only.
- Separate-class training: not done. Only Ground-mounted meets the rule (E4).
- In-domain baseline for E6 transfer: not computed.
- Seed repeats for any run except the RGB baseline.
- Stop-and-ask items still open: git push and any Zenodo or GitHub release upload need the user (runbook S2).
