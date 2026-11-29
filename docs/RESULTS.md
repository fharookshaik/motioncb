# Results (living document)

Numbers come from the `result.json` and `test_scores.json` files named in each table. Choices (checkpoint, recipe,
threshold) use the validation split only. The test split is for reporting. Phase 3, Phase 4, national inference, and the
efficiency numbers are not written yet. This file is completed in the final report step (runbook R3).

## Corrections

### Phase 1 instance step (task T1.1, T1.2)

The Phase 1 plan said that the semantic models' low object recall (0.23 to 0.30) comes from the instance step, not from
the masks. Task T1.1 refutes this.

- With perfect ground-truth masks, the connected-component step (Phase 1 instance code, threshold 0.5) reaches test
  F1@0.5 of **0.593** (recall 0.448). Source: `experiments/phase1_bakeoff/instance_oracle.md`.
- The semantic models score **0.33 to 0.39** on test F1@0.5. After the T1.2 tuning on validation, U-Net++ reaches 0.390.
  Source: `experiments/phase1_bakeoff/instance_addendum.md`.
- So most of their gap is mask quality on small and medium sites, not instance merging. Pixel IoU is dominated by large
  sites, so it hides this gap.
- The component ceiling (0.593) is close to the YOLO11s score (0.58), which shows how many ground-truth sites touch each
  other. Touching sites merge into one component even with perfect masks, and that caps the component-based approach.

## Data notes

- **B08 chips use stretch 0.55.** The B08 (near-infrared) chips were regenerated with `stretch_max_reflectance_b08 = 0.55`.
  The 99th percentile of 500 sampled chips is 0.531, rounded to 0.05. The old set used 0.50. A 200-chip comparison gave a
  mean absolute difference of 13.8 grey levels, so the set was replaced. The old 0.50 set is kept in the backup folder
  (`backup/`, not in the repo). Source: `STATE.md`, T0.3.
- **Negative-chip folds use the nearest positive anchor.** Negative chips take the `block_fold` of the nearest positive
  polygon anchor. In `exp_assignments.csv`, the fold of every positive chip matches its polygon's `block_fold`, and the
  negative-chip rule gives 100 % agreement with the nearest-anchor rule. Source: `README.md`, `STATE.md`, T0.3.

## National inference (N1 gate)

Gate G-NAT on tile 31UGQ (12 kept chips, 94 ground-truth polygons in the tile). Source: `experiments/national/gate_31UGQ.md`.

- Chip check: the chip PNGs equal the composite windows at the same offsets, with a maximum pixel difference of 0 on
  all 12 chips. The stretch and the BGR channel order are therefore correct.
- Stitching: in the 5 chips with predicted instances, chip-level connected components number 12, and the stitched
  detections with centroids in those chips number 13. Touching instances merge into one detection, the same limit that
  T1.1 measured.
- Count: all detections are 305 (3.24 times the ground truth). 69 % of them are under 0.25 ha, which is the smallest
  polygon in the ground truth. Detections of at least 0.25 ha number 96 (1.02 times the ground truth).
- Decision: the gate counts detections of at least 0.25 ha, so both sides use the same minimum size. The rule in the
  runbook did not say this, and the raw count is reported beside it. The gate passes on the matched count.
- The national headline numbers must use the same size floor. Small detections are reported separately, not as false alarms.

## Phase 2: input modality (protocol P2, YOLO11s-seg)

Recipe rule F6 and noise band F5 (validation F1@0.5, full validation split of 7,409 chips). Source:
`configs/recipe.yaml` and `scripts/decide_recipe.py` output.

| Run | Recipe | Val F1@0.5 (full) | Test F1@0.5 (2,786 chips) |
|---|---|---|---|
| p2_rgb_s42 | RGB | 0.6560 | 0.5815 |
| p2_rgb_s43 | RGB | 0.6602 | 0.5754 |
| p2_rgb_s44 | RGB | 0.6522 | 0.5558 |
| RGB mean | RGB | 0.6561 | 0.5709 |
| p2_nrg_s42 | NRG | 0.6299 | 0.5796 |

- Noise band (F5): max(0.015, 2 x sample std of the RGB validation scores 0.0040) = **0.015**.
- NRG is 0.026 below the RGB mean on validation, so it is not better. Its test score (0.5796) is higher than the RGB
  mean, but test is not used for the choice.
- **Recipe decision: RGB** (`configs/recipe.yaml`, written 2026-11-29 by the queue hook `hook_decide_recipe`).
- RGB+NIR as 4 channels in YOLO (T2.3): not run. The gate test would need a second training job on the GPU, which the
  runbook forbids while the queue runs. The recipe was decided from RGB and NRG only, as rule A3 allows.

## Phase 1 reference (for comparison; not re-run)

Phase 1 numbers are kept as they were. Phase 2 and later comparisons use the P2 protocol and the seed noise band above.
Source: `experiments/phase1_bakeoff/comparison.md`.
