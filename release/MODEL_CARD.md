# Model card: MotionCB, YOLO11s-seg for ground-mounted solar installations (RGB, Germany)

Version 1.0.0 (2026-11-30). Weights: `weights/best_object_f1.pt` (PyTorch, Ultralytics) and `weights/best_object_f1.onnx`
(ONNX, opset 17). Checksums in `SHA256SUMS.txt`.

## Intended use

Find ground-mounted solar installations in 10 m Sentinel-2 summer composites over Germany, for research and monitoring.
Outputs are polygons with a confidence score. They are candidate detections for review, not a verified inventory.

Not intended for: rooftop solar (not in the training labels), legal or tax decisions without field checks, or any region
with a different land cover mix than the training data (see the held-out results below).

## Model

- Architecture: Ultralytics YOLO11s-seg (instance segmentation), 10.1 M parameters, image size 512 px, three channels
  (RGB, Sentinel-2 bands B04, B03, B02 at 10 m).
- Training: protocol P2 (40 epochs cap, early stop patience 8), AdamW, learning rate 1e-4, batch 6, seed 42, mixed
  precision. Checkpoint chosen by object F1@0.5 on a fixed validation subset of 2,500 chips.
- Final choice: RGB input (recipe rule F6, from the 3-seed RGB baseline and one NRG run). Trained on the train split only.
  No retraining on train plus validation.

## Data

- Ground truth: V20260203 ground-mounted solar polygons (Manske / UFZ, dl-de/by-2-0). Polygons under 0.25 ha are not in the
  ground truth. Rooftop installations are not labelled.
- Imagery: Copernicus Sentinel-2 L2A (collection sentinel-2-l2a), 2024 summer composites, accessed through Microsoft Planetary Computer.
- Chips: 512 px (5.12 km) windows, 17,826 kept chips. Split by Bundesland and spatial block (see `docs/RESULTS.md`).
  Train 7,631 chips, validation 7,409 chips (full), test 2,786 chips (Baden-WÃ¼rttemberg and Sachsen-Anhalt).

## Results (object F1, IoU 0.5, Hungarian matching)

Noise band from three seeds: 0.015. Numbers are from `docs/RESULTS.md`.

| Evaluation | Score |
|---|---|
| Validation, full (7,409 chips), RGB seed 42 | 0.656 (3-seed mean 0.656) |
| Test, 2,786 chips, RGB seed 42 | 0.582 (3-seed mean 0.571) |
| Block folds, five folds, test F1 mean | 0.580 (std 0.052) |
| Leave-one-region-out, held-out test F1 | North 0.591, East 0.551, West 0.521, South 0.640 |
| National inference, test states, conf 0.25, IoU 0.5 | precision 0.339, recall 0.507, F1 0.406 |

National inference uses 512 px windows without overlap (runbook fallback). At 384 px overlap the national run's gate on
tile 31UGQ failed (ratio 3.12 against 0.5 to 3.0); the official run uses 512 px.

Small polygons (under 1 ha) are the weakest case: national recall 0.37 against 0.58 for 1 to 5 ha and 0.61 for over 5 ha.

## Known failure modes

- **Small sites and touching sites.** Small installations are often missed. Adjacent installations merge into one detection.
- **Over-detection outside the labelled areas.** At confidence 0.25 the national false-alarm rate is about 8 per 1,000 km2
  of the negative zone, and precision is about 0.34 at IoU 0.5. Many "false alarms" may be real unlabelled sites (rooftop PV,
  unlabelled ground-mounted parks), so precision is a lower bound.
- **Regional variation.** Recall and precision vary by Bundesland (national recall 0.39 to 0.56 among the covered states).
  Schleswig-Holstein and Nordrhein-Westfalen have the lowest precision.
- **Location classes.** Only Ground-mounted has enough labels for a separate class. Agrivoltaics, Big parking lot and
  Floating-mounted (7 to 22 test polygons) have low recall (0.14 to 0.18). Treat those predictions with care.
- **Under-trained fold.** Block fold 4 reached the 40-epoch cap while still improving.

## Limitations of the evaluation

- One seed for most runs. Differences under 0.015 are not resolved.
- Test states are two BundeslÃ¤nder. Other states were seen during training or checkpoint selection and are reported
  separately.
- Chip-level and national scores count different units (clipped pieces against whole polygons). They are not directly
  comparable.
- Efficiency figures (about 460,000 km2/min) are model forward passes on images already in memory, not end-to-end speeds.
- ONNX speed was measured with an unverified execution provider.

## Licences and attribution

- Model and code: AGPL-3.0 (the code and the Ultralytics YOLO11 model are AGPL-3.0; see `LICENSE`).
- V20260203 solar ground truth: dl-de/by-2-0, Manske / UFZ. Raw ground truth is not redistributed.
- VG250 administrative boundaries (BKG): dl-de/by-2-0. Source note required: "Â© BKG (year of last data retrieval)
  dl-de/by-2-0, Datenquellen: https://sgx.geodatenzentrum.de/web_public/gdz/datenquellen/datenquellen_vg_nuts.pdf".
- Sentinel-2: Copernicus Sentinel data, accessed through Microsoft Planetary Computer.
See `THIRD_PARTY.md`.

## Maintenance

Source code, configuration, and results are in the GitHub repository. Results and checkpoints are reproducible from the
commands in `README.md`. Experiments are stored in `experiments/` (not in git).
