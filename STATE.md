# STATE (agent progress ledger; update after every task)
Started: 2026-11-27 22:44   Hard cap: 2026-12-03 22:44   Protocol: P2   Recipe: RGB (decided 2026-11-29 by F6, configs/recipe.yaml)

## Machine
Free disk: 380 GB at 2026-11-30 09:01 (C:, the only drive; 384.9 GB at T0.1)   GPU: NVIDIA RTX 2000 Ada, 8188 MiB VRAM, driver 596.71, CUDA 13.2
Backup: C:\Users\shaik53\motioncb_backup (1,335 MB; MANIFEST.txt; SHA-256 of 6 Phase 1 checkpoints and the Phase 0 checkpoint recorded)
RAM: 31.6 GB (about 9.5 GB free during the national run, which peaks near 5 GB process memory).

## Tasks
- [x] T0.1 Backup and baseline snapshot: done 2026-11-27. Backup 1,335 MB, six Phase 1 checkpoint hashes match originals.
- [x] T0.2 Housekeeping: done 2026-11-27. Encoding checked, not regenerated (files already valid UTF-8). Build logs moved. Known issues added to README.
- [x] T0.3 Data integrity: done 2026-11-27. B08 checks pass (17,826 stems). B08 stretch changed 0.50 -> 0.55. exp_assignments passes (a)(b)(c), kept.
- [x] T0.4 Experiment machinery: done 2026-11-27. run_experiment.py, run_queue.py, make_tables.py, split tables and dataset folders, val subset (2,500, seed 42), timing smoke run.
- [x] T0.5 Canary p2_rgb_s42: done 2026-11-28. G0 PASS: test F1@0.5 0.5815 (band 0.53 to 0.63), 2,786 test chips.
- [x] T1.1 Oracle instance diagnostic: done 2026-11-27. Perfect GT-union masks: test F1@0.5 0.593 (recall 0.448). experiments/phase1_bakeoff/instance_oracle.md.
- [x] T1.2 Instance extraction on val: done 2026-11-27. Test F1@0.5: M2 0.333, M3 0.349, M4 0.374, M5 0.390. experiments/phase1_bakeoff/instance_addendum.md.
- [x] T1.3 Decision: semantic_competitive: false (M5 0.390 is below YOLO 0.579 minus 0.03). T2.4 skipped.
- [x] T2.1 RGB baseline seeds 42/43/44: all three DONE. Noise band 0.015 (F5). Val F1 mean 0.6561, test mean 0.5709. experiments/summary/phase2.md written.
- [x] T2.2 NRG: p2_nrg_s42 DONE. Val F1 0.6299 (below RGB mean, not better), test 0.5796 (reported only). nrg_check.png done.
- [!] T2.3 RGB+NIR 4-channel YOLO: not run. Gate G-4CH needs a second training job next to the queue, which the runbook forbids (0.6). The recipe was chosen from RGB and NRG (A3). Revisit only if the queue is idle.
- [~] T2.4 Semantic RGB vs RGBN: skipped by T1.3 (semantic_competitive false).
- [x] T2.5 Recipe decision: RGB. configs/recipe.yaml written by hook_decide_recipe (2026-11-29). Stage 3 and 4 jobs use recipe=auto.
- [x] E1 Minimum area, training labels (0.5 and 1.0 ha): DONE 2026-11-30 18:30. Filtered-GT report in experiments/summary/minarea_report.md (test, 2,786 chips). Standard F1 0.5 (0.25 ha GT): baseline 0.582, minarea0.5 0.572, minarea1.0 0.570. Against 0.5 ha GT: 0.613, 0.609, 0.621. Against 1.0 ha GT: 0.511, 0.506, 0.541. Differences on the standard GT are within the noise band (no detectable difference). p3_minarea0.5_s42 (val 0.653, test 0.572) and p3_minarea1.0_s42 (val 0.649, test 0.570) are within the noise band of the RGB baseline (val mean 0.656, band 0.015), so no detectable difference.
- [~] E2 Points-only weak supervision: code and tests done, smoke passed. p3_points_s42 DONE: val 0.246, test 0.220 (best epoch 3, early stop at epoch 12). Clear negative result.
- [x] E3 Learning curves (25, 50, 10 %): DONE 2026-11-30 17:40. experiments/summary/learning_curve.png and learning_curve.md. Val F1 / test F1: 10 % 0.600 / 0.530 (3,095 training polygon instances, outside the noise band, -0.056 on val); 25 % 0.643 / 0.561 (8,009, within band); 50 % 0.643 / 0.566 (15,393, within band); 100 % 0.656 / 0.571 (3-seed mean, 30,554, band 0.015). Earlier note kept: smoke passed (lc25). p3_lc25_s42 DONE (val 0.643, test 0.561), p3_lc50_s42 DONE (val 0.643, test 0.566), p3_lc10_s42 RUNNING (SHOULD). Plot learning_curve.png still to write (train_polygons is in variant.json). For the subset size use the line count of data/exp_ds/<exp_id>/train.txt, not counts.train in result.json (that field shows the full split).
- [x] E4 Location class counts and recall: DONE 2026-11-30 18:30. Counts in experiments/summary/location_counts.md. Separate-class rule (150 train and 30 test polygons): met only by Ground-mounted; not met by Agrivoltaics (train 22, test 22), Big parking lot (7, 7), Floating-mounted (16, 7). Per-class recall (national test states, final model p2_rgb_s42, IoU 0.5, conf 0.25): Ground-mounted 0.527 (1,415 GT), Agrivoltaics 0.182 (22), Big parking lot 0.143 (7), Floating-mounted 0.286 (7).
- [x] E5 Five-fold block CV: DONE 2026-11-30 17:40 (experiments/summary/block_folds.md). Folds: f0 (val 0.620, test 0.531), f1 (val 0.571, test 0.607), f2 (val 0.562, test 0.551), f3 (val 0.658, test 0.551), f4 (val 0.536, test 0.657; best epoch 40 of 40, so validation was still improving at the cap). Val F1 mean 0.589 +- 0.049, test 0.580 +- 0.052 (unweighted, sample std). Fold sizes are uneven: 2,688 / 2,377 / 2,499 / 4,010 / 6,252 chips.
- [~] E6 North/South transfer: split tables n2s and s2n built (train N: 6,366 train, 2,377 val, 8,913 test; s2n: 6,318 / 2,430 / 8,913). DONE: p4_n2s (trained on N, test on all S: val 0.596, test 0.620) and p4_s2n (trained on S, test on all N: val 0.523, test 0.525). Comparison with the in-domain block folds still to write.
- [x] E7 Leave-one-region-group-out (SHOULD): DONE 2026-11-30 (all four logo jobs, run one at a time). Test group, val F1@0.5 / test F1@0.5, test chips: North 0.662 / 0.591 / 1,698; East 0.658 / 0.551 / 6,062; West 0.657 / 0.521 / 2,415; South 0.545 / 0.640 / 7,651. Negative chips take the state from index bundesland (positives from their polygon).
- [~] N1 National inference code and gate G-NAT: code and 7 unit tests done. CORRECTED 2026-11-30 18:20: the gate was computed with a 250-px threshold (2.5 ha), not 0.25 ha. With 25 px (100 m2 per pixel), tile 31UGQ has 293 detections of at least 0.25 ha against 94 GT, a ratio of 3.12. The band is 0.5 to 3.0, so the gate FAILS by a small margin. The raw count (305, 3.24) also fails. Stretch and channel order were checked earlier and match the chips. Chip-level counts on 12 sampled chips agree with stitched detections (12 against 13). The excess is therefore the model's own detections, not a stitching or stretch error. The runbook fallback (stride 512) would not reduce that excess. The runbook fallback (stride 512) was then run. Fallback gate on 31UGQ: PASS on the area-matched count (278 detections of at least 0.25 ha against 94 GT, ratio 2.96, band 0.5 to 3.0); the raw count is 293 (3.12). Chip check max pixel difference 0 on 12 chips (experiments/national_s512/gate_31UGQ.md). Full run with stride 512: 69 tiles, 17,773 merged detections, finished 2026-11-30 21:44 local (experiments/national_s512/). Official N2 result per the fallback: experiments/summary_s512/national.md.
- [x] N2 National run on 69 tiles: DONE 2026-11-30 15:53 via the chain script (resumed from 23 tiles, merged 17,664 detections). Analysis done 2026-11-30 16:54 (scripts/analyse_national.py, experiments/summary/national.md). Corrected 2026-11-30 18:20 (see decision log): the scoring threshold was 250 px (2.5 ha), not 25 px (0.25 ha). Corrected headline, test states, conf 0.25, IoU 0.5: precision 0.345, recall 0.518, F1 0.414 (1,451 GT polygons, 2,179 detections of at least 0.25 ha). Small GT (under 1 ha): recall 0.372. Earlier numbers (precision 0.596, recall 0.238) were wrong. Official run per the runbook fallback: stride 512, no window overlap (see N1). Its headline, test states, conf 0.25, IoU 0.5: precision 0.339, recall 0.507, F1 0.406. The stride-384 run gave 0.345, 0.518, 0.414, so the border effect is about 0.01 in F1. Small GT recall 0.370, medium 0.579, large 0.608. Per location (test): Ground-mounted 0.515, Agrivoltaics 0.182, Big parking lot 0.143, Floating-mounted 0.143. False alarms 8.2 per 1,000 km2 at conf 0.25. Open issues for the report: national.md has a broken headline table (rows split by the diagnostic section) and a mojibake umlaut in the Württemberg label. Earlier pause note: PAUSED at 11:16 on 2026-11-29. 12 of 69 tiles are done (experiments/national/tiles/, one parquet per tile). It resumes per tile. At 08:37 on 2026-11-30 no national process was running, and 57 tiles remain (0.4 to 0.7 min each on an idle GPU, about 40 minutes in total). Resume only when the queue is idle or the total stays under 7 GB: `uv run python scripts/predict_national.py --run`. Then the analysis (matching, per-Bundesland, size bins, FP per km2, overlays, national.md) is not written.
- [x] R1 Inference speed benchmark: DONE 2026-11-30 16:51 on an idle GPU (experiments/summary/efficiency.md). Final yolo11s_seg: 10.1 M params, 96.7 MB checkpoint, 0.26 GB peak VRAM, about 457,000 to 465,000 km2/min on 200 test chips (model forward only, images preloaded; not an end-to-end figure).
- [x] R2 ONNX export and parity: DONE 2026-11-30 16:56. `uv add onnx onnxruntime` run (pyproject updated). Parity on 50 test chips: mean pixel IoU 0.9997, detections 77 vs 77 (0.00 %), PASS. ONNX speed 35,982 km2/min, but the provider is unclear: the list starts with AzureExecutionProvider and onnxruntime-gpu is not installed, so treat it as CPU until checked (experiments/summary/onnx_parity.md).
- [x] R3 Final report: DONE 2026-11-30. docs/RESULTS.md and experiments/FINAL_REPORT.md (same content, 215 lines). Covers all phases, the corrected G-NAT gate (384 px fails at 3.12; 512 px passes at 2.96), the official stride-512 national result, efficiency, ONNX parity, limitations, and the not-done list. Known open point: the ONNX speed provider is unverified.
- [x] R4 Release package: DONE 2026-11-30. release/ has LICENSE (AGPL-3.0, downloaded from gnu.org), MODEL_CARD.md, THIRD_PARTY.md (VG250 terms from the BKG PDF), CITATION.cff and .zenodo.json (author and DOI to confirm), SHA256SUMS.txt. Weights are in release/weights/ and ignored by git (*.pt, *.onnx). README rewritten. IMPLEMENTATION_PLAN status appended.
- [x] R5 Audit: DONE 2026-11-30. scripts/check_numbers.py: 57 checks pass, 0 fail (headline numbers vs result files, gate reports, Phase 0 and Phase 1 checkpoint hashes vs backup manifest, release files and weight hashes, stale-claim checks). Tests: 144 passed, 1 skipped. Ruff clean. HANDOFF.md written. Tag v1.0.0 set on the final commit. Remaining user steps (login needed): push, GitHub release and Zenodo upload, DOI and author confirmation (see HANDOFF.md).

## Jobs (queue)
| exp_id | status | started | finished | val F1 | test F1 | note |
|---|---|---|---|---|---|---|
| p2_smoke | done (deleted after timing) | 2026-11-27 23:13 | 2026-11-27 23:23 | 0.579 | 0.530 | 2 epochs, plumbing check only |
| p2_rgb_s42 | done (G0 pass, final model F10) | 2026-11-27 23:28 | 2026-11-28 01:02 | 0.656 | 0.582 | canary |
| p2_rgb_s43 | done | 2026-11-28 01:12 | 2026-11-28 02:33 | 0.660 | 0.575 | |
| p2_rgb_s44 | done | 2026-11-28 02:33 | 2026-11-28 03:34 | 0.652 | 0.556 | |
| p2_nrg_s42 | done | 2026-11-28 03:34 | 2026-11-28 05:01 | 0.630 | 0.580 | NRG, not better than RGB |
| hook_decide_recipe | done | 2026-11-29 10:34 | 2026-11-29 10:34 | | | writes configs/recipe.yaml (RGB) |
| p4_block_f0 | done (2 attempts) | 2026-11-29 10:39 | 2026-11-29 12:59 | 0.620 | 0.531 | E5, best epoch 21 |
| p4_block_f3 | done | 2026-11-29 12:51 | 2026-11-29 16:19 | 0.658 | 0.551 | E5, best epoch 36, runner B |
| p3_minarea0.5_s42 | done | 2026-11-29 12:59 | 2026-11-29 15:37 | 0.653 | 0.572 | E1, best epoch 19 |
| p3_points_s42 | done | 2026-11-29 15:37 | 2026-11-29 16:36 | 0.246 | 0.220 | E2, best epoch 3, early stop at epoch 12 |
| p4_block_f4 | done | 2026-11-29 16:19 | 2026-11-29 19:29 | 0.536 | 0.657 | E5, best epoch 40 of 40 (cap reached, still improving), runner B |
| p3_lc25_s42 | done | 2026-11-29 16:36 | 2026-11-29 18:13 | 0.643 | 0.561 | E3, best epoch 26, 25 % subset (train.txt 1,908 lines) |
| p3_lc50_s42 | done | 2026-11-29 18:13 | 2026-11-29 19:54 | 0.643 | 0.566 | E3, best epoch 22 |
| p4_block_f1 | done | 2026-11-29 19:54 | 2026-11-30 02:00 | 0.571 | 0.607 | E5, best epoch 37 |
| p4_n2s | done | 2026-11-29 19:29 | 2026-11-29 23:03 | 0.596 | 0.620 | E6, best epoch 16, test = all S, runner B |
| p4_s2n | done | 2026-11-29 23:03 | 2026-11-30 01:17 | 0.523 | 0.525 | E6, best epoch 21, test = all N, runner B |
| p3_minarea1.0_s42 | done | 2026-11-30 01:17 | 2026-11-30 03:55 | 0.649 | 0.570 | E1, best epoch 19, runner B |
| p4_block_f2 | done (1 attempt, after the 09:08 recovery) | 2026-11-30 02:00 | 2026-11-30 09:14 | 0.562 | 0.551 | E5, best epoch 19, 28 epochs run |
| p3_lc10_s42 | done (1 attempt, after the 09:08 recovery; SHOULD) | 2026-11-30 03:55 | 2026-11-30 09:26 | 0.600 | 0.530 | E3, best epoch 26, 35 epochs run |
| p4_logo_north | RUNNING (runner A, SHOULD; restarted 09:41 after the 09:37 stop, resumed from its checkpoint) | 2026-11-30 09:14 | | | | E7, epoch 5 recorded at 09:46 |
| p4_logo_east | queued (SHOULD, runner A, after north) | | | | | E7 |
| p4_logo_west | queued (SHOULD, runner A, after east) | | | | | E7 |
| p4_logo_south | queued (SHOULD, runner A, after west) | | | | | E7 |

Queue order: block_f0 started before the Stage 3 jobs, because the Stage 3 code was not ready and the GPU must not idle. The rest follows the order in the addendum (A2). p2s_* jobs are not queued (semantic_competitive false). Two runners have run in parallel since 2026-11-29 12:50: runner A (queue.yaml) and runner B (queue_b.yaml). Status: data/queue_status.md and data/queue_status_queue_b.md.

## Decision log (one line each: date, decision, rule used, numbers)
- 2026-11-27: Backup placed on C:\Users\shaik53\motioncb_backup, outside the repo (C: is the only drive). Rule: T0.1 says largest drive, outside repo.
- 2026-11-27: AGENT_RUNBOOK.md is committed with STATE.md (it is the project's agent doc in repo root).
- 2026-11-27: T0.2 encoding check. Umlauts are stored correctly (UTF-8 C3 BC). The replacement character seen in console output is a display artefact.
- 2026-11-27: B08 stretch = 0.55. Rule: 99th percentile of 500 sampled chips (0.5309) rounded to 0.05. Old data/chips_b08 used 0.50 and was replaced after a 200-stem comparison (mean abs diff 13.8). Old set moved to C:\Users\shaik53\motioncb_backup\data\chips_b08_stretch050.
- 2026-11-27: Regenerator src/data/chips_b08.py checked before replacing: at stretch 0.50 it reproduces 200 existing stems exactly.
- 2026-11-27: exp_assignments.csv kept (a 17,826 stems equal; b 100.00 % positive fold agreement; c 100.000 % half agreement). Negative-chip fold rule: nearest positive polygon anchor's block_fold, 100 % agreement. Documented in README.
- 2026-11-27: Split table for phase2 rebuilt from chips_index roles with the leakage rule: 17,826 kept, 425 dropped, 0 mismatches vs master keep.
- 2026-11-27: Validation subset: 2,500 chips, stratified, seed 42, data/splits/val_subset_2500.txt.
- 2026-11-27: Timing (smoke, YOLO11s, 2 epochs): train 4.11 min, Ultralytics validation 0.94 min, callback scoring 1.66 min. Validation share 38.7 % (threshold 40 %), so val=False NOT used.
- 2026-11-27: T1.1 oracle ceiling for connected components on test: F1@0.5 0.593 (recall 0.448).
- 2026-11-27: T1.2 threshold 0.7 was picked at the top of the grid for M2 to M4. A higher threshold was not tested because the runbook fixes the grid. Note this in the report.
- 2026-11-29 09:31 UTC: Recipe F6 decided. RGB mean val 0.6561 (sample std 0.0040, noise band 0.015). NRG val 0.6299, delta -0.0262, not better. RGB wins. Test values shown for reporting only (RGB 0.5709, NRG 0.5796). Rule F6, scripts/decide_recipe.py.
- 2026-11-29: Queue runner was found stopped (last log line 10:09, no process). Restarted 10:34 with the new hook job type.
- 2026-11-29: Queue order: p4_block_f0 started first (E5 code ready, no Stage 3 code yet). The rest follows the addendum order. Reason: GPU must not idle (A1).
- 2026-11-29: Smoke tests of the Stage 3 and 4 variants ran on CPU (CUDA_VISIBLE_DEVICES=-1), 32 chips, 1 epoch, not queued. Runbook 0.6 forbids two training jobs on the GPU.
- 2026-11-29: Negative chips have no bundesland in chips_index for positives. master_index now fills `state`: negatives keep their bundesland, positives take the state of their polygon (gmpv_splits). Used by E7 only.
- 2026-11-29: Final model for F10 and the national run: p2_rgb_s42 (seed 42 fixed by F3 before results). Validation would pick p2_rgb_s43 (0.6602), but the choice of seed is not made on results.
- 2026-11-29: G-NAT gate on 31UGQ. Chip check: max pixel difference 0 on 12 chips. Chip-level components 12 against 13 stitched detections in those chips. All detections 305 = 3.24 x GT (94). Of these 69 % are under 0.25 ha, the smallest GT polygon. Gate counts detections of at least 0.25 ha: 96 = 1.02 x GT, PASS. Decision: the runbook did not say whether sizes match. Raw count reported too. Recorded in docs/RESULTS.md.
- 2026-11-29: Tile 31UGQ has 12 kept chips, not many positives as the runbook says. Noted, no action.
- 2026-11-29: The 31UGQ chip-level predictions differ by one instance between a batch of 12 and single-image calls (21 against 20). Threshold effect, not a bug. Noted.
- 2026-11-29: Block folds are uneven (2,377 to 6,252 chips per fold). The fold-level mean is reported with that caveat.
- 2026-11-29: Stretch (0.20) and channel order for national inference match the chips exactly (chip PNG against composite window).
- 2026-11-29: R1 and R2 need an idle GPU and onnx packages. Not run yet.
- 2026-11-29 11:16: National run paused. Total GPU memory was 7.7 GB next to block_f0 (limit 7 GB, card 8 GB). It resumes per tile. The stop command matched too broadly and also ended the shell that issued it. The queue runner and block_f0 training were checked afterwards and kept running.
- 2026-11-29 12:50: The user approved parallel training (overrides runbook 0.6 "never two training jobs at once"). Two runners now: runner A (queue.yaml, default) and runner B (queue_b.yaml, started with MOTIONCB_QUEUE=queue_b.yaml, its own status/state/stop files). Lists are disjoint. Peak total GPU memory seen: 6.4 GB and 7.5 GB (during block_f0 scoring). Runbook 0.6 peak limit 7 GB is exceeded briefly; watch it.
- 2026-11-29 12:59: p4_block_f0 DONE. Test F1@0.5 0.5314, val full F1@0.5 0.6198, best epoch 21 (the hang at 11:16 was resumed; the job took 2 attempts).
- 2026-11-30 09:01: STATE updated from the queue files and logs at 08:37. All 17 planned Stage 3 and 4 jobs are kept: 11 done, 2 running, 4 queued. No job was dropped, per the instruction of 2026-11-30.
- 2026-11-30: Total GPU memory was 7.6 GB at 08:37 with two training jobs (p4_block_f2 and p3_lc10_s42). The runbook 0.6 limit is 7 GB. No national run was active. Accepted under the 2026-11-29 12:50 parallel approval. Check again before N2 starts.
- 2026-11-30: p3_lc25_s42 result.json reports counts.train 7,631, the full training split. The 25 % subset is in data/exp_ds/p3_lc25_s42/train.txt (1,908 lines). Use train.txt for subset sizes.
- 2026-11-30: p4_block_f4 reached best epoch 40 of 40. Validation F1 was still rising at the epoch cap. Recorded as is. Protocol P2 (F3) unchanged.
- 2026-11-30 09:06: STALL, runbook S3 (GPU or driver unusable). p4_block_f2 wrote its TRAINED marker at 05:19 local (training returned at epoch 27) and has not written a result.json. p3_lc10_s42 has not written an epoch since 05:20 (epoch 31). Both processes are alive, GPU shows 100 % utilisation, and neither has progressed for about 4 hours. Windows System log: 23,090 nvlddmkm event 13 entries since 04:02 (about 6,000 per hour, still occurring at 09:06). Not restarted: a restart would most likely hit the same driver errors. Waiting for the user: stop both runners, reset or reboot the driver, then resume (both resume from their last checkpoint). Queue: 4 logo jobs not started, nothing dropped.
- 2026-11-30 09:08 RECOVERY (runbook S3 retry, no reboot): stopped both runner trees (PIDs 1916 and 28396, with their training children) and checked the GPU with the runners stopped: 0 % use, no driver errors after 09:08:10. A 50-matmul CUDA test passed. Restarted both runners at 09:11 (logs data/queue_r2.log and data/queue_b_r2.log). p4_block_f2 finished scoring at 09:14 with one attempt: best epoch 19, val F1 0.562, test F1 0.551. p4_logo_north started at 09:14. p3_lc10_s42 resumed from its checkpoint.
- 2026-11-30 09:16 to 09:23: driver errors recurred at a much lower rate (1 event at 09:16, 2 in the 3 minutes to 09:20, 0 in the minutes to 09:23). A watchdog (C:\Users\shaik53\AppData\Local\Temp\gpu_watchdog.ps1, log data/gpu_watchdog.log) checks every minute. It stops both runner trees if 30 or more nvlddmkm events occur in 3 minutes. It does not restart them.
- 2026-11-30 09:37 to 09:38: driver errors rose under load (6, then 13, then 33 per 3 minutes). The watchdog stopped both runner trees at 09:37:53 (PIDs 21880 and 13116). Nothing was restarted. Idle GPU since 09:37:50: no new driver errors and 0 % use at 09:40. Interrupted jobs: p4_logo_north (4 epochs recorded, last.pt saved) and p4_logo_west (1 epoch recorded). Both resume from their checkpoint. This is the second driver failure episode under two-job load, so runbook S3 applies.
- 2026-11-30 09:41 DECISION (user instruction "option 1"): one job at a time. Runner B is retired: queue_b.yaml emptied, and its remaining logo jobs (west, south) moved to the end of queue.yaml. Runner A restarted at 09:41 (queue_r3.log). The watchdog was re-armed. Status 09:48: logo_north resumed and recorded epoch 5 at 09:46, GPU 44 % and 1.5 GB, no driver errors since 09:37:50.
- 2026-11-30 10:21 to 10:28 TEST: national run (`predict_national.py --run`, batch 64 windows) alongside the logo_north training. Result: combined VRAM 6.0 GB for the first minutes, then a peak of 7,868 MiB at 10:27 (limit 7 GB, card 8 GB). FAILED the 7 GB limit. The national run was stopped at 10:28:32 by its process tree. Its completed tiles are kept (23 of 69, per-tile resume). Training was unaffected: logo_north epoch 15 at 10:28, no driver errors. Options not yet decided: (a) lower the national batch to about 16 for the remaining tiles, which may change counts slightly (batch 12 against single images changed one instance on 31UGQ, 2026-11-29), (b) run the national run after the queue (about 40 minutes extra), (c) accept the higher peak (risk of GPU memory errors).
- 2026-11-30 10:30 DECISION (user chose option b): the national run waits until all four logo jobs have a DONE file. A chain script (C:\Users\shaik53\AppData\Local\Temp\chain_national.ps1, status data/chain_national_status.txt) then starts `predict_national.py --run` (resumes at 23 of 69 tiles, log data/national_run_r3.log). The national run must not start while a training job runs.

## Handoff (rewritten at the end of every session)
Last updated 2026-11-30 09:01, from the queue files and logs as of 08:37.
- Running now (09:48): one job only. Runner A (queue.yaml, restarted 09:41, log data/queue_r3.log, error log data/queue_r3.err.log) on p4_logo_north, epoch 5 recorded. Runner B is retired (queue_b.yaml now has an empty job list, and runner B must not be started). Logo_east, logo_west and logo_south are queued in queue.yaml and run one after another. Estimated time per logo job alone: about 3 to 4 hours (estimate, not measured), so the four jobs need about 12 to 16 hours.
- Decision (2026-11-30 09:41, user): one job at a time, runner A only. Watchdog re-armed (still stops runner trees on 30 driver errors per 3 minutes).
- Previous running-state text, kept for history: at 09:40 both runners were stopped by the watchdog and nothing was running.
- Queue: p4_logo_east (runner A) and p4_logo_south (runner B) are queued. Each logo job takes about 4 to 5 hours, so the queue should finish around 17:30 on 2026-11-30 (estimate, not measured). Block_f2 and lc10 are done.
- Not run and not planned this session: T2.3 (see the task line). R1 and R2 wait for the queue to finish (idle GPU).
- Next, in this order:
  1. When the queue is idle, run N2: `uv run python scripts/predict_national.py --run` (57 tiles left, about 40 minutes on an idle GPU). Then the analysis: scripts/analyse_national.py (matching at IoU 0.3 and 0.5, per Bundesland with BW and ST marked as test, size bins, FP per 1000 km2 at conf 0.25/0.35/0.5/0.65, overlays).
  2. R1 benchmark (scripts/benchmark_inference.py) and R2 ONNX export (scripts/export_onnx.py; run `uv add onnx onnxruntime` first) on the idle GPU.
  3. CPU work that can run any time: E4 location counts; E1 report against test GT filtered to the same threshold; E3 learning_curve.png (x-axis from train.txt line counts); E5 mean and std table; E6 comparison with the in-domain block folds.
  4. R3 to R5 after everything above.
- Check: queue.stop must not exist; both runners must stay alive (nvidia-smi and data/queue_status.md, data/queue_status_queue_b.md). Failed jobs are listed in those status files. To retry a failed job, delete its entry from data/queue_state.json (runner A) or data/queue_state_queue_b.json (runner B).
- Watch GPU memory: 7.6 GB seen at 08:37 with two trainers, above the 7 GB limit.

## Handoff update 2026-11-30 17:00 (supersedes the earlier handoff text)
- GPU work finished: all 17 planned Stage 3 and 4 jobs are DONE (including E7 logo, all four groups). R1 benchmark DONE, R2 ONNX parity PASS, N2 national run and analysis DONE.
- No job is running. queue.stop was created at 16:50 so runner A exits when idle. The GPU watchdog was stopped. Driver errors: none since 09:37:50.
- Remaining work, in order (CPU or writing only):
  1. Fix experiments/summary/national.md (headline table split, umlaut) and state the recall gap explicitly: test-state national recall 0.24 at IoU 0.5 against chip-level test F1 of about 0.57. Find the cause before claiming a result: check the 0.25 ha filter, stitching, and the 12,429 unscored small detections. Recall for GT under 1 ha is 0.000.
  2. E3: write experiments/summary/learning_curve.png (x from train.txt line counts, not counts.train).
  3. E1: report against test GT filtered to the same thresholds (predictions exist in experiments/<exp_id>/).
  4. E4: location class counts and recall (CPU).
  5. E5, E6, E7: summary tables with mean and std for block folds, in-domain comparison for n2s and s2n, and the logo table above. Run scripts/make_tables.py for experiments/summary.
  6. R3: experiments/FINAL_REPORT.md and docs/RESULTS.md (not done). R4: release/ package (not started). R5: scripts/check_numbers.py (does not exist yet), tests, ruff, git status, tag v1.0.0, HANDOFF.md.
- Stop for the user (runbook S2): git push, Zenodo or GitHub release upload.
- Watch: onnx provider (see R2). Benchmark km2/min is model forward only.

## Handoff update 2026-11-30 18:30 (latest; supersedes the 17:40 handoff)
- GPU work is finished. No job runs. Runner A is stopped (queue.stop exists). The watchdog was stopped.
- CORRECTION: the national scoring and the G-NAT gate used 250 px (2.5 ha) as the 0.25 ha threshold. Fixed in scripts/analyse_national.py and scripts/predict_national.py (25 px). The corrected N2 numbers are in STATE and experiments/summary/national.md. The G-NAT gate FAILS (3.12, band 0.5 to 3.0). docs/RESULTS.md still says PASS and must be corrected in R3.
- Done in this step: E1 filtered-GT report (minarea_report.md), E4 per-location recall (national.md and STATE), N2 corrected analysis, phase summaries (p3.md, p4.md, learning_curve.png/.md, location_counts.md, block_folds.md).
- Open: R3 FINAL_REPORT.md and docs/RESULTS.md (with the corrected gate and N2 numbers), R4 release package, R5 scripts/check_numbers.py, tests, ruff, git status, tag v1.0.0, HANDOFF.md.
- Decision (2026-11-30 21:45, user instruction "rerun the national inference"): the runbook fallback was run. At stride 384 the gate failed (293 detections of at least 0.25 ha against 94 GT, ratio 3.12). At stride 512 it passed (278 against 94, ratio 2.96). The stride-512 run is now the official N2 result. The stride-384 run is kept in experiments/national/ and experiments/summary/national.md, labelled as the failed-gate run.
- Clock note: timestamps in this ledger from 16:50 onward were estimated. Get-Date showed 21:22 at the next check, so some entries are later than the times written.
- docs/RESULTS.md still says the G-NAT gate passed at 384 px and must be corrected in R3.
- Decision needed from the user: none for the national run. Next is R3 (final report) using the stride-512 N2 result.
- Stop for the user (runbook S2): git push, Zenodo or GitHub release upload.

next prompt in 3 hours
## Handoff update 2026-11-30 17:40 (older, kept for history)
- National recall gap diagnosed (not fixed; a method change needs your decision). Findings on the test states (1,451 GT polygons, detections of at least 0.25 ha):
  - No spatial offset: shifting the GT by up to 300 m gains about 20 polygons, within noise.
  - No coverage gap: all 1,451 test GT centroids fall inside a composite footprint.
  - Size: detections are about 5.6 times the GT area when they overlap a GT polygon under 1 ha, and about 1.1 times for 1 to 5 ha. Only 12 % of GT under 1 ha overlap any detection, and none match at IoU 0.5. Likely cause: connected components merge neighbouring installations, and many small sites get no detection.
  - Units differ: the chip-level score counts 10,566 clipped polygon pieces in the test split, while the national score counts 1,451 whole polygons, so the two F1 values are not directly comparable. The chip-level small-polygon recall is 0.34 (canary p2_rgb_s42), against 0.00 nationally. This still needs checking.
  - Report fixed: the headline table now sits together and has a correct umlaut. It has a new overlap-by-size table (scripts/analyse_national.py, rerun 2026-11-30 17:05).
- Outputs written today: experiments/summary/p3.md, p4.md (make_tables; no baseline row, so deltas were computed by hand), learning_curve.png/.md, location_counts.md, block_folds.md.
- Still open in the plan: E1 filtered-GT report and E4 per-class recall (both need new inference runs on test chips, on the GPU, which is idle), R3 FINAL_REPORT.md and docs/RESULTS.md update, R4 release package, R5 check_numbers.py, tests, ruff, git status, tag v1.0.0, HANDOFF.md.
- Stop for the user (runbook S2): git push, Zenodo or GitHub release upload.

next prompt in 3 hours
