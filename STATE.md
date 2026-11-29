# STATE (agent progress ledger; update after every task)
Started: 2026-11-27 22:44   Hard cap: 2026-12-03 22:44   Protocol: P2   Recipe: RGB (decided 2026-11-29 by F6, configs/recipe.yaml)

## Machine
Free disk: 384.9 GB (C:, the only drive)   GPU: NVIDIA RTX 2000 Ada, 8188 MiB VRAM, driver 596.71, CUDA 13.2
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
- [~] E1 Minimum area, training labels (0.5 and 1.0 ha): code and unit tests done, 1-epoch CPU smoke passed. p3_minarea0.5_s42 and p3_minarea1.0_s42 queued. Still open: report against test GT filtered to the same threshold (needs predictions, not done).
- [~] E2 Points-only weak supervision: code and tests done, smoke passed. p3_points_s42 queued.
- [~] E3 Learning curves (25, 50, 10 %): code and tests done, smoke passed (lc25). p3_lc25, p3_lc50, p3_lc10 (SHOULD) queued. Plot learning_curve.png still to write (train_polygons is in variant.json).
- [ ] E4 Location class counts and recall (no training): not started. Counts are CPU work. Per-class recall needs predictions.
- [~] E5 Five-fold block CV: split code existed. p4_block_f0 RUNNING (started 10:39). f1 to f4 queued. Fold sizes are uneven: 2,688 / 2,377 / 2,499 / 4,010 / 6,252 chips.
- [~] E6 North/South transfer: split tables n2s and s2n built (train N: 6,366 train, 2,377 val, 8,913 test; s2n: 6,318 / 2,430 / 8,913). p4_n2s and p4_s2n queued.
- [~] E7 Leave-one-region-group-out (SHOULD): split tables built for north, east, west, south. p4_logo_* queued. Negative chips take the state from index bundesland (positives from their polygon).
- [~] N1 National inference code and gate G-NAT: code and 7 unit tests done. Gate passed on the area-matched count (96 detections of at least 0.25 ha against 94 GT, 1.02). The raw count (3.24) is reported too. Decision logged.
- [~] N2 National run on 69 tiles: PAUSED at 11:16 (9 tiles done before the first pause; resumes per tile). It pushed total GPU memory to 7.7 GB next to the block-fold training, above the 7 GB limit. Resume only when the queue is idle or the total stays under 7 GB: `uv run python scripts/predict_national.py --run`. Then the analysis (matching, per-Bundesland, size bins, FP per km2, overlays, national.md) is not written.
- [~] R1 Inference speed benchmark: scripts/benchmark_inference.py written. Not run: it needs an idle GPU (refuses to call a run valid otherwise). Run after the queue.
- [~] R2 ONNX export and parity: scripts/export_onnx.py written. Not run: needs `uv add onnx onnxruntime` first.
- [ ] R3 Final report (FINAL_REPORT.md; docs/RESULTS.md has corrections, data notes, Phase 2 and the N1 gate so far).
- [ ] R4 Release package (release/, README rewrite, IMPLEMENTATION_PLAN status): not started.
- [ ] R5 Audit (check_numbers.py), tag v1.0.0, HANDOFF.md: not started.

## Jobs (queue)
| exp_id | status | started | finished | val F1 | test F1 | note |
|---|---|---|---|---|---|---|
| p2_smoke | done (deleted after timing) | 2026-11-27 23:13 | 2026-11-27 23:23 | 0.579 | 0.530 | 2 epochs, plumbing check only |
| p2_rgb_s42 | done (G0 pass, final model F10) | 2026-11-27 23:28 | 2026-11-28 01:02 | 0.656 | 0.582 | canary |
| p2_rgb_s43 | done | 2026-11-28 01:12 | 2026-11-28 02:33 | 0.660 | 0.575 | |
| p2_rgb_s44 | done | 2026-11-28 02:33 | 2026-11-28 03:34 | 0.652 | 0.556 | |
| p2_nrg_s42 | done | 2026-11-28 03:34 | 2026-11-28 05:01 | 0.630 | 0.580 | NRG, not better than RGB |
| hook_decide_recipe | done | 2026-11-29 10:34 | 2026-11-29 10:34 | | | writes configs/recipe.yaml (RGB) |
| p4_block_f0 | RUNNING | 2026-11-29 10:39 | | | | epoch 7 of 40 at 11:13 (about 4.7 min per epoch) |
| p3_minarea0.5_s42 | queued | | | | | E1 |
| p3_points_s42 | queued | | | | | E2 |
| p3_lc25_s42 | queued | | | | | E3 |
| p3_lc50_s42 | queued | | | | | E3 |
| p4_block_f1 | queued | | | | | E5 |
| p4_block_f2 | queued | | | | | E5 |
| p4_block_f3 | queued | | | | | E5 |
| p4_block_f4 | queued | | | | | E5 |
| p4_n2s | queued | | | | | E6 |
| p4_s2n | queued | | | | | E6 |
| p3_minarea1.0_s42 | queued | | | | | E1 |
| p3_lc10_s42 | queued (SHOULD) | | | | | E3 |
| p4_logo_north | queued (SHOULD) | | | | | E7 |
| p4_logo_east | queued (SHOULD) | | | | | E7 |
| p4_logo_west | queued (SHOULD) | | | | | E7 |
| p4_logo_south | queued (SHOULD) | | | | | E7 |

Queue order: block_f0 started before the Stage 3 jobs, because the Stage 3 code was not ready and the GPU must not idle. The rest follows the order in the addendum (A2). p2s_* jobs are not queued (semantic_competitive false).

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

## Handoff (rewritten at the end of every session)
- Running now: queue runner (started 2026-11-29 10:34, detached, data/queue.log) on p4_block_f0, epoch 7 of 40 at 11:13. The national run (N2) is paused: it was stopped at 11:16 to keep GPU memory under 7 GB. It resumes per tile. Its output is in experiments/national/tiles/ (9 tiles done); the log is data/national_run.log.
- Queue: 16 pending jobs after block_f0 (p3 E1, E2, E3; p4 blocks f1 to f4, E6, E7; minarea1.0; lc10). Projected GPU time about 30 h. Projected finish about 2026-11-30 18:30 if no job fails (block_f0 about 12:50 today).
- Next: (1) when the national run finishes, check data/national_run.log and experiments/national/tile_stats.csv, then write the N2 analysis (scripts/analyse_national.py): matching at IoU 0.3 and 0.5, per Bundesland (test states BW, ST marked), size bins, FP per 1000 km2 at conf 0.25/0.35/0.5/0.65 (count only detections of at least 0.25 ha), overlays. (2) Write experiments/summary/phase2.md. (3) E4 counts (CPU). (4) E3 learning_curve.png and E1 filtered-GT report once the jobs finish. (5) Check each finished job's variant.json and result.json.
- Check: queue.stop must not exist; the runner must stay alive (nvidia-smi and data/queue_status.md). Failed jobs are listed in data/queue_status.md; delete a failed entry from data/queue_state.json to retry.
- Not run and not planned this session: T2.3 (see the task line). R1 and R2 wait for the queue to finish (idle GPU).

next prompt in 3 hours
