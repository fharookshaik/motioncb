# STATE (agent progress ledger; update after every task)
Started: 2026-11-27 22:44   Hard cap: 2026-12-03 22:44   Protocol: P2   Recipe: RGB (until T2.5)

## Machine
Free disk: 384.9 GB (C:, the only drive)   GPU: NVIDIA RTX 2000 Ada, 8188 MiB VRAM, driver 596.71, CUDA 13.2 (idle at T0.1)
Backup: C:\Users\shaik53\motioncb_backup (1,335 MB; MANIFEST.txt; SHA-256 of 6 Phase 1 checkpoints and the Phase 0 checkpoint recorded)

## Tasks
- [x] T0.1 Backup and baseline snapshot: done 2026-11-27. Backup 1,335 MB, six Phase 1 checkpoint hashes match originals.
- [x] T0.2 Housekeeping: done 2026-11-27. Encoding checked, not regenerated (files already valid UTF-8, split_summary matches master 24/24 rows, comparison.md matches csv). Build logs moved. Known issues added to README.
- [x] T0.3 Data integrity: done 2026-11-27. B08 checks pass (17,826 stems, 0 header problems, 0 all-zero). B08 stretch changed 0.50 -> 0.55 (p99 0.5309 rounded). exp_assignments passes (a)(b)(c), kept.
- [x] T0.4 Experiment machinery: done 2026-11-27. run_experiment.py, run_queue.py, make_tables.py, split tables and dataset folders, val subset (2,500, seed 42), timing smoke run (p2_smoke, deleted after measuring).
- [x] T0.5 Canary p2_rgb_s42: done 2026-11-28. G0 PASS: test F1@0.5 0.5815 (band 0.53 to 0.63), 2,786 test chips. Best epoch 21, stopped at 30 (patience 8). Full val F1@0.5 0.656. Wall time about 2 h (train 81 min, Ultralytics val 9 min, scoring 29 min).
- [x] T1.1 Oracle instance diagnostic: done 2026-11-27. Perfect GT-union masks through the Phase 1 instance step: test F1@0.5 0.593 (recall 0.448), val F1@0.5 0.718 (recall 0.585). Report: experiments/phase1_bakeoff/instance_oracle.md.
- [x] T1.2 Instance extraction on val: done 2026-11-27. Threshold 0.3 to 0.7 and watershed (distance 5, 8, 12; h 0.3, 0.5) for M2 to M5. Chosen on val: thr0.7 for all four (edge of grid). Watershed never beat the best threshold on val. Test F1@0.5 chosen: M2 0.333, M3 0.349, M4 0.374, M5 0.390 (Phase 1 baseline 0.326, 0.340, 0.368, 0.387). Report: experiments/phase1_bakeoff/instance_addendum.md.
- [x] T1.3 Decision: semantic_competitive: false. Best semantic model M5 test F1@0.5 0.390 is below YOLO11s 0.579 minus 0.03 (0.549). T2.4 is skipped. Semantic models: pixel-good (pixel IoU about 0.6 to 0.7), instance-limited.
- [~] T2.1 RGB baseline seeds 42/43/44: s42 done, s43 running, s44 queued. Noise band pending.
- [~] T2.2 NRG: images built (data/yolo_nrg, 17,826 PNG + linked labels, channel check passed on 50 chips, experiments/summary/nrg_check.png looks right). Job p2_nrg_s42 queued after the RGB seeds.
- [ ] T2.3 RGB+NIR 4-channel YOLO (SHOULD, gate G-4CH, time-box 3 h)
- [ ] T2.4 Semantic RGB vs RGBN (SHOULD, only if semantic_competitive)
- [ ] T2.5 Recipe decision (configs/recipe.yaml), append Stage 3-4 jobs
- [ ] E1 Minimum area training labels (0.5, 1.0 ha)
- [ ] E2 Points-only weak supervision (p3_points_s42)
- [ ] E3 Learning curves 10/25/50 percent (learning_curve.png)
- [ ] E4 Location class counts and recall (no training)
- [ ] E5 Five-fold block CV (p4_block_f0..f4)
- [ ] E6 North/South transfer (p4_n2s, p4_s2n)
- [ ] E7 Leave-one-region-group-out (SHOULD, last in queue)
- [ ] N1 National inference code and gate G-NAT (tile 31UGQ)
- [ ] N2 National run on 69 tiles and error analysis
- [ ] R1 Inference speed and size benchmark (efficiency.md)
- [ ] R2 ONNX export and parity
- [ ] R3 Final report (FINAL_REPORT.md, docs/RESULTS.md)
- [ ] R4 Release package (release/, README rewrite, IMPLEMENTATION_PLAN status)
- [ ] R5 Audit (check_numbers.py), tag v1.0.0, HANDOFF.md

## Jobs (queue)
| exp_id | status | started | finished | val F1 | test F1 | note |
|---|---|---|---|---|---|---|
| p2_smoke | done (deleted after timing) | 2026-11-27 23:13 | 2026-11-27 23:23 | 0.579 | 0.530 | 2 epochs, plumbing check only, not a result |
| p2_rgb_s42 | done (G0 pass) | 2026-11-27 23:28 | 2026-11-28 01:02 | 0.656 | 0.582 | canary |

## Decision log (one line each: date, decision, rule used, numbers)
- 2026-11-27: Backup placed on C:\Users\shaik53\motioncb_backup, outside the repo (C: is the only drive). Rule: T0.1 says largest drive, outside repo.
- 2026-11-27: AGENT_RUNBOOK.md is committed with STATE.md (it is the project's agent doc in repo root).
- 2026-11-27: T0.2 encoding check. Umlauts are stored correctly (UTF-8 C3 BC). The replacement character seen in console output is a display artefact. Rule: runbook says verify, so no master or report rewrite was needed.

- 2026-11-27: B08 stretch = 0.55. Rule: 99th percentile of 500 sampled chips (0.5309) rounded to 0.05. Old data/chips_b08 used 0.50 (implied stretch 0.4999999). Replaced: 200-stem comparison mean abs diff 13.8 grey levels (>= 2, so the runbook rule replaces the set). Old set moved to C:\Users\shaik53\motioncb_backup\data\chips_b08_stretch050.
- 2026-11-27: Regenerator src/data/chips_b08.py checked before replacing: at stretch 0.50 it reproduces 200 existing stems exactly (mean abs diff 0.0). Sample is drawn from all splits, no labels used (unsupervised normalisation).
- 2026-11-27: exp_assignments.csv kept (a 17,826 stems equal; b 100.00 % positive fold agreement; c 100.000 % half agreement). Negative-chip fold rule found: nearest positive polygon anchor's block_fold, 100 % agreement. Rule documented in README. No regeneration.

- 2026-11-27: T0.3 B08 stretch 0.55 and exp_assignments kept (see T0.3 line).
- 2026-11-27: Split table for phase2 rebuilt from chips_index roles with the leakage rule: 17,826 kept, 425 dropped, 0 mismatches vs master keep (scripts/check_phase2_split.py). Master files untouched.
- 2026-11-27: Validation subset: 2,500 chips, stratified by positive/negative ratio, seed 42, saved to data/splits/val_subset_2500.txt. Used by Ultralytics per-epoch validation and by the object-F1 callback.
- 2026-11-27: Per-experiment dataset: hard links to data/yolo_p1 PNGs and labels, absolute paths in train.txt, val.txt (subset), full_val.txt, test.txt. Ultralytics uses val.txt, so its own per-epoch validation runs on the subset too.
- 2026-11-27: Timing (smoke, YOLO11s, 2 epochs): train 4.11 min total (about 2.1 min per epoch), Ultralytics validation 0.94 min, callback scoring 1.66 min. Validation share 38.7 % over both epochs (32 % in the second epoch). Rule threshold 40 %, so val=False was NOT tested or used.
- 2026-11-27: Projection (30 epochs, about 3.4 min per epoch including validation): 24 runs across all tiers = about 41 GPU hours. MUST-only 16 runs = about 27 hours. Under the 6-day cap (144 h). No cut needed.
- 2026-11-27: Ultralytics epoch_time includes its own validation, so resources.csv train_seconds subtracts ultra_val_seconds (timed with on_val_start/on_val_end).

- 2026-11-27: T1.1 oracle ceiling for connected components on test: F1@0.5 0.593 (recall 0.448). Perfect masks still give this ceiling, so the instance step limits the result.

- 2026-11-27: T1.2 threshold 0.7 was picked at the top of the grid for M2 to M4. A higher threshold was not tested because the runbook fixes the grid. Note this in the report.
- 2026-11-27: Recomputed Phase 1 baseline (threshold 0.5) matches comparison.csv within 0.0002 (float16 cache). Probability cache deleted after the stage (19.9 GB).

## Handoff (last 5 lines, rewritten at the end of every session: what is running, what is next, what to check)
- Running: queue (restarted 2026-11-28 01:12) on p2_rgb_s43. Then p2_rgb_s44, then p2_nrg_s42 (recipe NRG, source data/yolo_nrg). Status: data/queue_status.md.
- Timing per RGB run: about 2 h (30 epochs with early stop). Projection for the rest: about 20 runs x 2 h, so about 40 GPU hours. Cap is 2026-12-03 22:43.
- Next: when s43 and s44 finish, compute the noise band (make_tables.py --phase p2 --baseline p2_rgb). Then decide recipe after NRG (T2.5). T2.3 (RGB+NIR 4-channel YOLO gate) is code work on CPU while the GPU runs.
- Check: queue.stop must not exist while the queue should run.
