# STATE (agent progress ledger; update after every task)
Started: 2026-11-27 22:44   Hard cap: 2026-12-03 22:44   Protocol: P2   Recipe: RGB (until T2.5)

## Machine
Free disk: 384.9 GB (C:, the only drive)   GPU: NVIDIA RTX 2000 Ada, 8188 MiB VRAM, driver 596.71, CUDA 13.2 (idle at T0.1)
Backup: C:\Users\shaik53\motioncb_backup (1,335 MB; MANIFEST.txt; SHA-256 of 6 Phase 1 checkpoints and the Phase 0 checkpoint recorded)

## Tasks
- [x] T0.1 Backup and baseline snapshot: done 2026-11-27. Backup 1,335 MB, six Phase 1 checkpoint hashes match originals.
- [x] T0.2 Housekeeping: done 2026-11-27. Encoding checked, not regenerated (files already valid UTF-8, split_summary matches master 24/24 rows, comparison.md matches csv). Build logs moved. Known issues added to README.
- [ ] T0.3 Data integrity: check_chips_b08 + src/data/chips_b08.py, verify exp_assignments.csv
- [ ] T0.4 Experiment machinery (run_experiment, queue, make_tables, val subset) and timing smoke run
- [ ] T0.5 Canary p2_rgb_s42 (gate G0: test F1@0.5 in [0.53, 0.63], 2,786 test chips)
- [ ] T1.1 Oracle instance diagnostic (instance_oracle.md)
- [ ] T1.2 Better instance extraction on val (instance_addendum.md)
- [ ] T1.3 Decision: semantic_competitive flag
- [ ] T2.1 RGB baseline seeds 42/43/44 and noise band (phase2.md)
- [ ] T2.2 NRG variant p2_nrg_s42 (nrg_check.png)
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

## Decision log (one line each: date, decision, rule used, numbers)
- 2026-11-27: Backup placed on C:\Users\shaik53\motioncb_backup, outside the repo (C: is the only drive). Rule: T0.1 says largest drive, outside repo.
- 2026-11-27: AGENT_RUNBOOK.md is committed with STATE.md (it is the project's agent doc in repo root).
- 2026-11-27: T0.2 encoding check. Umlauts are stored correctly (UTF-8 C3 BC). The replacement character seen in console output is a display artefact. Rule: runbook says verify, so no master or report rewrite was needed.

## Handoff (last 5 lines, rewritten at the end of every session: what is running, what is next, what to check)
- Nothing running. T0.1 and T0.2 complete. Next: T0.3 (B08 chips check and generator, exp_assignments check).
