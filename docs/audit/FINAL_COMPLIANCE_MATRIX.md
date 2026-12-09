# Final compliance matrix — CSE437 Project 5 (Retail Shelf Planogram Compliance, Open-Set SKU Recognition)

Audit: 2026-11-15, Windows PC (RTX 3050 Laptop GPU, i5-11400H). Official results = `E:\CV\work\results_v2`
(after the audit fixes, see `CORRECTIONS_LOG.md`). Paths are relative to `E:\CV\cse437-p5-shelf-audit` (code)
or `E:\CV\work` (results/audit) unless absolute. Status meanings: **PASS** = directly verified; **PARTIAL** =
implemented but incomplete or not fully verifiable; **FAIL** = not satisfied; **NOT MEASURED** = evidence unavailable.

**Update 2026-12-07** (final deliverables): the project folder is now `D:\CV` (every `E:\CV` path below is
now under `D:\CV`); the author confirmed a **single-student project**; the report was finalised and compiled
(8 pages), the AI-usage log completed, new archives built. No result changed.

**Update 2026-12-09:** the code is on GitHub (public), see C10. No status and no result changed.

**Totals (27 requirements, 2026-12-07): PASS 20 (F1–F7, A1–A3, A5, C4–C9, C11, C12, C14), PARTIAL 4 (C2, C3, C10,
C13), FAIL 2 (A4, C1), NOT MEASURED 1 (A6 on T4).**
Changes since 2026-11-15: C12 PARTIAL → PASS (final report); C1 NOT MEASURED → FAIL (one student instead of 2–3).

## Functional requirements

| Req | Status | Evidence | Explanation |
|---|---|---|---|
| F1 class-agnostic detector, SKU-110K fine-tune, hi-res/tiled inference | **PASS** | `E:\CV\sku110k_yolo11s.pt` (`results_v2\detector_checkpoint.json`: 1 class, single_cls, SKU-110K yaml, 17 ep.); `shelfaudit/detector.py` (single / multiscale / tiled); `results_v2\tuning_validation.json` → `detector_mode` | YOLO11s fine-tuned from COCO weights on the SKU-110K train split only. Multiscale 320+640 chosen on validation; tiled mode implemented and compared. |
| F2 retrieval, no classifier retraining; local features, CNN, ViT/VLM, k-NN; accuracy + crop latency + index memory each | **PASS** | `local_features.py:101-128` (ORB, ratio 0.75, RANSAC), `features.py` (ResNet-50, DINOv2 ViT-S/14, CLIP ViT-B/32, frozen), `gallery.py` (k-NN); `results_v2\summary.md` recognition table (top-1/5, index MB, crop ms GPU/CPU, 100 runs) | SIFT implemented but not evaluated (ORB is the classical method). Per-crop latency added to the summary in this audit. |
| F3 open-set rejection by threshold (+ optional geometric re-ranking) | **PASS** | `openset.py`, `recognizer.py:196-211`, `tuned.yaml` thresholds (validation) | Threshold on a margin confidence. The optional *geometric* re-ranking is not integrated; colour re-ranking is (`colour.py`). |
| F4 rows, left-to-right order, sequence alignment, 4 statuses, compliance % | **PASS** | `rows.py` (chain grouping), `planogram.py` (Needleman-Wunsch, statuses, compliance %), `tests/test_core.py` (perfect observer, 2,000 planograms) | Extra detections are reported separately. |
| F5 seeded swap/remove/insert injection at 10–20 %, known answers | **PASS** (fixed) | `violations.py`; `audit\reproduction\F5_injection.json` (250/250 within 10.0–20.0 %, 0 truth problems); `test_injection_rate_stays_in_range` | v1 had 46/250 injections outside 10–20 % (rounding). Fixed, then re-tuned and re-evaluated (v2). |
| F6 add a SKU with one indexing command, no retraining | **PASS** | `cli.py add-sku`; `audit\viva\viva_log.txt` (remove 2 → add 2, 5.8 s each including model load, index restored within 2·10⁻⁷) | |
| F7 annotated images + JSON/CSV reports | **PASS** | `results_v2\examples\*_annotated.jpg`, `*_report.json`, `*_report.csv` (all parse); `audit\viva\*\`; report Fig. 7 (annotated audit + per-slot table) | Cosmetic: labels of adjacent boxes can overlap / be cut off. |

## Acceptance criteria (all on test data)

| Req | Status | Measured (v2) | Evidence | Explanation |
|---|---|---|---|---|
| A1 SKU-110K test (≥ 500 imgs) mAP@0.5 ≥ 0.80 | **PASS** | **0.937** on **599** official-test images (mAP50-95 0.584) | `results_v2\detector.json`; independent 0.9325 (`audit\reproduction\A1.json`) | 600-image seeded subset of the official test split; `test_274.jpg` truncated and skipped by the validator. Not the validation mAP (0.937 by coincidence; mAP50-95 differs: 0.584 vs 0.593). |
| A2 GP-180 test proposal recall ≥ 85 % @ IoU 0.5 | **PASS** | **97.1 %** (639/658) | `results_v2\detector.json`; independent identical (`A2.json`) | 50 test images, conf 0.15 and mode chosen on validation. |
| A3 GT crops: top-1 ≥ 65 %, top-5 ≥ 85 % | **PASS** | **80.5 % / 97.0 %** (658 crops, 3,286-product gallery) | `results_v2\recognition.json`; independent identical (`A3_A4.json`) | |
| A4 ≥ 70 % unknown rejected, known drop ≤ 5 pp | **FAIL (MISS)** | **40.3 %** rejected (134 unknown crops); drop **4.4 pp** | `results_v2\recognition.json`; independent identical | The drop criterion is met; rejection is far below target. An oracle test threshold would reach only 44.8 %, so the gap is in the method. Gap analysis: `results_v2\failures\failures.md` (80 unknowns accepted as sibling variants), `REMAINING_GAPS.md` #2. |
| A5 ≥ 80 % violations detected, ≤ 10 % false alarms | **PASS** | **82.1 %** of 504; **8.2 %** of 2,969 unchanged slots | `results_v2\compliance.json`; fresh re-run identical (`A5.json`) | Swaps are the weak kind (60.5 %). v1 (before the F5 fix): 82.5 % / 8.2 %. |
| A6 ≤ 5 s/image on **T4**, CPU time, new SKU ≤ 30 s | **NOT MEASURED** (T4) | RTX 3050 Laptop: mean 0.38 s, p95 0.54 s; CPU i5-11400H: mean 1.96 s, p95 3.11 s; new SKU 0.13 s GPU / 0.49 s CPU (100-run check: 0.12 / 0.47 s) | `results_v2\latency.json`, `audit\reproduction\add_sku_latency_100runs.json` | CPU time and new-SKU time are reported. **No T4 measurement exists;** the RTX 3050 numbers are not T4 numbers. |

## Common requirements

| Req | Status | Evidence | Explanation |
|---|---|---|---|
| C1 team 2–3, one project, AI permitted | **FAIL** (deviation) | report, "Author contribution"; `docs/AI_USAGE_LOG.md` | **Single-student project** (Saif Ahmed Digonto, confirmed 2026-12-07); the brief asks for teams of 2–3. One project; AI use permitted and logged. Whether a single-student team is accepted is the instructor's decision. |
| C2 public datasets; URL, version, download date in README; licences | **PARTIAL** | `README.md` → "Dataset provenance (C2)"; `audit\DATASET_PROVENANCE_AUDIT.md` | Added in this audit. Versions are "not stated" by two sources. Grocery Products download date = file-save date only. The official GP-180 zip was unreachable; its annotations come from inside the Grocery Products archive. |
| C3 training ≤ 3 GPU-h (detector ≤ 2), exact hardware | **PARTIAL** | checkpoint `train_results.time` = 6,139 s = **1.705 h**, one session; `results_v2\latency.json` hardware; `nvidia_smi_local.txt` | Budget verified. Local hardware is exact. Reconstructed training record (architecture, config, optimizer, 17 epochs, final train/val metrics, curves) in `E:\CV\work\runs\detector\` (repo: `docs/training_record/`), labelled as reconstruction. The training GPU ("Tesla T4 (Colab)") and Colab torch/CUDA versions rest on the author's record; the checkpoint does not store them and the original Colab log/Drive record is not on the PC. Local GPU time was inference only (tuning ≈ 4 min, evaluation ≈ 30 min). |
| C4 fixed splits + SHA-256 committed before tuning; validation-only selection | **PASS** (with disclosed caveat) | `audit\evidence_git_history.json`: all 7 lists + `SHA256SUMS.txt` in the first commit (2026-11-14 15:32 +06:00), unchanged since, byte-identical to disk; tuning 2026-11-15 18:41; `evaluate.run_tune` reads `gp180_val` only | Caveat (AI log #10, #14): smoke-test **test** numbers were seen during development before the open-set rule families were added. Disclose it in the report. |
| C5 classical non-DL baseline vs main method, same test set | **PASS** | `results_v2\recognition.json` → `orb` vs `fusion` (same 658 crops, same open-set protocol) | ORB 74.2/86.6 % vs fusion 80.5/97.0 %. |
| C6 ≥ 2 ablations in a table | **PASS** | `results_v2\summary.md` (recognition ablations: dinov2, +colour, +CLIP, no margin, no augmentation; open-set rule ablation); `compliance.json` (top-1 rule, y-cluster rows, GT boxes); `detector.json` (7 inference modes) | All on the same test data. |
| C7 ≥ 10 failure images, grouped by cause, one fix per group | **PASS** | `results_v2\failures\` 25 JPGs + `failures.md` (7 causes, each with a fix); 3 images inspected visually | |
| C8 thresholds measured on test; honest gap analysis; no val-as-test | **PASS** | `results_v2\summary.md` labels TEST vs VALIDATION; A4 MISS and A6 "not measured on T4" stated | The report must carry this through. |
| C9 mean + p95, ≥ 100 runs after warm-up, loading excluded | **PASS** | `evallat.py` (10 warm-up, 100 timed, `cuda.synchronize`, preloaded images); `results_v2\latency.json` (pipeline + crop, GPU and CPU, 100 runs each, raw times) | v1 timed ORB crops only 20× (fixed). New-SKU: 20 official runs + 100-run supplementary check. |
| C10 git, README, pinned reqs, config without hard-coded paths/thresholds, seeds, prep script, one command each for train/evaluate/demo, evaluation reproduces numbers | **PARTIAL** | `requirements*.txt` pinned; `configs/default.yaml`; seed 437; `prepare`, `prepare-sku110k`; `python -m shelfaudit train / evaluate / demo`; v2 reproduces | **Git: local repository with full history; all changes committed (`61f6730…`, working tree clean); no remote repository (not pushed, by instruction).** Git 2.56.0 installed. Clean setup worked (Python 3.12 + `setup.ps1`) but needed 2 code fixes. Some protocol constants are hard-coded (conf 0.001 for curves, 0.25 for mode comparison). `run_local.ps1` hard-codes `work\results` for its report/env helper steps. **2026-12-07:** helper scripts (`scripts/audit`, `scripts/report`) read their folder from `CSE437_CV` / `CSE437_REPORT_DIR` instead of a written-in `E:\CV` path; the changes of that day are committed locally by Claude Code (see `docs/HANDOFF.md`); still no remote. **2026-12-09:** pushed at the author's request to the public repository https://github.com/XSaif2077/Computer-Vision (15 commits, head `157a7e0`); the other points above keep C10 PARTIAL. |
| C11 working demo (CLI + Gradio), held-out samples, viva change | **PASS** | `python -m shelfaudit demo` / `scripts\windows\demo.ps1` / `START_DEMO.bat` (Gradio: Audit, Gallery, History; test images marked), CLI `audit/inject/add-sku/remove-sku/enroll/history`; `audit\viva\viva_log.txt` (53 s end to end on test image s2_11); GUI rehearsal 2026-12-07 (report Figs. 7-8) | Viva guide corrected to a test image and an index copy. A hand edit to a look-alike product is not flagged (report Section VII). |
| C12 6–8 page IEEE report | **PASS** | `D:\CV\work\report\CSE437_P5_IEEE_Report.pdf` (**8 pages**, compiled from `.tex` with IEEEtran 1.8b), `.docx` (same content, 8 pages in LibreOffice), `.md`; public copy without dataset images (`public\`, 7 pages); `D:\CV\SUBMIT\` | All required sections (problem/context, related work, datasets/protocol, method, results, ablations, error analysis, ethics/licences, limitations) plus the demo section and Appendix A (AI usage); 16 genuine references; every number traced to `results_v2`; single author with a contribution statement. Written by the AI assistant; the author has not reviewed it himself (AI log 5.4). |
| C13 AI-usage log | **PARTIAL** | `docs/AI_USAGE_LOG.md` (tools, delegated work, 24 problems found/fixed, section 5: AI work / AI checks / what the author did / what he has not done); report Appendix A | The log is complete and honest. The second half of C13 ("every member can explain any line of the code at the viva") can only be shown at the viva; the author has not re-run any check himself. |
| C14 no dataset redistribution | **PASS** | `.gitignore` (`data/`, `artifacts/`, `outputs/`); git trees contain no images/results; final archives split public vs private | Derived images (failures, examples, SKU-110K mosaics) only in `E:\CV\final_private_evidence.zip`. |

## Is the project faithful to the brief?

Yes, apart from the gaps listed. The three datasets are used in the roles the brief gives them. The
protocol (fixed splits, validation-only tuning, test-only reporting) is implemented and was verified from
the git objects. Every acceptance number was re-computed independently. The two count differences (3,286
gallery images, 74→72 GP-180 images) come from the archive version that is actually available, not from
implementation errors, and are documented. A4 is honestly a MISS, and A6 has no T4 measurement.
