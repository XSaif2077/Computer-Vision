# HANDOFF - where the project stands (updated by the AI assistant at every milestone)

_Last update: 2026-11-25 (Dhaka), project now in D:\CV_

## State
_2026-11-25: MOVED to `D:\CV` after a storage fault (E: is gone) and TAILORED to the teacher's new
Recognize - Remember - Review rubric._ Everything verified intact on D: (archive manifests, hashes, git fsck,
dataset decode, live audit identical to 15 Nov); `configs/local.yaml` repointed to D:. New: batch enrolment
(`enroll`), dated audit history (`history`, *History* tab), demo tabs Audit / Gallery / History with a session-only
threshold slider, `scripts/windows/demo.ps1` (works on a gallery copy), `docs/RECOGNIZE_REMEMBER_REVIEW.md`
(rubric mapping, demo with own products, rehearsal results). 25 tests pass. Not committed yet. Open: own-products
demo with real photos, author list (Saif removed Mahadi in the Word report on 2026-11-21), old `E:\CV` paths in the
audit/AI-log/LOCAL_WINDOWS documents, refresh of the submission archives.

_2026-11-15 night: TEACHER-SPEC AUDIT done (`E:\CV\work\audit\FINAL_COMPLIANCE_MATRIX.md`)._ Fixes: F5 rate now
always 10-20 %, A1 records 599 scored images (truncated test_274.jpg), ORB latency 100 runs, crop latency in
summary, README dataset provenance, viva guide on test image s2_11. Re-tuned + re-evaluated into
`E:\CV\work\results_v2` (v1 kept): A5 82.1 % / 8.2 %, all other numbers unchanged. NOT committed (no git on PC).
Still open: IEEE report (C12), AI log section 5 (C13), A4 MISS, A6 on T4, git commit + remote.

_2026-11-15 evening: LOCAL RUN COMPLETE on the Windows PC (RTX 3050 Laptop, Python 3.12.10, torch 2.14.1+cu126)._
Test results: A1 0.937 PASS, A2 97.1 % PASS, A3 80.5/97.0 % PASS, A4 40.3 % MISS, A5 82.5 %/8.2 % PASS,
A6 not measured on T4 (RTX 3050 p95 0.56 s, CPU p95 3.21 s). Details: `E:\CV\work\LOCAL_RUN_REPORT.md`,
`E:\CV\work\results\summary.md`; package `E:\CV\local_outputs.zip`. Two code fixes (backups in
`E:\CV\_backup\code_fixes_20261115_184015`): `check-weights` accepts the class name 'item' that Ultralytics uses
for single_cls training; `LocalIndex.load` reads the npz arrays once (it ran out of memory with the full gallery).

_2026-11-15 (Dhaka): moved to the Windows PC._ Colab cells 1-6 finished: the detector is TRAINED
(YOLO11s, 17 epochs, 1.706 h, VALIDATION mAP@0.5 0.937, `MyDrive/cse437_p5/sku110k_yolo11s.pt` on
Drive account 1). Colab then lost the GPU; the rest runs locally - see `docs/LOCAL_WINDOWS.md`.
21 unit tests pass; the local flow (`check-weights`, `prepare-sku110k --test-only`, `adopt`, `tune` skip,
`evaluate --skip-done`, `pack`) was tested end to end on CPU with a small protocol. NOT tested by the
assistant: the PowerShell scripts (no PowerShell in its sandbox), CUDA on the PC, the real checkpoint.

**NEXT STEP (student):** download the checkpoint from Drive 1 to `E:\CV\sku110k_yolo11s.pt`, install
Python 3.12, then in PowerShell: `setup.ps1`, `run_local.ps1` (section 3 of `docs/LOCAL_WINDOWS.md`).

## Still to do after the local run
* IEEE report (6-8 pages, IEEE two-column) from `E:\CV\work\results\*.json` and figures.
* Error analysis: check the exported failure images grouped by cause (C7).
* Fill section 5 of `docs/AI_USAGE_LOG.md`; rehearse the demo (`run_local.ps1 -Steps demo`).

## What to expect (from CPU smoke tests - NOT reportable numbers)
* A1: stand-in YOLO11n (598 images, 6 epochs) already reached mAP@0.5 0.83 -> the real run should pass.
* A2: recall on GP-180 depends on the inference size: 47 % at 640 px, 95 % at 320 px (products are
  close-ups). `tune` picks the mode on validation.
* A3: about 83 % top-1 / 96 % top-5 on test crops (variant without gallery augmentation) -> pass.
* A4: about 38 % rejection at -6 pp -> expected MISS. A leave-product-out simulation on validation
  (every crop also used as an unknown product; 235 instead of 37 samples) confirms about 35-50 %.
  Idea measured on validation only: SIFT+RANSAC inlier coverage adds about +12 pp (not integrated).
  Report this honestly as a gap (C8).
* A5: with annotated boxes about 93 % detected / 5 % false alarms (validation, margin 0.2); with the
  stand-in detector 72 % / 9 %. Depends on the real detector.
* A6: CPU about 5 s per image (recognition dominates); T4 should be well under 1 s.

## Decisions (do not change without a reason)
Seed 437; gallery 3,286 images; split 20/50/2; main method `fusion` (DINOv2 ViT-S/14 + CLIP ViT-B/32
+ colour layout 1.0 + hue 0.5, margin confidence); alignment mismatch 1 / gap 2; one injected edit per row;
crops padded to square; detector YOLO11s at 960 px, 1.7 h budget, train images stored at 1280 px.
