# HANDOFF - where the project stands (updated by the AI assistant at every milestone)

_Last update: 2026-11-15 00:50 (Dhaka)_

## State
_Pre-flight audit done 2026-11-15 01:35 (Dhaka)._ All code is written; 20 unit tests pass; `tune` and
`evaluate` (all 7 stages, all 9 recognition methods incl. ORB) ran end to end on CPU with a small
Tea-only protocol and a stand-in detector, including the `--skip-done` resume path. NOT tested here
(no GPU in the AI sandbox): CUDA execution, the full-size SKU-110K download, real detector training.

**NEXT STEP (needs the student): run the Colab notebook on a T4.**
1. Upload the 4 files in `E:\CV\colab_upload` (code zip + 3 data tars) to Google Drive `MyDrive/cse437_p5/`.
2. Open `CSE437_P5_colab_run_all.ipynb` in Colab, runtime T4 GPU, Run all (about 3-3.5 hours, keep the tab open).
3. Download `colab_outputs.zip` (also saved in the Drive folder) into `E:\CV`.
Then, in a new AI session: unpack it into this repo (`artifacts/`, `results/`, `configs/tuned.yaml`),
look at `results/summary.md`, `results/failures/failures.md`, `results/figures/`, and write the IEEE report.

## Still to do after the Colab run
* IEEE report (6-8 pages, .docx in IEEE two-column layout) from `results/*.json`.
* Error analysis: group the exported failure images by cause (C7).
* Fill section 5 of `docs/AI_USAGE_LOG.md`; test the demo on the laptop.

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
