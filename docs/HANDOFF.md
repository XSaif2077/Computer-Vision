# HANDOFF - where the project stands (updated by the AI assistant at every milestone)

_Last update: 2026-11-14 19:35 (Dhaka)_

## What exists
| Part | State |
|---|---|
| Fixed splits + SHA-256 (C4) | done, committed first (`splits/`) |
| Data preparation (`prepare`) | done |
| Row grouping + planogram alignment (F4) | done, unit-tested; 98.3 % slot agreement on validation with ground-truth boxes |
| Violation injection (F5) | done, unit-tested (2,000 random planograms: 100 % detected, 0 false alarms with a perfect observer) |
| Recognition: ORB/SIFT, ResNet-50, DINOv2 (F2), add/remove SKU (F6) | code done; experiments in progress |
| Open-set rejection (F3 / A4) | plain cosine threshold is NOT enough (about 20 % rejection); testing patch-level + colour verification and CLIP |
| Detector wrapper, multi-scale / tiled inference (F1) | code done; real weights must be trained on a Colab T4 |
| Audit CLI + annotated image / JSON / CSV (F7) | done |
| `train`, `tune`, `evaluate`, `demo` commands, Colab notebook | TO DO |
| README, AI-usage log, viva guide, IEEE report | TO DO |

## Decisions already made (do not change without a reason)
* Seed 437. Gallery = 3,286 Food reference images (the `original(s)` sub-folders are excluded).
* GP-180 = 74 annotated images (list in `splits/gp180_all.txt`); 72 have a consistent planogram;
  split 20 validation / 50 test / 2 spare.
* Open-set protocol: `splits/gallery_unknown.txt` (657 products) is removed from the gallery.
* Planogram alignment: Needleman-Wunsch on two levels, mismatch penalty 1, gap penalty 2.
* Injection: at most one edit per shelf row (otherwise the expected answer is ambiguous).
* Crops are padded to a square before embedding (squashing lost 7 points of top-1 on validation).

## Numbers measured so far (VALIDATION split only - nothing has been run on the test split)
* DINOv2 ViT-S/14, 224 px, no augmentation: top-1 71.5 %, top-5 94.5 % (235 crops, 3,286-product gallery).
* Re-ranking the 10 best candidates with patch-level similarity: known-product top-1 73.2 % -> 84.8 %;
  adding an 8x8 Lab colour-layout comparison: -> about 90 %.
* Stand-in YOLO11n trained on CPU (598 images, 6 epochs): mAP@0.5 0.76 on 100 SKU-110K validation images.

## How to resume in a new session
1. The code lives in this folder (`E:\CV\cse437-p5-shelf-audit`). The AI's cloud copy may be gone - use this one.
2. Read this file, then `git log --oneline`.
3. Continue with the TO DO rows of the table above.
