# Methodology audit (code level) — CSE437 Project 5

Repository: `E:\CV\cse437-p5-shelf-audit` (9 local commits on `main`, no remote; working-tree changes listed in
`CORRECTIONS_LOG.md`). Each item was checked by reading the real execution path, and where possible by
running it. ✔ = verified, ⚠ = verified with a caveat, ✘ = deficiency.

## F1 — Class-agnostic detector

| Check | Result | Evidence |
|---|---|---|
| One class, trained only on SKU-110K | ✔ `names = {0: 'item'}` (Ultralytics renames the class with `single_cls=True`), `nc = 1`, `train_args.data = …/runs/sku110k.yaml`, fine-tuned from COCO-pretrained `yolo11s.pt`. The SKU-110K labels are written as class `0` from the `object` class. | `check-weights` output (`results_v2/detector_checkpoint.json`), `train.py:118-120` |
| Training budget | ✔ One session (`resume=False`, epochs 1-17 continuous), 6,139 s = **1.705 h**, `time: 1.7` budget, 960 px, batch 8. The validation mAP50 curve rises steadily from 0.865 to 0.937. | checkpoint `train_results` |
| Never retrained here | ✔ The checkpoint SHA-256 `082de873…583d` is identical before and after all local runs; `train` refuses without `--force`. | `E:\CV\_backup\sku110k_yolo11s.sha256.txt` |
| High-res / tiled inference | ✔ `single`, `multiscale` (several input sizes merged) and `tiled` (2×2 tiles + full image, each tile enlarged to `imgsz`), plus NMS with a containment test. The mode is chosen on GP-180 **validation** (multiscale 320+640: 95.7 % recall vs 77.9 % at 960 px and 77.5 % tiled). | `detector.py`, `tuning_validation.json` |
| ⚠ Note | On SKU-110K (100 test images) single 960 px is best (AP50 0.903). The GP-180 mode is chosen for GP-180's close-up photos. A1 uses the standard validator at 960 px. Both choices are documented. | `detector.json` → `sku110k_mode_ablation` |

## F2 — Retrieval without classifier retraining

| Check | Result | Evidence |
|---|---|---|
| No per-SKU classifier | ✔ Backbones are frozen (`requires_grad_(False)`, `eval()`, `torch.inference_mode`). Recognition is cosine k-NN over gallery rows; adding a product appends a row. The only training code is the YOLO detector. | `features.py:99-157`, `gallery.py` |
| Local features | ✔ ORB (500 features, Hamming). Lowe's ratio test `d1 < 0.75·d2` on `knnMatch(k=2)`; RANSAC homography (`cv2.findHomography`, 5 px) on the 20 best candidates; ≥ 8 inliers → verified (score 1000 + inliers). SIFT is implemented (`methods.sift`) but **not evaluated** (ORB is the reported classical baseline). | `local_features.py:101-128` |
| CNN embedding | ✔ ResNet-50 (torchvision ImageNet weights), pooled 2048-d, L2-normalised. | `features.py` `load_backbone` |
| ViT embeddings | ✔ DINOv2 ViT-S/14 (self-supervised, torch.hub at a pinned commit) and CLIP ViT-B/32 (OpenAI weights, `quickgelu`), CLS / image embeddings. | `features.py:22,74-118` |
| k-NN | ✔ Arg-max / top-k over the score matrix (`gallery.top_k`, `metrics.topk_accuracy`), re-implemented independently in the audit: identical top-1/top-5. | `reproduction/A3_A4.json` |
| Accuracy, latency per crop, index memory for each | ✔ (v2) All three are in `results_v2/summary.md` (new latency columns). Latency per crop is 100 timed runs on GPU and on CPU for every F2 method; v1 timed ORB only 20 times (fixed). | `evaluate.py write_summary`, `evallat.crop_latency` |
| One reference image per product | ✔ One studio image per product id. Synthetic views (perspective, colour jitter, glare, blur) are made only from that image and averaged into one row. | `gallery.describe_references`, `features.augment_view` |
| ⚠ Observation | On validation **and** test, the ablation without synthetic views (`fusion_noaug`) has the better top-1 (val 88.5 vs 83.4 %; test 83.6 vs 80.5 %). The main method was fixed in `default.yaml` before tuning and was not re-selected. Changing it now would be a post-hoc choice, so it was **not** changed. The report should discuss it as an ablation result. | `tuning_validation.json`, `recognition.json` |

## F3 — Open-set rejection

| Check | Result | Evidence |
|---|---|---|
| Similarity threshold | ✔ `known = confidence >= threshold`. Confidence = margin rule `a + m·(a − o)` (a = score of the ranked best product, o = best other). The threshold per method is the highest that loses ≤ 3 pp known top-1 on validation, in a leave-product-out protocol. | `openset.py:66-150`, `recognizer.py:196-211`, `evalrec.tune_recognition` |
| Rule selection only on validation | ✔ Rule families (margin / ratio / z-norm, cue weights) are compared on `gp180_val` only. The test report shows every family's validation-chosen variant as an ablation. | `evalrec._select_rule` |
| Geometric re-ranking (optional) | ⚠ Not integrated. Colour verification (Lab layout + hue histogram) is used as re-ranking for colour variants. A SIFT-inlier experiment is mentioned in HANDOFF as validation-only and not integrated. | `colour.py`, HANDOFF |
| ⚠ Development history | AI-usage log items 10 and 14 say that test numbers of **smoke tests / an ablation variant** were seen during development, before the rule families were added. Thresholds were never set on test data, but the choice of which rules to try was made after seeing a test number. Report this openly under C4/C8. An audit diagnostic shows that even an *oracle* threshold set on test would reject only 44.8 % at ≤ 5 pp, so the A4 gap is not a tuning artefact. | `docs/AI_USAGE_LOG.md`, `reproduction/A3_A4.json` |

## F4 — Shelf structure and compliance

| Check | Result | Evidence |
|---|---|---|
| Rows | ✔ `chain` grouping (left-to-right, attach to the row whose last box has a vertical-centre offset ≤ 0.5 × smaller height), rows sorted top to bottom, boxes left to right. The `ycluster` baseline is kept as an ablation. | `rows.py` |
| Sequence alignment | ✔ Needleman-Wunsch: inner alignment (slot vs detection, +1 / −1 mismatch / −2 gap) inside a two-level alignment of planogram rows vs observed rows. | `planogram.py:38-98` |
| Statuses | ✔ correct / misplaced / unknown / missing per slot, plus *extra* detections; compliance % = correct / slots. The `verify` match rule accepts the expected SKU if it is in the top-5, within margin 0.20 of the best score (tuned on validation). | `planogram.py:101-162`, `pipeline.make_agree` |
| Tests | ✔ The unit tests include a perfect-observer test over 2,000 random planograms: 100 % of injected edits detected, 0 false alarms. Swap / insert / remove cases are hand-checked. | `tests/test_core.py` (22 pass) |

## F5 — Violation injection

| Check | Result | Evidence |
|---|---|---|
| Seeded, known answers | ✔ Deterministic per seed `437:<split>:<image>:<repeat>`; the truth records every slot's origin. The planogram is edited, never the image. Swap → misplaced, insert → missing, remove → the facing becomes *extra*. At most one edit per row, so every answer is unique. | `violations.py` |
| Answers independently checked | ✔ An audit script re-derives each truth entry from original vs edited planogram (250 test injections): unchanged slots unchanged, swapped slots changed, inserted SKU ≠ neighbours, one edit kind per row, violation counts consistent → **0 problems**. | `reproduction/F5_injection.json`, `scripts/reproduce_metrics.py inject` |
| 10–20 % rate | ✘→✔ **Fixed.** v1 drew a target in 10–20 % but rounded the slot count with `round()`, so **46 of 250** test injections were outside 10–20 % (min 7.1 %, max 25 %). The count is now clamped to ⌈0.10·T⌉…⌊0.20·T⌋, which is always possible for T ≥ 5 (every GP-180 planogram). After the fix: 250/250 within 10.0–20.0 %, mean 15.3 %. Tuning and test evaluation were re-run (v2). | `CORRECTIONS_LOG.md` #3 |

## F6 — Add-a-SKU

| Check | Result | Evidence |
|---|---|---|
| One command, no retraining | ✔ `python -m shelfaudit add-sku <id> [--image file]` embeds the one image (+ synthetic views) and inserts one row into each built index; `remove-sku` deletes it. No weights change. | `cli.py:84-114`, `gallery.py:98-114` |
| Time | ✔ Timed with models loaded: RTX 3050 mean 0.14 s, CPU 0.51 s (20 timed adds each). The CLI including model loading is measured in the viva rehearsal below. | `latency.json` `add_sku_*` |
| ⚠ Side effect | `add-sku` / `remove-sku` and the demo's Gallery tab **save** the index used for evaluation. The viva guide now uses a copy (`--set paths.index_dir=…`). | `app.py:133-153`, `docs/VIVA_GUIDE.md` §13 |

## F7 — Outputs

✔ For each audited image: an annotated image (green = correct, red = WRONG with the expected SKU, magenta
dashed = MISSING, blue = extra / unknown, a header with compliance %), a JSON report (slots, extras, summary,
detections, rows, timing) and a CSV (one row per slot). All JSON/CSV files in `examples/` parse; all 25
failure images decode, and three were inspected visually. ⚠ Cosmetic: long labels of neighbouring boxes
overlap or are cut off (e.g. "WRONG Tea/59 (wa…").

## Evaluation protocol checks

| Check | Result |
|---|---|
| No test data for tuning | ✔ `run_tune` reads only `gp180_val` (recognition thresholds, open-set rule, detector mode, conf, compliance margins). `evaluate` refuses without tuning bound to the current weights (`tuning_is_current`) and never mixes results (`run_identity.json`). |
| A2 | ✔ IoU ≥ 0.5, greedy one-to-one matching, all 50 **test** images, 658 GT boxes (clipped to the image), operating confidence from validation. Re-implemented: 639/658 = 97.11 %. |
| A3 | ✔ Ground-truth crops of the 50 test images (658), full 3,286-product gallery, top-k of the fusion score. Re-implemented: 80.55 / 96.96 %. The cached crop descriptors equal freshly computed ones (cosine 1.000000). |
| A4 | ✔ 657 held-out products removed from the gallery (2,629 left). 134 test crops are of unknown products, 524 known; drop = known top-1 before − after the threshold. Re-implemented: 40.30 % rejected, −4.39 pp. |
| A5 | ✔ Re-run of v1 in a fresh process: identical. v2 re-evaluated after the F5 fix (see `METRIC_REPRODUCTION.md`). |
| C9 latency | ✔ 10 warm-up runs, then 100 timed runs. Models are loaded before timing (the detector loads during warm-up), and images are decoded before timing. `torch.cuda.synchronize()` is called around every run. Mean, p50, p95 and the raw times are stored. CPU and GPU are timed separately, and the exact CPU/GPU names are in `latency.json`. |

## Live viva change (C11) — rehearsed 2026-11-15 on a COPY of the index

See the section "Viva rehearsal" in `METRIC_REPRODUCTION.md` for the command log and timings.
