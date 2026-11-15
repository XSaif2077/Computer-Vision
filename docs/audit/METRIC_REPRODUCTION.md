# Metric reproduction — A1-A6 traced to data, predictions and code

Official numbers = `E:\CV\work\results_v2\` (after the audit fixes; v1 kept in `E:\CV\work\results\`).
The independent re-computation uses separately written metric code: `scripts\reproduce_metrics.py`,
outputs in `reproduction\*.json`, logs `E:\CV\work\logs\audit_reproduce_*.log`. It loads the system under
test (weights, gallery index, cached crop descriptors, the audit pipeline) unchanged.

Environment for every number below: Windows 11, Python 3.12.10, torch 2.14.1+cu126 (CUDA 12.6),
ultralytics 8.4.212, open_clip_torch 4.2.2, numpy 2.5.4, NVIDIA GeForce RTX 3050 Laptop GPU (4 GB),
Intel i5-11400H (`results_v2\environment_local.txt`, `nvidia_smi_local.txt`, `latency.json` → `hardware`).
Detector weights SHA-256 `082de873…583d`; `tuned.yaml` SHA-256 `c32f3be5…bbf` (`results_v2\run_identity.json`).

## Commands that produced the official numbers

```powershell
cd E:\CV\cse437-p5-shelf-audit                      # configs\local.yaml -> results_dir E:/CV/work/results_v2
.\scripts\windows\run_local.ps1 -Steps tests,weights,tune,evaluate,report,pack
#   = python -m pytest -q ; python -m shelfaudit check-weights ; python -m shelfaudit tune ;
#     python -m shelfaudit evaluate --skip-done ; python -m shelfaudit pack --out E:\CV\local_outputs.zip --with-weights
```
Run 2026-11-15 22:06–22:39 (+06:00). Log: `E:\CV\work\logs\run_local_v2.out`, `logs\tune.log`, `logs\evaluate.log`.

Independent check: `E:\CV\venv\Scripts\python.exe E:\CV\work\audit\scripts\reproduce_metrics.py inject a34 cache a2 a5 a1`

## A1 — SKU-110K test mAP@0.5 ≥ 0.80

| | Value |
|---|---|
| Test data | `splits/sku110k_test_subset.txt`: 600 names from the **official test CSV** (none from train/val; reproducible from seed `437:sku110k`). 599 decodable; `test_274.jpg` is a truncated JPEG and is skipped by the validator. |
| Predictions / metric | Ultralytics validator on the subset yaml (`E:\CV\work\runs\sku110k.yaml`, `test:` = the subset list), `split="test"`, imgsz 960, conf 0.001, NMS IoU 0.6, max_det 1000 (`evaldet.sku110k_official_map`) |
| **Official** | **mAP@0.5 = 0.9368** (mAP@0.5:0.95 0.5836, P 0.905, R 0.865) on **599** images — `results_v2\detector.json` → `sku110k_test` |
| Independent | 0.9325 (all-point AP) / 0.9268 (101-point) on the 599 readable images, 88,848 GT boxes read from `annotations_test.csv`, COCO greedy matching at IoU 0.5; 0.9326 with all 600 (truncated file decoded) — `reproduction\A1.json` |
| Verdict | **PASS**. Both computations are far above 0.80. The 0.4 pp gap is explained by Ultralytics' IoU-ordered matching / interpolation and its batched letterboxing. This is a TEST number; the VALIDATION mAP stored in the checkpoint (0.9374) is reported separately. |

## A2 — GP-180 test proposal recall ≥ 85 % at IoU 0.5

| | Value |
|---|---|
| Test data | the 50 images of `splits/gp180_test.txt`, 658 annotated boxes (clipped to the image) |
| Predictions | `ProductDetector` with the validation-chosen mode **multiscale 320+640**, merged with NMS 0.5 + containment 0.8; boxes with score ≥ **0.15** (conf chosen on validation) |
| **Official** | **97.1 %** (639/658); 97.7 % at conf 0.001 — `results_v2\detector.json` → `gp180_test` (`evaldet.gp180_recall`, `metrics.match_detections`) |
| Independent | 639/658 = **97.11 %** with separately written greedy one-to-one matching; 97.11 % also without the one-to-one constraint — `reproduction\A2.json` |
| Verdict | **PASS** |

## A3 — Recognition on GP-180 ground-truth test crops: top-1 ≥ 65 %, top-5 ≥ 85 %

| | Value |
|---|---|
| Test data | 658 crops of the annotated boxes of the 50 test images; gallery = all 3,286 products |
| Method | `fusion`: cosine(DINOv2) + cosine(CLIP) + 1.0·Lab-layout + 0.5·hue similarity; k-NN ranking |
| **Official** | **top-1 80.5 %, top-5 97.0 %** — `results_v2\recognition.json` → `fusion` |
| Independent | 80.55 / 96.96 % recomputed from the index arrays + cached crop descriptors with separate code. The cache equals freshly computed descriptors for 30 crops (min cosine 1.000000, layout diff 0) — `reproduction\A3_A4.json`, `cache_check.json` |
| Other methods (same crops) | ORB 74.2/86.6, ResNet-50 52.4/81.0, DINOv2 73.2/93.8, CLIP 63.8/84.8, fusion_noaug 83.6/96.2 |
| Verdict | **PASS** |

## A4 — Open set: ≥ 70 % unknown rejected, known top-1 drop ≤ 5 pp

| | Value |
|---|---|
| Protocol | The 657 products of `splits/gallery_unknown.txt` are removed (2,629 left). Test crops: 134 unknown, 524 known. Rule `margin` on DINOv2+CLIP cosines, threshold **1.4149** chosen on validation (leave-product-out, ≤ 3 pp budget). |
| **Official** | **40.3 %** of 134 unknown crops rejected; known top-1 85.5 → 81.1 % (**−4.4 pp**) — `results_v2\recognition.json` → `fusion.open_set` |
| Independent | 40.30 % / −4.39 pp, identical — `reproduction\A3_A4.json` |
| Diagnostic (NOT a result) | Best rejection any threshold could reach on test at ≤ 5 pp: 44.8 %. The target is out of reach for this confidence rule. |
| Verdict | **MISS** (drop criterion met, rejection criterion not met) |

## A5 — Injected violations: ≥ 80 % detected, ≤ 10 % false alarms

| | Value |
|---|---|
| Protocol | Each of the 50 test planograms is edited 5× (seed `437:gp180_test:<image>:<r>`), 10–20 % of slots (swap / insert / remove, ≤ 1 edit per row). The photo is unchanged. Full pipeline (detector conf 0.15 → recognition → rows → alignment, `verify` rule: top-5, margin 0.20, both chosen on validation). |
| **Official (v2)** | **82.1 %** of 504 violations detected; **8.2 %** false alarms on 2,969 unchanged slots; mean rate 15.25 % — `results_v2\compliance.json` → `full_pipeline` |
| By kind | insert 93.4 % (171/183), remove 85.3 % (168/197), swap **60.5 %** (75/124) |
| Independent | Re-run in a fresh process: identical. Injection truths re-derived for all 250 test injections: 0 problems, 250/250 within 10.0–20.0 % — `reproduction\A5.json`, `F5_injection.json` |
| v1 (before the F5 fix) | 82.5 % / 8.2 % on 498 violations, but 46/250 injections outside 10–20 % — `E:\CV\work\results\compliance.json` |
| Ablations | ground-truth boxes 88.9 % / 6.2 %; top-1 match rule 87.3 % / **24.9 %**; y-cluster rows 81.9 % / 8.2 % |
| Verdict | **PASS** |

## A6 — ≤ 5 s per shelf image on a T4, CPU time, new SKU ≤ 30 s

| | Value |
|---|---|
| Protocol (C9) | `evallat.pipeline_latency`: 25 test images, preloaded, cycled; 10 warm-up + **100 timed** full audits (detect + recognise + rows + alignment); `torch.cuda.synchronize()` around each; model loading excluded. |
| GPU | **NVIDIA GeForce RTX 3050 Laptop GPU**: mean 0.382 s, p50 0.360 s, **p95 0.538 s** (mean detect 90 ms, recognise 288 ms, align 3 ms) |
| CPU | **Intel i5-11400H**: mean 1.958 s, p50 1.775 s, **p95 3.105 s** (detect 179 ms, recognise 1,775 ms, align 4 ms; 100 runs) |
| New SKU | GPU mean 0.132 s (p95 0.166 s); CPU mean 0.485 s (p95 0.522 s); models loaded, 20 timed adds each. CLI `add-sku` including model loading: 5.8 s (viva rehearsal). |
| Source | `results_v2\latency.json` |
| Verdict | **NOT MEASURED ON T4.** The local numbers are far below 5 s and 30 s, but they are not T4 numbers and must not be reported as such. |

## Viva rehearsal (C11, F6) — 2026-11-15, on a copy of the gallery index

`scripts\viva_rehearsal.ps1`, log `viva\viva_log.txt`, outputs `viva\0_baseline … 3_edited\` (annotated JPG + JSON + CSV each).
Held-out **test** image `s2_11` (11 slots, Tea/51, Tea/31, Tea/44, Tea/45).

| Step | Result | Wall time |
|---|---|---|
| audit (baseline) | 100 % compliance, 11/11 correct | 8.7 s |
| `remove-sku Food/Tea/44 Food/Tea/45` | gallery 3,286 → 3,284 | 2.3 s |
| audit | 27.3 %: 8 slots MISPLACED (shown as look-alike Tea/46). Not UNKNOWN: the A4 weakness, visible live. | 8.0 s |
| `add-sku Food/Tea/44`, `add-sku Food/Tea/45` | gallery back to 3,286; 5.8 s each including model loading | 8.5 s each |
| audit | 100 % again; re-added rows equal the original within 2·10⁻⁷ | 8.5 s |
| hand-edited planogram (row 0: Tea/51 → Tea/31) + audit | 90.9 %: violation found (Tea/51 reported as *extra*, one Tea/31 slot flagged). Repeated identical SKUs make the flagged position ambiguous. | 8.6 s |
| **Total** | well inside the 15-minute limit | **53 s** |

The Gradio demo (`python -m shelfaudit --set paths.index_dir=… demo`) was re-checked after the code changes:
image list marked "(test)", *Inject violations* (2 of 11 slots = 18 %), *Run audit* → annotated image + JSON + CSV downloads.
