# Dataset provenance audit — CSE437 Project 5

Audit date: 2026-11-15 (Windows PC, `E:\CV`). Everything below was checked against the files on disk, the
committed split lists, and the public source pages. Evidence files: `evidence_dataset_counts.json`,
`evidence_gallery_extras.json` and `evidence_git_history.json` in this folder; scripts in `scripts\`.
Web sources were read on 2026-11-15. Nothing here is taken from earlier project notes without re-checking.

## Summary

| Dataset | Downloaded and used? | Matches the brief? | Verdict |
|---|---|---|---|
| Grocery Products (GroZi-3.2k) | yes: `E:\CV\Grocery_products.7z` (1.75 GB), extracted to `E:\CV\Grocery_products` | 3,235 listed Food images are all present. The gallery uses 3,286: those 3,235 + 51 studio images that are in the archive but not in `TrainingFiles.txt`. | **Justified deviation.** The 51 extra images are needed: 27 GP-180-annotated products exist only among them. Document it in the report. |
| GP-180 boxes + planograms | partly: the official zip could not be downloaded. The project uses the `bb/` + `planos/` annotations shipped inside the Grocery Products archive. | Brief/paper: 70 images. Here: 74 annotation files of the final batch, 72 valid, split 20 val / 50 test / 2 spare. | **Plausible but not verifiable.** The split sizes match the brief, but the 70 official image ids cannot be confirmed. |
| SKU-110K | yes: official `SKU110K_fixed.tar.gz`. Train/val streamed on Colab for training; the test subset streamed on this PC. | 8,219 / 588 / 2,936 = 11,743 images, class `object`. Exact match. | **Faithful.** A1 uses a seeded 600-image subset of the official test split (≥ 500 required). |

## 1. Grocery Products / GroZi-3.2k

| Item | Finding | Evidence |
|---|---|---|
| Source URL | Google Drive file named in the brief (`1vvB1hvKhr4pE8zUpPImlogA6kof-kLVN`), listed at github.com/tobiagru/ObjectDetectionGroceryProducts ("Grozi-3.2K, 3'235 classes, 3'235 + 680 images"). | brief, listing page |
| Version | Not stated by the source. Local archive: 1,745,513,262 bytes, SHA-256 `45f035f5…29e6`. The archive README is dated 2014-09-25; `bb/` and `planos/` are from 2016-05. | `Get-FileHash`, file dates |
| Download date | Not recorded. The archive file was written on this PC on 2026-11-13 00:43 (+06:00). | file timestamp |
| Original contents | Archive README: "8350 training images … 80 hierarchical classes, and 680 annotated test images". `TrainingFiles.txt`: 8,421 lines (8,350 + 71 background), of which **3,235 are Food**. 681 `.jpg` under `Testing/` (680 shelf images + 1 other). | `evidence_dataset_counts.json` |
| Used | Gallery = every image under `Training/Food`, excluding the 20 `original(s)` sub-folders (2,144 uncropped duplicates of the same products) → **3,286** images, one per product id. | `shelfaudit/data.py:43` `list_gallery`; `splits/gallery_products.txt` |
| 3,235 vs 3,286 | All 3,235 listed images are in the gallery. **51** more Food studio images are on disk but not in `TrainingFiles.txt`: Tea 14, Spreads 11, Rice 5, Canned 4, Soups 4, Pasta 3, others 1–2. Their file dates are 2016-02 to 2017-10, after the 2014 list. **27 of the 182 products annotated in GP-180** (104 of 939 instances; 70 of the 658 test crops, 12 of the 235 validation crops) are among these 51, e.g. Tea/70-78, Rice/34-38, Soups/77-80. | `evidence_gallery_extras.json` |
| Interpretation | The 51 images were added to the archive together with the GP-180 annotations, which refer to them. Limiting the gallery to the 3,235 listed images would leave 70 test crops without any reference image. That would contradict "a gallery with one studio image per product" for products on the test shelves. **Recommended reading of the brief:** the gallery is "one studio image per Food product of the archive" (3,286). State this in the report. A 3,235-only gallery is not a fair alternative: those 70 crops would be counted as open-set errors by construction. | — |
| One image per product | Yes: one file per SKU id; the `original(s)` duplicates are excluded. | `list_gallery` |
| Shelf images in the gallery? | **No.** Every gallery path is under `Training/Food`; none comes from `Testing/`. | `evidence_dataset_counts.json` ("gallery paths outside Training/Food": []) |
| Augmentations | Only from the studio image: `features.gallery_views(image, …)` gets the loaded studio image, and `augment_view` applies perspective, colour jitter (brightness/contrast/saturation), glare and blur, the four kinds the brief allows. Seeded per (seed, sku, view). The `fusion_noaug` ablation has none. | `shelfaudit/features.py:176-227`, `gallery.py:45-66` |
| Open-set split | 20 % of 3,286 = **657** products in `splits/gallery_unknown.txt`, drawn with `random.Random("437:open-set")`. 12 of them are among the 51 extra images. Committed in the first commit. | `splits.py:71-77`, git audit |
| Licence | Archive README: "for academic research purposes only. It cannot be used commercially. All images are copyright to their respective owners." | `Grocery_products\README.txt` |

## 2. GP-180 (Tonioni & Di Stefano, ICIAP 2017)

| Item | Finding | Evidence |
|---|---|---|
| Official source | https://alessiotonioni.github.io/publication/planogram links `http://vision.deis.unibo.it/joomla/images/research/Product-recognition/PlanogramDataset.zip`. On 2026-11-15 that host refused or timed out, and `vision.disi.unibo.it` does not resolve. **Not downloaded.** No copy exists anywhere on this PC (searched Downloads, Desktop, Documents, `E:\`). | probe log in this session |
| What the paper says | arXiv:1707.08378, §4: "Our chosen subset consists of 70 images featuring box-like packages", "872 instances of 181 different products". No validation/test split and no list of image ids in the text. | arXiv HTML v2 |
| What was used | The `bb/*.csv` (corner-point boxes) and `planos/*.json` (neighbour graphs, Italian keys) inside the Grocery Products archive: 123 annotation files in 4 batches (2016-03-30: 9, 2016-04-10: 4, 2016-04-19: 36, **2016-05-17: 74**). `splits/gp180_all.txt` = exactly the 74 files of the final batch. Its header documents this choice. | `evidence_dataset_counts.json`, file dates |
| 74 vs 70 | The 74 images hold 939 instances of 182 products; the paper's 70 hold 872 instances of 181 products. After `prepare`: 72 valid. `s2_26` (its planogram has 2 slots for 11 boxes) and `s2_29` (no planogram) are excluded automatically by a documented consistency check. Both contain only Tea/81-83, so they are likely not part of the paper's box-like subset. The remaining 72 − 70 = 2 cannot be identified without the official zip. | `data/prepared/_summary.json` |
| Instance counts | 72 valid images: 917 instances, 178 products. Test split: 658 instances; validation: 235. | `evidence_dataset_counts.json`, recognition.json |
| Split | 72 valid images shuffled with `random.Random("437:gp180")` → **20 val / 50 test / 2 spare** (`s1_43`, `s3_167`). The spare images are never tuned on or reported. The brief's 20/50 sizes are met exactly. | `splits.py:61-69` |
| Was the exclusion permitted? | Yes for s2_26/s2_29: without a consistent planogram they cannot be used for compliance. Keeping 2 valid images as "spare" instead of adding them to test is a conservative reading of "20 validation / 50 test". **Alternative:** 70 = 72 − 2 would also match the brief's total, but which 2 the paper dropped is unknown. | — |
| Planogram fixes | The gist (laitalaj, "Fixed planogram files for Tonioni's planogram dataset", 2 files) is used: `s2_9.json`, `s4_46.json` are downloaded from the pinned revision `17da23ec…`, their SHA-256 is checked, and they replace the archive's versions (`planogram_source: brief-fix`). Both images are in the **validation** split. | `prepare.py:40-54`, `configs/default.yaml:28-34`, `data/prepared/s2_9.json` |
| Reference implementation | `laitalaj/cvpce` (MIT) was read for the file format only. Its README states that it uses "GP-180 (2017 version) with fixes from this gist" and gives no split. The project uses none of its code (README "Licences and credits"). Its planogram graph rows (east/west chains) match how `data.graph_rows` reads the files. | README, `data.py:112-137` |
| Recommendation | Keep the 72 → 20/50/2 protocol (committed before tuning; changing it now would be post-hoc). In the report, state clearly: "official GP-180 zip unavailable; annotations taken from the Grocery Products archive's final 2016-05-17 batch (74 files, 72 valid) instead of the paper's 70." If the zip becomes available, compare the image ids and re-run `prepare`/`splits` only as a documented, separate experiment. | — |
| Licence | Not stated on the page, the paper or the gist. Treat it like the Grocery Products archive (academic research only). | — |

## 3. SKU-110K

| Item | Finding | Evidence |
|---|---|---|
| Source URL | `http://trax-geometry.s3.amazonaws.com/cvpr_challenge/SKU110K_fixed.tar.gz` (official, from github.com/eg4000/SKU110K_CVPR19) | `configs/default.yaml:43` |
| Version | `SKU110K_fixed` (the corrected re-release); the CSV readme has the columns `image_name,x1,y1,x2,y2,class,image_width,image_height` | `annotations\readme.txt` |
| Download date | Training (Colab): during the session that ended 2026-11-14 22:05 UTC (checkpoint `date`); exact download time not recorded. Test subset on this PC: streamed 2026-11-15 18:40–19:47 (+06:00). | `logs\sku110k.log`, marker file |
| Official counts | Unique images in the official CSVs: **train 8,219, val 588, test 2,936 = 11,743**, as in the brief. Class column: `object` only (431,546 test boxes). | this audit |
| Detector training | Official train split, best epoch chosen on official val (Colab; `train_args.data = …/runs/sku110k.yaml`, `single_cls=True`, 17 epochs, 1.705 h). The test split is never used for training: `train` refuses when only the test subset is on disk. | checkpoint `train_args`, `train.py` |
| A1 subset | `splits/sku110k_test_subset.txt`: 600 names, all in the official test CSV, none in train/val. Exactly reproducible: `random.Random("437:sku110k").sample(sorted(official_test), 600)`. Committed in the first commit (2026-11-14 15:32 +06:00). | this audit |
| Local copy | Only the 600 test images (0.70 GB) + the 3 annotation CSVs are kept; the 12 GB archive was streamed, not stored. In `--test-only` mode `train.txt`/`val.txt` point at test images only to satisfy the library's yaml; no training happens in that mode (`train` refuses). | `train.py:55-129` |
| Corrupt files | `test_274.jpg` is a truncated JPEG ("14 bytes not processed"). The Ultralytics validator **skips** it, so A1 was computed on **599** images; v1 `detector.json` wrongly said 600 (fixed in v2). The validator also **re-saved 37 test JPEGs in place** ("corrupt JPEG restored and saved": missing end-of-image marker). These are local copies, and the original archive was never stored. The effect on A1 is negligible (independent AP on all 600 vs 599 differs by 0.0001). | `E:\CV\SKU-110K\labels.cache`, `reproduction\A1.json` |
| Licence | "The dataset is provided for the exclusive use by the recipient and solely for academic and non-commercial purposes." | github.com/eg4000/SKU110K_CVPR19 README |

## 4. Redistribution (C14)

* `.gitignore` excludes `data/`, `artifacts/`, `outputs/`. The git history (9 commits) contains no dataset
  images, no results and no weights (top-level tree of the last commit: code, configs, docs, splits, tests).
* The split lists contain only file names and product ids, not images.
* The result folders contain **derived** dataset images (crops in `failures/`, annotated shelf photos in
  `examples/`, Ultralytics prediction mosaics in `sku110k_test/`). They are needed for C7/F7 in the
  report, but must not be published in a public repository. The final archives keep them in a separate,
  clearly labelled private-evidence zip.
