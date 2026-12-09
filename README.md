# Shelf audit - planogram compliance with open-set SKU recognition

**Author:** Saif Ahmed Digonto (single-student project), Department of CSE, Daffodil International University.

**Code:** https://github.com/XSaif2077/Computer-Vision (public; no dataset images, trained weights or result files
are in the repository).

CSE437 Computer Vision, Project 5. Given one photo of a supermarket shelf and its planogram, the
system finds every product facing, identifies it from a gallery with **one studio image per
product** (or labels it *unknown*), and reports which planogram slots are **correct, misplaced,
missing or unknown**.

```
shelf photo ──> YOLO11s detector (one class: "object", fine-tuned on SKU-110K, multi-scale inference)
            ──> crop every box
            ──> retrieval against the gallery:  DINOv2 + CLIP embeddings  +  classical colour check
            ──> open-set decision (confidence threshold)        ──> "unknown" products
            ──> group boxes into rows (left-to-right chaining, robust to slanted photos)
            ──> align rows with the planogram (Needleman-Wunsch sequence alignment)
            ──> annotated image + JSON + CSV report, compliance %
```

No classifier is trained per product: adding a product is one command that embeds its reference
image (`add-sku`). Only the detector is trained (1.7 GPU-hours on a Colab T4).

## Recognize · Remember · Review (teacher's grading rubric)

| Step | What the system does | Demo tab / command |
|---|---|---|
| **Remember** | learns products from **one photo each**, several at once, with no retraining; 3,286 products are already remembered | *2 · Gallery*, `enroll`, `add-sku`, `remove-sku` |
| **Recognize** | finds and identifies every product in a new shelf photo (upload or camera), or calls it *unknown* | *1 · Audit*, `audit` |
| **Review** | per-slot report against the expected layout (correct / misplaced / missing / unknown), annotated photo, JSON/CSV, and a **dated history** of every audit | *1 · Audit*, *3 · History*, `history` |

Like the attendance example (photograph the students once, recognize them in tomorrow's class photo): products
stand in for students, the planogram for the class list, and the dated history for the attendance sheet. Accuracy
on held-out test photos: 97.1 % of products found, 80.5 % top-1 / 97.0 % top-5 identified, 82.1 % of planogram
violations caught with 8.2 % false alarms; unknown-product rejection is weak (40.3 %). Demo scripts, including one
with your own products: [`docs/RECOGNIZE_REMEMBER_REVIEW.md`](docs/RECOGNIZE_REMEMBER_REVIEW.md). Start the demo on
a copy of the gallery by double-clicking `scripts\windows\START_DEMO.bat` (copy: `D:\CV\START_DEMO.bat`; it opens the
browser when the models are loaded) or with `.\scripts\windows\demo.ps1`. Viva notes in Bengali:
[`docs/VIVA_CHEATSHEET_BN.md`](docs/VIVA_CHEATSHEET_BN.md).

## Online demo (public link)

The same app also runs online in **public mode** (`demo.public_mode: true`). The dataset photos are not online
(licence, C14), so visitors use their own shelf and product photos. Every browser tab gets a private copy of the
gallery and its own audit history, both deleted when the tab is closed, and nothing is written back to the stored
gallery.

**From the project PC (free; the way it is used now):** double-click `scripts\windows\START_ONLINE_DEMO.bat` (copy:
`D:\CV\START_ONLINE_DEMO.bat`). After about a minute its window shows a box with a public link
`https://<random words>.trycloudflare.com` that works on any phone or PC while the window stays open. Closing the
window stops the demo and the link; the link changes at every start. The link is a free Cloudflare quick tunnel (no
account) made by `D:\CV\tools\cloudflared\cloudflared.exe` (release 2026.12.0 from github.com/cloudflare/cloudflared,
SHA-256 checked against the release notes), started by the demo when `demo.tunnel` is set (public mode only).
Gradio's own share link is not used, because Windows Defender blocks its helper program frpc as `PUA:Win32/FRProxy`.
The public demo uses port 7861, so `START_DEMO.bat` (port 7860) can run at the same time.

**Hugging Face Space (needs a paid account):** `deploy/hf_space/` (entry point, Space card, CPU requirements) and
`scripts/deploy/build_hf_space.py` package the code, `configs/`, the trained detector and the gallery index
(embeddings only, no images) as a Space. On 2026-12-09 Hugging Face refused to create it (HTTP 402: Gradio Spaces on
the free CPU need a PRO subscription), so no Space exists.

```bash
python scripts/deploy/build_hf_space.py                         # assemble D:\CV\hf_space; stops if an image would be included
python -m huggingface_hub.cli.hf auth login                     # once, by the owner (browser or a WRITE token)
python scripts/deploy/build_hf_space.py --publish OWNER/NAME    # build and upload to huggingface.co/spaces/OWNER/NAME
```

To try the Space folder locally first: `cd D:\CV\hf_space`, set `GRADIO_SERVER_PORT=7861`, run `python app.py`.

## Report (C12)

`docs/report/` holds the public copy of the 8-page IEEE report: `CSE437_P5_IEEE_Report.md`, the LaTeX sources
(`.tex` = full, `_public.tex` = without dataset images), `CSE437_P5_IEEE_Report_public.pdf` and `.docx`. The full
report (with figures made from dataset images) is kept out of the repository (C14). All copies are generated from one
source, `scripts/report/report_content.py` (numbers in `scripts/report/numbers.json`, collected from the result files):

```bash
python scripts/report/build_report.py                 # writes .md, .tex and .docx (needs python-docx)
pdflatex CSE437_P5_IEEE_Report.tex                    # twice; needs IEEEtran.cls 1.8b from CTAN
```

Set `CSE437_REPORT_DIR` (default `D:\CV\work\report`) and `CSE437_CV` (default `D:\CV`) to use other folders.

## Results

`python -m shelfaudit evaluate` writes `results/summary.md` (acceptance table A1-A6 on the fixed
test split), `results/*.json` (every number), `results/figures/` (report figures),
`results/examples/` (annotated audits + JSON/CSV), `results/failures/` (failure cases grouped by
cause, with fixes) and `results/sku110k_test/` (detector PR/F1 curves, confusion matrix).

## Quick start

```bash
pip install -r requirements.txt            # Colab: pip install -r requirements-colab.txt
python -m pytest -q                        # unit tests of our own logic (no data or GPU needed)

# data: see "Data" below, then
python -m shelfaudit prepare               # convert GP-180 annotations + planograms
python -m shelfaudit splits                # verify the committed split lists against their SHA-256

python -m shelfaudit train                 # ONE COMMAND: train     (GPU; needs prepare-sku110k first)
python -m shelfaudit tune                  # thresholds, chosen on the validation split only
python -m shelfaudit evaluate              # ONE COMMAND: evaluate  (every number, table, figure of the report)
python -m shelfaudit demo                  # ONE COMMAND: demo      (Gradio, http://localhost:7860)
```

The whole GPU part (download, train, tune, evaluate, pack results) is automated in
`notebooks/CSE437_P5_colab_run_all.ipynb` (Runtime: T4 GPU, about 3 hours). The detector was trained
that way; tuning and evaluation can be finished on a Windows PC without retraining:
`docs/LOCAL_WINDOWS.md` (`scripts/windows/*.ps1`, `requirements-windows.txt`).

### Everyday commands

```bash
python -m shelfaudit audit s2_10                          # audit a GP-180 image with its own planogram
python -m shelfaudit audit --image shelf.jpg --planogram my_planogram.json --out outputs
python -m shelfaudit inject s2_10 --out outputs/s2_10_bad.json    # F5: seeded violations + truth file
python -m shelfaudit remove-sku Food/Tea/44 Food/Tea/46   # products become "unknown"
python -m shelfaudit add-sku Food/Tea/44                  # F6: index one reference image, no retraining
python -m shelfaudit add-sku My/New/Product --image photo_of_product.jpg
python -m shelfaudit enroll my_product_photos --prefix My/  # REMEMBER many: one photo per product, file name = id
python -m shelfaudit history                              # REVIEW: dated log of every audit, totals per day
python -m shelfaudit list-skus --contains Tea
python -m shelfaudit --set detector.infer.conf=0.3 audit s2_10    # override any config value
```

Every `audit` (and every audit in the demo) is also kept in `paths.history_dir` (`D:/CV/work/history` on the
project PC) with its annotated photo and JSON/CSV report; `--no-history` skips this. Evaluation never writes there.

A planogram is a small JSON file - shelf rows from top to bottom, slots from left to right:

```json
{"rows": [["Food/Tea/49", "Food/Tea/51", "Food/Tea/51"],
          ["Food/Tea/46", "Food/Tea/46", "Food/Tea/44"]]}
```

## Data (public datasets only, never committed - C14)

| Dataset | Role | Where it goes |
|---|---|---|
| Grocery Products (George & Floerkemeier, ECCV 2014) incl. the GP-180 boxes and planograms (Tonioni & Di Stefano, 2017) | gallery (3,286 Food reference images), 74 annotated shelf images | `data/Grocery_products/` with `Training/ Testing/ bb/ planos/` |
| SKU-110K (Goldman et al., CVPR 2019) | detector training / A1 | `data/SKU-110K/` - created by `python -m shelfaudit prepare-sku110k` |

### Dataset provenance (C2) - sources, versions, dates, counts

Only what could be verified is written here; "not stated" means the source gives no version.
Dates are the dates the files were saved on the project PC (Bangladesh time, UTC+6).

| | Grocery Products (GroZi-3.2k) | GP-180 boxes + planograms | SKU-110K |
|---|---|---|---|
| Source used | Google Drive file from the brief: https://drive.google.com/file/d/1vvB1hvKhr4pE8zUpPImlogA6kof-kLVN/view (listed at https://github.com/tobiagru/ObjectDetectionGroceryProducts) | the `bb/` and `planos/` folders **inside** the Grocery Products archive; official page https://alessiotonioni.github.io/publication/planogram links `PlanogramDataset.zip` on `vision.deis.unibo.it`, which refused connections (2026-11-14 and 2026-11-15) | http://trax-geometry.s3.amazonaws.com/cvpr_challenge/SKU110K_fixed.tar.gz (from https://github.com/eg4000/SKU110K_CVPR19) |
| Version | not stated by the source; archive `Grocery_products.7z`, 1,745,513,262 bytes, SHA-256 `45f035f5e9c2e6ed352c1f08a5ec47abde4b85936edd8b8780fc1a1d893529e6`; its README is dated 2014-09-25, `bb/` and `planos/` 2016-05 | "2017 version" per the cvpce README; local copy = the 74 annotation files of the final batch (file date 2016-05-17) | `SKU110K_fixed` (the corrected release) |
| Planogram fixes | - | gist https://gist.github.com/laitalaj/09778eab24c0d16b8447d6ca3360c7b2, revision `17da23ec`, files `s2_9.json`, `s4_46.json`, SHA-256 pinned in `configs/default.yaml`; downloaded 2026-11-15 18:40 | - |
| Saved on the PC | archive written 2026-11-13 00:43 | (part of the archive) | streamed 2026-11-15 18:40-19:47 (test subset only); for training it was downloaded inside the Colab session of 2026-11-14 (exact time not recorded) |
| Original size | 8,350 product images (80 classes) + 71 background, 680 shelf images; `TrainingFiles.txt` lists **3,235** Food images | paper (arXiv:1707.08378): **70** images, 872 instances, 181 products | 11,743 images: 8,219 train / 588 val / 2,936 test (counted in the official CSVs); single class `object` |
| Used here | gallery = **3,286** Food studio images: the 3,235 listed ones + 51 studio images present in the archive but missing from `TrainingFiles.txt`; 27 of the 182 annotated GP-180 products (104 of 939 instances, 70 of 658 test crops) exist only among these 51 | 74 images -> 72 valid (s2_26: planogram has 2 slots for 11 boxes; s2_29: no planogram) -> 20 val / 50 test / 2 spare (seed 437) | detector trained on the official train split (17 epochs, 1.705 GPU-hours), best weights chosen on the official val split; A1 on a seeded 600-image subset of the official test split (599 decodable, `test_274.jpg` is a truncated JPEG) |
| Licence / terms | archive README: "for academic research purposes only. It cannot be used commercially." | none stated on the page, paper or gist | "solely for academic and non-commercial purposes" (repository README) |

The difference between the 74 local and the 70 published GP-180 images cannot be resolved without the
official zip: the paper lists no image ids. See `docs/audit/DATASET_PROVENANCE_AUDIT.md`.

Download Grocery Products from the link above and extract it. If the data lives
elsewhere, create `configs/local.yaml`:

```yaml
paths:
  grocery_root: D:/CV/Grocery_products
```

### Fixed protocol (C4)

All lists are in `splits/` with `SHA256SUMS.txt`; they were committed before any tuning (first commit).

* GP-180: 72 valid annotated images -> **20 validation / 50 test** / 2 spare (seed 437).
* Open set: 20 % of the gallery products (657) are removed and treated as unknown.
* SKU-110K: official train/val; the reported mAP uses a seeded 600-image subset of the official test split.
* Thresholds live in `configs/tuned.yaml`, written by `tune` from validation data only. `tune` also
  chooses the open-set rule of the main method (margin, top-1/top-2 ratio or z-norm calibration)
  with a leave-product-out protocol on validation; every rule variant is reported on test as an ablation.

## Repository layout

```
configs/default.yaml      every path, seed and threshold (nothing is hard-coded)
configs/tuned.yaml        values chosen on the validation split (generated)
splits/                   fixed file lists + SHA-256
shelfaudit/
  data.py prepare.py splits.py      dataset parsing, preparation, fixed splits
  detector.py train.py              F1  YOLO wrapper, multi-scale / tiled inference, training
  features.py colour.py gallery.py  F2  embeddings, colour verification, gallery index
  local_features.py                 F2a ORB / SIFT + ratio test + RANSAC (classical baseline, C5)
  recognizer.py                     F2/F3/F6 retrieval, open-set decision, add / remove SKU
  rows.py planogram.py              F4  row grouping, sequence alignment, slot statuses
  violations.py                     F5  seeded violation injection with known answers
  pipeline.py report.py             F7  end-to-end audit, annotated image, JSON, CSV
  evaluate.py eval*.py metrics.py   tune + evaluate (A1-A6, ablations, latency, failure cases)
  enroll.py history.py              REMEMBER many products at once, REVIEW dated audit history
  app.py cli.py                     Gradio demo (Audit / Gallery / History), command line
tests/test_core.py        unit tests
notebooks/                Colab notebook that runs everything on a T4
scripts/windows/          setup, local run, demo launchers (demo.ps1, START_DEMO.bat, START_ONLINE_DEMO.bat)
scripts/report/ scripts/audit/  report builder, audit and archive scripts
docs/                     report, AI-usage log (C13), viva guide + Bengali cheat sheet, audit, hand-off notes
results/                  metric files written by `evaluate`
```

## Reproducibility (C10)

* Pinned versions: `requirements.txt` (the Colab run stores its exact environment in
  `results/environment_colab.txt`).
* One seed (`seed: 437`) drives splits, synthetic gallery views and violation injection.
* `python -m shelfaudit evaluate` regenerates every number in `results/` from scratch
  (cached score matrices under `artifacts/cache` can be deleted to force recomputation).

## Licences and credits

Code in this repository: for coursework. Datasets and pretrained weights keep their own
licences: Grocery Products (academic research only), SKU-110K (academic use), Ultralytics YOLO11
(AGPL-3.0), DINOv2 (Apache-2.0), OpenAI CLIP (MIT), ResNet-50 weights from torchvision (BSD-3).
The planogram alignment follows the edit-distance idea suggested in the brief; the reference code
`laitalaj/cvpce` was read to understand the planogram file format (its code is not used).
See `docs/AI_USAGE_LOG.md` for how AI assistance was used.
