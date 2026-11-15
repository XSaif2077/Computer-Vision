# Shelf audit - planogram compliance with open-set SKU recognition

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
python -m shelfaudit list-skus --contains Tea
python -m shelfaudit --set detector.infer.conf=0.3 audit s2_10    # override any config value
```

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

Download Grocery Products from the link in the course brief and extract it. If the data lives
elsewhere, create `configs/local.yaml`:

```yaml
paths:
  grocery_root: E:/CV/Grocery_products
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
  app.py cli.py                     Gradio demo, command line
tests/test_core.py        unit tests
notebooks/                Colab notebook that runs everything on a T4
docs/                     report, AI-usage log (C13), viva guide, hand-off notes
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
