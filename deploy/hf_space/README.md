---
title: Shelf Planogram Audit
emoji: 🛒
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Recognize, remember and review products on shelves
---

# Retail shelf planogram audit - CSE437 Project 5

Online demo of a course project: check whether a store shelf matches its **planogram** (the intended layout),
with **open-set** product recognition. It follows the course rubric **Recognize - Remember - Review**:

1. **Audit (recognize)** - a YOLO11s detector (trained on SKU-110K) finds every product; each crop is matched
   against a gallery with DINOv2 + CLIP embeddings and a colour check; products that match nothing well are
   called *unknown*. The shelf rows are aligned with the planogram and every slot is marked *correct*,
   *misplaced*, *missing* or *unknown*.
2. **Gallery (remember)** - add a new product from **one photo** in a fraction of a second; nothing is retrained.
3. **History (review)** - every audit with date and time, re-open a past audit, download JSON / CSV reports.

PROJECT_LINKS

## How to try it

The dataset shelf photos cannot be shared (their licence allows academic research only), so use **your own
photos**: upload or photograph a shelf, press **Draft planogram from photo**, correct the product ids, then
**Run audit**. Change one id, or press **Inject violations**, and run it again to see a violation being caught.
Remember your own products in the **Gallery** tab (one photo each; the file name becomes the product id).

Your photos, gallery changes and audit history are private to your browser tab and are deleted when you close it.
The Space runs on a shared free CPU, so an audit takes several seconds, and after a few idle days it sleeps and
needs a minute or two to wake up.

## What is inside

* `shelfaudit/` and `configs/` - the project code and its settings; `configs/tuned.yaml` holds the values that
  were chosen on validation data only (for example the open-set threshold 1.4149).
* `assets/sku110k_yolo11s.pt` - the trained product detector.
* `assets/index/fusion/` - the gallery: embeddings and colour descriptors of 3,286 Grocery Products reference
  images (**no images**).

## Results on the fixed test split (from the project report, not measured on this Space)

| | Target | Measured | Status |
|---|---|---|---|
| A1 | SKU-110K test mAP@0.5 ≥ 0.80 | 0.937 on 599 test images | PASS |
| A2 | GP-180 test recall@IoU 0.5 ≥ 85 % | 97.1 % (639 / 658 products) | PASS |
| A3 | top-1 ≥ 65 % and top-5 ≥ 85 % | 80.5 % / 97.0 % (658 crops, 3,286-product gallery) | PASS |
| A4 | ≥ 70 % unknown rejected, known top-1 drop ≤ 5 pp | 40.3 % of 134 unknown crops rejected, drop 4.4 pp | **MISS** |
| A5 | ≥ 80 % injected violations detected, ≤ 10 % false alarms | 82.1 % of 504 detected, 8.2 % false alarms | PASS |
| A6 | ≤ 5 s per image on a T4, new product ≤ 30 s | RTX 3050 laptop GPU mean 0.38 s (p95 0.54 s), laptop CPU mean 1.96 s (p95 3.11 s), new product 0.13 s | not measured on a T4 |

A4 is a known weakness: an unknown product is often taken for a look-alike sibling (another flavour of the same
brand). The times above were measured on the project laptop, not on this Space.

## Credits and licences

Datasets: Grocery Products (George & Floerkemeier, ECCV 2014; academic research only) with the GP-180
planograms (Tonioni & Di Stefano, 2017), SKU-110K (Goldman et al., CVPR 2019; academic, non-commercial use).
Models: Ultralytics YOLO11 (AGPL-3.0), DINOv2 (Apache-2.0), OpenAI CLIP via open_clip (MIT). This demo is for
non-commercial academic use only.
