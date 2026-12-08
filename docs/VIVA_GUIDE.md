# Viva guide - how to explain every part of this project

Requirement C13: *every member must be able to explain any line of the submitted code.*
Read this guide with the source file open next to it. Each section says **what the file does, why
it is built that way, and the questions an examiner is likely to ask.**

Suggested reading order (about 3 hours): `data.py` -> `rows.py` -> `planogram.py` ->
`violations.py` -> `features.py` -> `colour.py` -> `gallery.py` -> `recognizer.py` ->
`detector.py` -> `pipeline.py` -> `report.py` -> `evaluate.py`.

---

## 0. The idea in one minute

A supermarket has thousands of products that change every week, so we must **not** train one
classifier output per product. We split the job:

1. **Where are the products?** A YOLO detector with a single class, "object", trained on SKU-110K.
2. **Which product is each box?** We *retrieve*: compare the crop with one studio image per product
   and take the most similar. A new product only needs its image to be added to the gallery.
3. **Is it a product we do not know?** If nothing in the gallery is convincingly similar -> *unknown*.
4. **Does the shelf match the plan?** Group boxes into rows, read them left to right, and align
   that sequence with the planogram (edit-distance style).

Vocabulary: *SKU* = one product identity (`Food/Tea/44`). *Gallery* = the reference images.
*Embedding* = a vector describing an image. *Open set* = the test may contain classes that are
not in the gallery. *Planogram* = the plan: rows of expected SKUs.

---

## 1. `config.py` and `configs/default.yaml`

* Every path, seed and threshold is in YAML (C10: no hard-coded values).
* Merge order: `default.yaml` < `tuned.yaml` < `local.yaml` < `--set key=value`.
* `tuned.yaml` is **written by the `tune` command from validation data only**. That file is the
  proof that thresholds were not chosen on the test split (C4).

**Q: Why three config files?** Defaults are shared; tuned values are produced by code so they
are reproducible; local paths differ per computer and are not committed.

## 2. `data.py`, `prepare.py`, `splits.py` - data protocol

* GP-180 boxes: each CSV row holds the reference image path and four corner points; we take the
  min/max to get `[x1, y1, x2, y2]`. Some boxes stick out of the photo, so we clip them.
* GP-180 planograms are **graphs**: every node is one facing with links to its neighbours in 8
  directions. `graph_rows` follows the `e` (east) links from every node that has no west
  neighbour; that gives the shelf rows. Rows are then sorted top-to-bottom by the mean y of
  their boxes (node *i* is annotation *i*).
* `splits.py` shuffles with a fixed seed and writes lists plus SHA-256 hashes. `splits` (without
  `--make`) verifies the hashes, and `evaluate`/`tune` call that check before doing anything.

**Q: The brief says 70 GP-180 images, you have 72?** The public archive contains 74 annotated
images in the final annotation batch; two have no usable planogram. We split exactly as the brief
says (20 validation / 50 test) and keep the remaining two as unused spare images.

**Q: Why 3,286 gallery images and not 3,235?** 3,235 is the official list. The archive holds 51
more reference images that were added together with the GP-180 annotations; 104 of the 939
annotated products point to them, so without them those products could never be recognised.

**Q: How do you know you did not tune on test data?** The first git commit contains only the
split lists and hashes. `tune` reads only `gp180_val`. `evaluate` reads `gp180_test` and never
writes a threshold.

## 3. `detector.py`, `train.py` - F1

* YOLO11s starts from COCO weights and is fine-tuned on SKU-110K (8,219 training photos, about
  147 boxes each, one class). `time=1.7` hours is a hard budget (the brief allows 2 GPU-hours).
* SKU-110K photos are 8 megapixels; decoding them every epoch would starve the GPU, so
  `prepare-sku110k` stores training images at 1280 px. Labels are relative, so they stay valid.
* **Scale is the main difficulty.** SKU-110K shows whole shelves (products about 40-60 px tall
  at the network input). GP-180 photos are close-ups: at the same input size a product is
  3-4 times larger than anything seen in training, and the detector misses it. Fix: run the
  network at *smaller* input sizes for close-ups and larger ones (or tiles) for dense shelves,
  then merge - `mode: multiscale` / `tiled`. The mode is chosen on validation images.
* `merge_boxes` = greedy NMS (sort by score, drop a box if IoU >= 0.5 with a kept box) plus one
  extra rule: drop a box if >= 80 % of it lies inside a better box (removes partial boxes from
  tiles and from other scales).

**Q: What is IoU?** Intersection area / union area of two boxes; 1 = identical, 0 = disjoint.
**Q: What is mAP@0.5?** Sort detections by confidence; a detection is correct if IoU >= 0.5 with
an unmatched ground-truth box; AP is the area under the precision-recall curve. With one class
mAP = AP. Our own implementation is in `metrics.py` and is cross-checked with the library value.
**Q: Why class-agnostic?** The detector never needs to change when the assortment changes.
**Q: Why not tile everything?** Tiling cuts large products into pieces; it helps only when
products are small relative to the photo.

## 4. `features.py` - embeddings and synthetic gallery views (F2 b, c)

* `Embedder` pads the crop to a square (keeps the aspect ratio), resizes to 224 x 224,
  normalises, runs a frozen network and L2-normalises the output. With unit-length vectors the
  dot product is the cosine similarity.
* Backbones: **ResNet-50** (CNN trained with ImageNet labels; 2048-d), **DINOv2 ViT-S/14**
  (Vision Transformer trained without labels; 384-d CLS token), **CLIP ViT-B/32** (image tower
  of a model trained on image-text pairs; 512-d).
* Several backbones: vectors are concatenated, so one dot product = sum of the cosines.
* `augment_view` makes "shelf-like" copies of the studio image using only the four operations
  the brief allows (perspective, colour jitter, glare, blur). The gallery vector of a product
  is the **mean** over the original and 4 views - still one studio image per product.

**Q: Why pad instead of squashing?** Squashing changes the aspect ratio differently for crop and
reference; on validation it cost 7 points of top-1.
**Q: Why not fine-tune the embedding?** Not needed to pass, costs GPU budget, and risks
over-fitting to 180 products; the brief asks for retrieval without per-SKU training.
**Q: What is a ViT / CLS token?** The image is cut into 14 x 14-pixel patches, each becomes a
token; self-attention mixes them; the extra CLS token summarises the whole image.

## 5. `colour.py` - classical colour verification (F3 "re-ranking for near-identical variants")

Problem seen on validation: flavour variants (same brand and layout, different colour) get
almost the same DINOv2 embedding, because self-supervised training deliberately ignores colour.

* `colour_layout`: shrink the crop (without an 8 % border) to 8 x 8 pixels in CIE-Lab = "which
  colour is where". The mean lightness is subtracted (robust to exposure).
* `hue_histogram`: grey-world white balance, then a 12 x 3 hue/saturation histogram plus 4 bins
  for unsaturated (white/grey/black) pixels; compared by histogram intersection.
* Final score = cosine(DINOv2) + cosine(CLIP) + 1.0 x layout similarity + 0.5 x hue similarity.

**Q: Why Lab?** Distances in Lab roughly match perceived colour difference and lightness is
separated from colour. **Q: What is grey-world?** Assume the average colour of the crop should be
grey and rescale the channels - removes a yellowish lamp cast.

## 6. `gallery.py`, `recognizer.py` - index, open set, add-a-SKU (F2, F3, F6)

* The index is three aligned arrays (one row per product): embedding, colour layout, hue
  histogram. Search = one matrix product + two cheap colour comparisons. With 3,286 products
  exhaustive search takes milliseconds; no approximate index is needed.
* `add_sku` computes one new row and inserts it; `remove_sku` deletes a row. Nothing is trained.
* **Open-set rule (`openset.py`):** every crop gets a *confidence*; known if `confidence >=
  threshold`. Default: `best + (best - second best)` on the ranking score. A known product has
  one clear winner; an unknown product looks a bit like several siblings.
* `tune` also tries other rules **on validation only** and keeps the default unless one rejects
  >= 1 pp more: other cue weights for the confidence (the ranking itself never changes), the
  **top-1/top-2 ratio** (`1 - second/best`), and **z-norm class-wise calibration** (each product's
  score minus its mean similarity to all other gallery products, divided by their std - products
  with many look-alikes automatically get a higher bar).
* **Leave-product-out (LPO) validation:** each validation crop is scored once with the full gallery
  (known) and once with its own product removed (unknown) -> 235 unknown samples instead of 37.
  The threshold is the largest value that loses at most 3 points of known top-1 on validation.

**Q: Why is a plain similarity threshold not enough?** A good match in bad lighting can score
lower than a wrong-flavour match in good lighting - the two distributions overlap.
**Q: Why can a removed product get a HIGH confidence?** If it looked like exactly one sibling,
removing it leaves that sibling as a clear winner with a big margin (see `tests/test_core.py`,
`test_open_set_rules_and_leave_product_out`). This is the main reason A4 is hard.
**Q: How is A4 computed?** Remove the 657 held-out products from the gallery (delete their score
columns). Crops of those products should be rejected (rejection rate). For the other crops,
compare top-1 accuracy before and after applying the threshold (the drop).

## 7. `local_features.py` - classical baseline (F2 a, C5)

ORB keypoints (binary descriptors, Hamming distance) -> brute-force 2-nearest-neighbour matching
-> Lowe's ratio test (`d1 < 0.75 d2`) -> RANSAC homography on the 20 best candidates -> a
candidate with >= 8 inliers ranks above all unverified ones.

**Q: Why is it slow?** Every crop is matched against all 3,286 gallery images.
**Q: Why does it lose?** Shelf crops are small, blurred and partly glossy; few keypoints repeat.
**Q: What does RANSAC do?** Repeatedly fit a homography to 4 random matches and count how many
other matches agree (inliers); keeps the best model, so wrong matches are ignored.

## 8. `rows.py` - grouping boxes into rows (F4, "slanted photos")

Boxes are visited from left to right. A box joins the row whose **last** box is at a similar
height: `|difference of y-centres| <= 0.5 x smaller box height`; otherwise it starts a new row.
Because only the previous box is compared, a row that drifts up or down across the photo is
followed step by step. The naive alternative (`ycluster`, 1-D clustering of y-centres) fails
when the photo is tilted - see `test_rows_survive_a_slanted_photo`.

## 9. `planogram.py` - alignment and slot statuses (F4)

Needleman-Wunsch global alignment (dynamic programming), used on two levels:

* **Inside a row**: `score[i][j]` = best score for the first *i* slots and first *j* detections.
  Three moves: align slot with detection (+1 if it agrees, -1 if not), leave the slot empty
  (-2, "missing"), leave the detection unassigned (-2, "extra").
* **Between rows**: the same algorithm where the "pair score" of two rows is their inner score.

Statuses: aligned and agreeing -> **correct**; aligned, not agreeing, detection is a known
product -> **misplaced**; aligned, detection rejected by the open-set test -> **unknown**; no
detection -> **missing**. Compliance % = correct slots / all slots.

**Q: Why gap penalty 2 and mismatch 1?** Two swapped neighbours must be reported as two
misplaced products (cost 2), not as one missing plus one extra (cost 4 - 1).
**Q: What does "agree" mean?** See `pipeline.make_agree`: with the `verify` rule the expected SKU
must be among the top-k matches of the detection and within a score margin of the best match
(the planogram is used as a hint); with `top1` it must be the best match.
**Q: Complexity?** O(slots x detections) per row pair - microseconds for a shelf.

## 10. `violations.py` - injected violations (F5, A5)

GP-180 photos comply with their planograms, so we edit the **planogram**: swap two different
neighbours, insert a slot, or remove a slot (10-20 % of the slots, seeded, one edit per row).
Known answers: swap -> both slots misplaced; insert -> missing; remove -> the product standing
there is reported as extra. `score_injection` counts detected edits and false alarms on
unchanged slots.

**Q: Why one edit per row?** A removal followed by an insertion in the same row is
indistinguishable from "everything in between shifted by one", so the answer would not be unique.

## 11. `pipeline.py`, `report.py` - end to end (F7)

`ShelfAuditor.observe` = detect, crop, score against the gallery, open-set decision, rows.
`compare` = alignment with a planogram (fast; reused for many planograms of one photo).
`report.py` draws green / red / orange boxes, dashed magenta boxes where a product is missing,
blue boxes for extras, and writes JSON and CSV.

## 11b. `enroll.py`, `history.py`, `app.py` - Remember and Review (added 2026-11-25)

Added for the teacher's Recognize - Remember - Review rubric (`docs/RECOGNIZE_REMEMBER_REVIEW.md`).

* `enroll.product_ids` turns photo file names into product ids (`parle_g.jpg` + prefix `My/` -> `My/parle_g`;
  non-images are skipped, repeated names get `_2`). `enroll.enrol` calls `Recognizer.add_sku` for each photo.
  That is the same one-row-per-product update as F6: nothing is retrained, and a bad photo is reported, not fatal.
* `history.record` saves one audit's annotated photo + JSON + CSV in a new dated folder
  (`<history_dir>/<YYYYmmdd_HHMMSS>_<photo name>/`) and appends one row to `audit_history.csv`.
  `history.summarise` gives the totals per day for the *History* tab. Only the demo and the `audit` command write
  there, never `tune` or `evaluate`, so the history cannot change any reported number.
* `app.py` has three tabs: *Audit (recognize)*, *Gallery (remember)*, *History (review)*. The threshold slider
  sets `recognition.open_set.thresholds.fusion` in memory for the session only. It starts at the validated value
  (`validated_threshold`), and the YAML files are never written.

Likely questions: *Why does the slider not change the compliance of matching slots?* A slot is CORRECT when the
expected product passes the planogram-aware check (`pipeline.make_agree`). The open-set threshold only decides
whether a NON-matching facing is UNKNOWN (not in the gallery) or MISPLACED (another known product). *Can a demo
spoil the reported results?* No. `scripts/windows/demo.ps1` runs on a copy of the gallery, and `evaluate`
refuses to mix results of other settings (`run_identity.json`).

## 12. `evaluate.py` and friends - how each number is produced

| Number | Function | Notes |
|---|---|---|
| A1 | `evaldet.sku110k_official_map` | library validator on our fixed 600-image test subset |
| A2 | `evaldet.gp180_recall` | greedy matching at IoU 0.5, boxes clipped to the image |
| A3 | `evalrec.evaluate_recognition` | ground-truth crops, full gallery |
| A4 | `evalrec.open_set_view` + `open_set_metrics` | threshold from `tuned.yaml` |
| A5 | `evalcomp.compliance_metrics` | 5 seeded injections per test image |
| A6 | `evallat.pipeline_latency`, `add_sku_latency` | 100 runs after 10 warm-up runs, model loading excluded |
| Ablations | `evaluate.ABLATION_METHODS`, `sku110k_mode_ablation`, top-1 rule, naive rows | each switches one component off |

## 13. Live change at the viva (15 minutes)

Use a **held-out test image** (C11) - `s2_11` is in `splits/gp180_test.txt` and shows Food/Tea/44 and
Food/Tea/45, neither of which is in the open-set "unknown" list. `remove-sku` / `add-sku` and the demo's
*Gallery* tab **save** the gallery index, so rehearse on a copy and leave the evaluated index untouched:

Easiest: double-click `D:\CV\START_DEMO.bat`, or run `.\scripts\windows\demo.ps1`; both start the demo on a copy of the gallery (`D:\CV\work\demo_index`;
`-Fresh` resets it). The same steps on the command line, on that copy:

```powershell
$v = "--set", "paths.index_dir=D:/CV/work/demo_index"          # the copy made by demo.ps1
python -m shelfaudit @v remove-sku Food/Tea/44 Food/Tea/45
python -m shelfaudit @v audit s2_11 --out outputs/viva_removed   # these slots now show UNKNOWN or MISPLACED
python -m shelfaudit @v add-sku Food/Tea/44
python -m shelfaudit @v add-sku Food/Tea/45                      # one studio image each, seconds, no retraining
# hand-edit the planogram: save the "planogram" part of data/prepared/s2_11.json as my.json, change a SKU, then
python -m shelfaudit @v audit s2_11 --planogram my.json --out outputs/viva_edited
python -m shelfaudit history                                     # every audit above, with date and time
```

In the demo: *2 · Gallery* -> forget / remember (one product, or several photos at once); *1 · Audit* ->
choose `s2_11 (test)`, edit the JSON, *Run audit*, download the annotated image, JSON and CSV; *3 · History*
-> every audit with date and time, re-open one, download the CSV. (Rehearsed on 2026-11-15 and 2026-11-25; see
`docs/audit/METHODOLOGY_AUDIT.md` and `docs/RECOGNIZE_REMEMBER_REVIEW.md`, which also has a demo with your own
products for the teacher's Recognize - Remember - Review rubric.)

## 14. Honest limitations to mention before being asked

* Near-identical variants in the *same* colour are still confused (no text reading); a swap of two such
  look-alikes is usually not flagged (rehearsal 2026-11-25), so demo with clearly different products.
* The demo's threshold slider only changes how a product that does NOT match its slot is labelled (UNKNOWN below
  it, MISPLACED above it), for the current session; the reported results use the validated value 1.41.
* Unknown-product rejection depends on a threshold tuned on only 20 validation images.
* GP-180 annotations skip some visible products (e.g. half-visible ones at the border), so
  precision of the detector cannot be measured there; such boxes are reported as *extra*.
* Row grouping assumes products of one row have similar vertical centres; a very small item next
  to a very tall one starts its own row (this matches the reference planograms).
