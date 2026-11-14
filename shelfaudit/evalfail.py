"""Error analysis material (C7): failure cases as picture strips, grouped by cause, with a proposed fix.

Outputs in ``results/failures/``: one JPEG per exported case, ``failures.json`` (every case with
its cause) and ``failures.md`` (counts per cause over the WHOLE test split, the exported
examples and one proposed fix per group).  Causes are assigned by simple, documented rules:

* recognition (closed set, wrong top-1):
  - *near-identical variant* - prediction from the same category folder and the true product in the top 5;
  - *small / low-resolution crop* - shorter crop side below ``SMALL_CROP_PX``;
  - *large appearance gap* - everything else (true product ranked far down).
* open set (held-out protocol, threshold from validation):
  - *unknown accepted as a sibling* - an unknown crop was accepted and matched to a product of its own category;
  - *unknown accepted (other)* - accepted and matched to another category;
  - *known product rejected* - a correctly recognised known crop fell below the threshold.
* detection (GP-180 product without a matching box):
  - *cut by the image border*, *localisation error* (0.1 <= IoU < 0.5) or *missed completely* (IoU < 0.1).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import data
from .config import path_of
from .features import letterbox_square, load_rgb
from .report import short_name

SMALL_CROP_PX = 80

FIXES = {
    "near-identical variant": "read the package text (OCR) or verify the top candidates geometrically "
                              "(SIFT inlier coverage on the full-resolution crop)",
    "small / low-resolution crop": "re-crop from the full-resolution photo with context and upsample; "
                                   "tiled detector inference keeps small products sharper",
    "large appearance gap": "more realistic synthetic gallery views (reflections, curved packages, "
                            "shelf-edge occlusion) or a light embedding fine-tune on SKU-110K crops",
    "unknown accepted as a sibling": "class-wise calibration against sibling products, or geometric "
                                     "verification before accepting a match",
    "unknown accepted (other)": "raise the threshold for products with many look-alikes (z-norm rule)",
    "known product rejected": "per-product thresholds learned from synthetic views of each product",
    "cut by the image border": "ignore facings cut by the border, or stitch overlapping shelf photos",
    "localisation error": "higher-resolution or tiled inference; merge split boxes of one product",
    "missed completely": "lower detection confidence for the audit and add a smaller inference scale",
}


def _tile(image: np.ndarray, caption: str, size: int = 224) -> np.ndarray:
    tile = np.full((size + 44, size, 3), 255, dtype=np.uint8)
    tile[:size] = letterbox_square(image, size, True, (255, 255, 255))
    for line, text in enumerate(caption.split("\n")[:2]):
        cv2.putText(tile, text[:38], (4, size + 17 + 19 * line), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1,
                    cv2.LINE_AA)
    return tile


def _save_strip(tiles: list[np.ndarray], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    height = max(t.shape[0] for t in tiles)
    tiles = [np.pad(t, ((0, height - t.shape[0]), (0, 0), (0, 0)), constant_values=255) for t in tiles]
    cv2.imwrite(str(path), cv2.cvtColor(np.concatenate(tiles, axis=1), cv2.COLOR_RGB2BGR))


def _export(cases: list[dict], per_cause: int, draw) -> list[dict]:
    """Export up to ``per_cause`` cases of every cause (the most informative first)."""
    exported, taken = [], {}
    for case in cases:
        if taken.get(case["cause"], 0) >= per_cause:
            continue
        taken[case["cause"]] = taken.get(case["cause"], 0) + 1
        draw(case)
        exported.append(case)
    return exported


def recognition_failures(cfg: dict, method: str, split: str, out_dir: Path, per_cause: int) -> tuple[list, dict]:
    """Wrong top-1 results on ground-truth crops: strip = crop | predicted reference | true reference."""
    from .evalrec import gallery_products, scored

    result = scored(cfg, method, split)
    scores, skus, labels, crops, keys = (result[k] for k in ("s_rank", "skus", "labels", "crops", "keys"))
    products = gallery_products(cfg)
    column = {sku: j for j, sku in enumerate(skus)}
    best = scores.argmax(axis=1)
    cases = []
    for i in range(len(labels)):
        if skus[best[i]] == labels[i] or labels[i] not in column:
            continue
        predicted, truth = skus[best[i]], labels[i]
        true_rank = 1 + int((scores[i] > scores[i, column[truth]]).sum())
        height, width = crops[i].shape[:2]
        same_category = predicted.rsplit("/", 1)[0] == truth.rsplit("/", 1)[0]
        if min(height, width) < SMALL_CROP_PX:
            cause = "small / low-resolution crop"
        elif same_category and true_rank <= 5:
            cause = "near-identical variant"
        else:
            cause = "large appearance gap"
        cases.append({"kind": "recognition", "cause": cause, "index": i, "image_id": keys[i][0], "object": keys[i][1],
                      "true_sku": truth, "predicted_sku": predicted, "true_rank": true_rank,
                      "score_predicted": round(float(scores[i, best[i]]), 3),
                      "score_true": round(float(scores[i, column[truth]]), 3), "crop_size": [width, height],
                      "same_category": same_category})
    cases.sort(key=lambda c: -(c["score_predicted"] - c["score_true"]))      # most confident mistakes first
    counts = _count(cases)

    def draw(case):
        i = case.pop("index")
        case["file"] = f"recognition_{case['image_id']}_{case['object']}.jpg"
        _save_strip([
            _tile(crops[i], f"shelf crop {case['crop_size'][0]}x{case['crop_size'][1]}\n{case['image_id']}"),
            _tile(load_rgb(products[case["predicted_sku"]]),
                  f"PREDICTED {short_name(case['predicted_sku'])}\nscore {case['score_predicted']}"),
            _tile(load_rgb(products[case["true_sku"]]),
                  f"TRUE {short_name(case['true_sku'])} (rank {case['true_rank']})\nscore {case['score_true']}"),
        ], out_dir / case["file"])

    return _export(cases, per_cause, draw), counts


def open_set_failures(cfg: dict, method: str, split: str, out_dir: Path, per_cause: int) -> tuple[list, dict]:
    """False accepts and false rejects of the open-set decision (official held-out protocol)."""
    from .evalrec import _gallery_components, _views, gallery_products, scored
    from .splits import load_split

    result = scored(cfg, method, split)
    recognizer = result["recognizer"]
    held_out = set(load_split(cfg, "gallery_unknown"))
    settings = recognizer.open_set_settings
    views = _views(result, settings, held_out, _gallery_components(result, [settings]))["heldout"]
    keep = [j for j, sku in enumerate(result["skus"]) if sku not in held_out]
    kept = [result["skus"][j] for j in keep]
    predicted = result["s_rank"][:, keep].argmax(axis=1)
    threshold = recognizer.threshold
    products = gallery_products(cfg)
    cases = []
    for i, label in enumerate(result["labels"]):
        accepted = views["conf"][i] >= threshold
        guess = kept[predicted[i]]
        if views["is_unknown"][i] and accepted:
            sibling = guess.rsplit("/", 1)[0] == label.rsplit("/", 1)[0]
            cause = "unknown accepted as a sibling" if sibling else "unknown accepted (other)"
        elif not views["is_unknown"][i] and not accepted and guess == label:
            cause = "known product rejected"
        else:
            continue
        cases.append({"kind": "open_set", "cause": cause, "index": i, "image_id": result["keys"][i][0],
                      "object": result["keys"][i][1], "true_sku": label, "accepted_as": guess,
                      "confidence": round(float(views["conf"][i]), 4), "threshold": round(float(threshold), 4)})
    cases.sort(key=lambda c: -abs(c["confidence"] - c["threshold"]))          # clearest mistakes first
    counts = _count(cases)

    def draw(case):
        i = case.pop("index")
        case["file"] = f"openset_{case['image_id']}_{case['object']}.jpg"
        tiles = [_tile(result["crops"][i], f"{case['cause'][:30]}\nconf {case['confidence']} / thr {case['threshold']}")]
        tiles.append(_tile(load_rgb(products[case["accepted_as"]]), f"best gallery match\n{short_name(case['accepted_as'])}"))
        if case["true_sku"] != case["accepted_as"]:
            tiles.append(_tile(load_rgb(products[case["true_sku"]]), f"TRUE (not in gallery)\n{short_name(case['true_sku'])}"))
        _save_strip(tiles, out_dir / case["file"])

    return _export(cases, per_cause, draw), counts


def detection_failures(cfg: dict, split: str, detections: dict, conf: float, out_dir: Path,
                       per_cause: int) -> tuple[list, dict]:
    """Annotated products without a matching detection: strip = missed product with some context."""
    from .evaldet import gp180_ground_truth
    from .metrics import iou_matrix

    cases = []
    for image_id, (boxes, scores) in detections.items():
        record = data.load_record(path_of(cfg, "prepared_dir"), image_id)
        truth = gp180_ground_truth(record)
        boxes = boxes[scores >= conf]
        ious = iou_matrix(truth, boxes) if len(boxes) else np.zeros((len(truth), 0))
        best = ious.max(axis=1) if ious.shape[1] else np.zeros(len(truth))
        margin_x, margin_y = 0.01 * record["width"], 0.01 * record["height"]
        for k in np.where(best < float(cfg["eval"]["iou_threshold"]))[0]:
            x1, y1, x2, y2 = truth[k]
            at_border = x1 <= margin_x or y1 <= margin_y or x2 >= record["width"] - margin_x or \
                y2 >= record["height"] - margin_y
            if at_border:
                cause = "cut by the image border"
            elif best[k] >= 0.1:
                cause = "localisation error"
            else:
                cause = "missed completely"
            cases.append({"kind": "detection", "cause": cause, "image_id": image_id,
                          "box": [round(float(v), 1) for v in truth[k]], "best_iou": round(float(best[k]), 3)})
    cases.sort(key=lambda c: c["best_iou"])
    counts = _count(cases)

    def draw(case):
        record = data.load_record(path_of(cfg, "prepared_dir"), case["image_id"])
        image = load_rgb(path_of(cfg, "grocery_root") / record["image"]).copy()
        x1, y1, x2, y2 = [int(v) for v in case["box"]]
        cv2.rectangle(image, (x1, y1), (x2, y2), (225, 40, 40), 10)
        pad = int(0.6 * max(x2 - x1, y2 - y1))
        context = image[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
        case["file"] = f"detection_{case['image_id']}_{x1}_{y1}.jpg"
        _save_strip([_tile(context, f"{case['cause']}\nbest IoU {case['best_iou']} - {case['image_id']}", 320)],
                    out_dir / case["file"])

    return _export(cases, per_cause, draw), counts


def _count(cases: list[dict]) -> dict:
    counts = {}
    for case in cases:
        counts[case["cause"]] = counts.get(case["cause"], 0) + 1
    return counts


def write_summary(out_dir: Path, groups: dict, compliance: dict | None = None) -> None:
    """``failures.json`` + ``failures.md``.  ``groups`` maps kind -> (exported cases, counts over the split)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    every_case = [case for exported, _ in groups.values() for case in exported]
    with open(out_dir / "failures.json", "w", encoding="utf-8") as f:
        json.dump(every_case, f, indent=1)
    lines = ["# Failure cases grouped by cause (test split)", "",
             f"{len(every_case)} cases exported as images. Counts are over the whole test split.", "",
             "| Kind | Cause | Count | Exported images | Proposed fix |", "|---|---|---|---|---|"]
    for kind, (exported, counts) in groups.items():
        for cause, count in sorted(counts.items(), key=lambda item: -item[1]):
            files = ", ".join(c["file"] for c in exported if c["cause"] == cause)
            lines.append(f"| {kind} | {cause} | {count} | {files} | {FIXES.get(cause, '')} |")
    if compliance:
        base = compliance["baseline"]
        lines += ["", "## False alarms on the UNMODIFIED planograms (baseline audit), by reported status", "",
                  f"Slots: {base['slots']}; flagged although nothing was changed: {base['slots'] - base['correct']} "
                  f"(misplaced {base['misplaced']}, missing {base['missing']}, unknown {base['unknown']}); "
                  f"extra detections: {base['extra']}.",
                  "", "Fixes: *missing* = detector misses (see detection rows), *misplaced* = recognition confusions, "
                  "*unknown* = open-set rejections of known products."]
    (out_dir / "failures.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
