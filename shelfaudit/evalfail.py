"""Error analysis material (C7): export failure cases as small picture strips plus a JSON list."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import data
from .config import path_of
from .features import letterbox_square, load_rgb
from .report import short_name


def _tile(image: np.ndarray, caption: str, size: int = 224) -> np.ndarray:
    tile = np.full((size + 44, size, 3), 255, dtype=np.uint8)
    tile[:size] = letterbox_square(image, size, True, (255, 255, 255))
    for line, text in enumerate(caption.split("\n")[:2]):
        cv2.putText(tile, text, (4, size + 17 + 19 * line), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return tile


def _save_strip(tiles: list[np.ndarray], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(np.concatenate(tiles, axis=1), cv2.COLOR_RGB2BGR))


def recognition_failures(cfg: dict, method: str, split: str, out_dir: Path, limit: int) -> list[dict]:
    """Wrong top-1 results on ground-truth crops: strip = crop | predicted reference | true reference."""
    from .evalrec import gallery_products, gt_crops, score_matrix

    scores, skus, labels = score_matrix(cfg, method, split)
    crops, _, keys = gt_crops(cfg, split)
    products = gallery_products(cfg)
    column = {sku: j for j, sku in enumerate(skus)}
    best = scores.argmax(axis=1)
    wrong = [i for i in range(len(labels)) if skus[best[i]] != labels[i]]
    wrong.sort(key=lambda i: -(scores[i, best[i]] - scores[i, column[labels[i]]]))      # most confident mistakes first
    cases = []
    for rank, i in enumerate(wrong[:limit]):
        predicted, truth = skus[best[i]], labels[i]
        true_rank = 1 + int((scores[i] > scores[i, column[truth]]).sum())
        height, width = crops[i].shape[:2]
        case = {
            "kind": "recognition", "image_id": keys[i][0], "object": keys[i][1], "true_sku": truth,
            "predicted_sku": predicted, "true_rank": true_rank, "score_predicted": round(float(scores[i, best[i]]), 3),
            "score_true": round(float(scores[i, column[truth]]), 3), "crop_size": [width, height],
            "same_category": predicted.rsplit("/", 1)[0] == truth.rsplit("/", 1)[0],
            "file": f"recognition_{rank:02d}_{keys[i][0]}_{keys[i][1]}.jpg",
        }
        _save_strip([
            _tile(crops[i], f"shelf crop {width}x{height}\n{keys[i][0]}"),
            _tile(load_rgb(products[predicted]), f"PREDICTED {short_name(predicted)}\nscore {case['score_predicted']}"),
            _tile(load_rgb(products[truth]), f"TRUE {short_name(truth)} (rank {true_rank})\nscore {case['score_true']}"),
        ], out_dir / case["file"])
        cases.append(case)
    return cases


def detection_failures(cfg: dict, split: str, detections: dict, conf: float, out_dir: Path, limit: int) -> list[dict]:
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
        for k in np.where(best < float(cfg["eval"]["iou_threshold"]))[0]:
            cases.append({"kind": "detection", "image_id": image_id, "box": [float(v) for v in truth[k]],
                          "best_iou": round(float(best[k]), 3)})
    cases.sort(key=lambda c: c["best_iou"])
    for rank, case in enumerate(cases[:limit]):
        record = data.load_record(path_of(cfg, "prepared_dir"), case["image_id"])
        image = load_rgb(path_of(cfg, "grocery_root") / record["image"]).copy()
        x1, y1, x2, y2 = [int(v) for v in case["box"]]
        cv2.rectangle(image, (x1, y1), (x2, y2), (225, 40, 40), 10)
        pad = int(0.6 * max(x2 - x1, y2 - y1))
        context = image[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
        case["file"] = f"detection_{rank:02d}_{case['image_id']}.jpg"
        _save_strip([_tile(context, f"missed product, best IoU {case['best_iou']}\n{case['image_id']}", 320)],
                    out_dir / case["file"])
    return cases[:limit]


def save_cases(cases: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "failures.json", "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=1)
