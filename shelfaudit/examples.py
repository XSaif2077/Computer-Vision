"""Qualitative examples for the report and the demo (F7): written to ``results/examples/``.

For a few test images (the ones with the most annotated products):

* ``<id>_original_annotated.jpg / _report.json / _report.csv`` - audit against the true planogram;
* ``<id>_injected_*`` + ``<id>_injected_truth.json`` - audit against a seeded violation-injected planogram;
* ``<id>_detections.jpg`` - ground-truth boxes (green) and detector boxes (red, with confidence);
* ``recognition_correct_<k>.jpg`` - correctly recognised crops next to their gallery image.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import data
from .config import path_of
from .evalfail import _save_strip, _tile
from .features import load_rgb
from .report import save_report, short_name
from .splits import load_split
from .violations import inject_violations


def pick_images(cfg: dict, split: str, n: int) -> list[str]:
    records = [data.load_record(path_of(cfg, "prepared_dir"), i) for i in load_split(cfg, split)]
    records.sort(key=lambda r: (-len(r["objects"]), r["image_id"]))
    return [r["image_id"] for r in records[:n]]


def draw_detections(image: np.ndarray, truth, boxes, scores) -> np.ndarray:
    canvas = image.copy()
    thickness = max(2, int(round(max(canvas.shape[:2]) / 400)))
    for x1, y1, x2, y2 in truth:
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (40, 200, 60), thickness + 2)
    for (x1, y1, x2, y2), score in zip(boxes, scores):
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (230, 40, 40), thickness)
        cv2.putText(canvas, f"{score:.2f}", (int(x1) + 4, int(y1) + 12 * thickness), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4 * thickness, (230, 40, 40), max(1, thickness // 2), cv2.LINE_AA)
    return canvas


def export_examples(cfg: dict, auditor, split: str, out_dir: Path, detections: dict | None = None) -> list[str]:
    from .evaldet import gp180_ground_truth

    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for image_id in pick_images(cfg, split, int(cfg["eval"]["examples"])):
        record = data.load_record(path_of(cfg, "prepared_dir"), image_id)
        image = load_rgb(path_of(cfg, "grocery_root") / record["image"])
        truth = gp180_ground_truth(record)
        if detections is not None:
            boxes, scores = detections[image_id]
            observed = auditor.observe(image, boxes, scores)
            canvas = draw_detections(image, truth, boxes, scores)
            cv2.imwrite(str(out_dir / f"{image_id}_detections.jpg"), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            written.append(f"{image_id}_detections.jpg")
        else:
            observed = auditor.observe(image, truth)
        planogram = record["planogram"]
        save_report(auditor.compare(observed, planogram), image, out_dir, f"{image_id}_original")
        edited, injected_truth = inject_violations(planogram, f"{cfg['seed']}:example:{image_id}",
                                                   cfg["violations"]["rate_range"], cfg["violations"]["kinds"],
                                                   auditor.recognizer.skus)
        save_report(auditor.compare(observed, edited), image, out_dir, f"{image_id}_injected")
        with open(out_dir / f"{image_id}_injected_truth.json", "w", encoding="utf-8") as f:
            json.dump({"planogram": edited, "truth": injected_truth}, f, indent=1)
        written += [f"{image_id}_original_annotated.jpg", f"{image_id}_injected_annotated.jpg"]

    # correctly recognised ground-truth crops (one strip of six)
    from .evalrec import gallery_products, scored

    result = scored(cfg, cfg["recognition"]["method"], split)
    products = gallery_products(cfg)
    best = result["s_rank"].argmax(axis=1)
    correct = [i for i in range(len(result["labels"])) if result["skus"][best[i]] == result["labels"][i]]
    step = max(1, len(correct) // 6)
    tiles = []
    for i in correct[::step][:6]:
        tiles.append(_tile(result["crops"][i], f"shelf crop\n{result['keys'][i][0]}", 160))
        tiles.append(_tile(load_rgb(products[result["labels"][i]]), f"gallery\n{short_name(result['labels'][i])}", 160))
    if tiles:
        _save_strip(tiles, out_dir / "recognition_correct.jpg")
        written.append("recognition_correct.jpg")
    return written
