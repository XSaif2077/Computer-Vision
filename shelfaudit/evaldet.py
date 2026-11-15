"""Detector evaluation: A1 (SKU-110K mAP@0.5), A2 (GP-180 proposal recall) and the inference-mode ablation."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from . import data
from .config import path_of
from .features import load_rgb
from .metrics import average_precision, match_detections
from .splits import load_split


def sku110k_official_map(cfg: dict) -> dict:
    """A1 with the standard Ultralytics validator on OUR fixed subset of the official test split.

    Plots (PR curve, F1 curve, confusion matrix, example predictions) go to ``results/sku110k_test/``.
    """
    from ultralytics import YOLO

    from .train import write_data_yaml

    model = YOLO(str(path_of(cfg, "detector_weights")))
    imgsz = int(cfg["detector"]["train"]["imgsz"])
    metrics = model.val(data=str(write_data_yaml(cfg)), split="test", imgsz=imgsz, batch=8, conf=0.001, iou=0.6,
                        max_det=int(cfg["detector"]["infer"]["max_det"]), workers=2, plots=True, verbose=False,
                        project=str(path_of(cfg, "results_dir")), name="sku110k_test", exist_ok=True)
    # The validator silently skips images it cannot decode; report how many it really scored.
    subset = load_split(cfg, "sku110k_test_subset")
    evaluated, ignored, restored = len(subset), [], 0
    cache_file = path_of(cfg, "sku110k_root") / "labels.cache"
    try:
        cache = np.load(cache_file, allow_pickle=True).item()
        listed = {Path(entry["im_file"]).name for entry in cache["labels"]}
        ignored = sorted(set(subset) - listed)
        evaluated = len(set(subset) & listed)
        restored = sum("restored and saved" in str(m) for m in cache.get("msgs", []))
    except Exception as error:                                   # cache format changed: keep the list size
        ignored = [f"(could not read {cache_file.name}: {error})"]
    return {
        "images": evaluated, "images_in_subset": len(subset), "ignored_unreadable": ignored,
        "jpegs_restored_by_validator": restored, "imgsz": imgsz,
        "map50": round(float(metrics.box.map50), 4), "map50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4), "recall": round(float(metrics.box.mr), 4),
    }


def _sku110k_ground_truth(cfg: dict, name: str, width: int, height: int) -> np.ndarray:
    """Boxes of one SKU-110K image in pixels, read from its YOLO label file."""
    label_file = path_of(cfg, "sku110k_root") / "labels" / (name.rsplit(".", 1)[0] + ".txt")
    rows = np.loadtxt(label_file, ndmin=2)
    xc, yc, w, h = rows[:, 1] * width, rows[:, 2] * height, rows[:, 3] * width, rows[:, 4] * height
    return np.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], axis=1)


def variant(cfg: dict, **infer_overrides) -> dict:
    """A copy of the config with some ``detector.infer`` values replaced."""
    other = copy.deepcopy(cfg)
    other["detector"]["infer"].update(infer_overrides)
    return other


# Candidate inference settings.  Small network inputs suit large close-up products (GP-180),
# large inputs and tiles suit the small products of dense shelves (SKU-110K).
INFERENCE_VARIANTS = {
    "single 320": {"mode": "single", "imgsz": 320},
    "single 640": {"mode": "single", "imgsz": 640},
    "single 960": {"mode": "single", "imgsz": 960},
    "single 1280": {"mode": "single", "imgsz": 1280},
    "multiscale 320+640": {"mode": "multiscale", "scales": [320, 640]},
    "multiscale 320+640+1280": {"mode": "multiscale", "scales": [320, 640, 1280]},
    "tiled 2x2 @960": {"mode": "tiled", "imgsz": 960, "tile_grid": [2, 2]},
}


def sku110k_mode_ablation(cfg: dict, n_images: int, log=print) -> dict:
    """AP@0.5 of every inference mode on the first ``n_images`` of the fixed SKU-110K test subset.

    Uses our own AP implementation (``metrics.average_precision``) because merged multi-pass
    detections cannot go through the Ultralytics validator.  Each image is decoded once and
    passed to every mode.
    """
    from .detector import ProductDetector

    names = load_split(cfg, "sku110k_test_subset")[:n_images]
    images_dir = path_of(cfg, "sku110k_root") / "images"
    detectors = {label: ProductDetector(variant(cfg, **overrides)) for label, overrides in INFERENCE_VARIANTS.items()}
    pooled = {label: ([], []) for label in detectors}
    n_gt = 0
    for name in names:
        image = load_rgb(images_dir / name)
        truth = _sku110k_ground_truth(cfg, name, image.shape[1], image.shape[0])
        n_gt += len(truth)
        for label, detector in detectors.items():
            boxes, scores = detector.detect(image, conf=0.001)
            tp, _ = match_detections(boxes, scores, truth, float(cfg["eval"]["iou_threshold"]))
            pooled[label][0].append(tp)
            pooled[label][1].append(scores)
    results = {}
    for label, (tps, scores) in pooled.items():
        ap = average_precision(np.concatenate(tps), np.concatenate(scores), n_gt)
        results[label] = {"ap50": round(ap, 4), "images": len(names)}
        log(f"  SKU-110K {label}: AP@0.5 {ap:.4f}")
    return results


def gp180_ground_truth(record: dict) -> np.ndarray:
    """Annotated boxes of a GP-180 image, clipped to the image, duplicates removed."""
    boxes = [data.clip_box(o["box"], record["width"], record["height"]) for o in record["objects"]
             if "duplicate_of" not in o]
    return np.array(boxes, dtype=np.float32).reshape(-1, 4)


def gp180_detections(cfg: dict, split: str, detector, conf: float, mode: str | None = None) -> dict:
    """Run the detector once on every image of a split -> ``{image_id: (boxes, scores)}``."""
    out = {}
    for image_id in load_split(cfg, split):
        record = data.load_record(path_of(cfg, "prepared_dir"), image_id)
        image = load_rgb(path_of(cfg, "grocery_root") / record["image"])
        out[image_id] = detector.detect(image, conf=conf, mode=mode)
    return out


def gp180_recall(cfg: dict, split: str, detections: dict, conf: float) -> dict:
    """A2: fraction of annotated products covered by a detection with IoU >= 0.5 (scores >= ``conf``)."""
    matched = total = n_detections = 0
    per_image = {}
    for image_id, (boxes, scores) in detections.items():
        record = data.load_record(path_of(cfg, "prepared_dir"), image_id)
        truth = gp180_ground_truth(record)
        keep = scores >= conf
        tp, _ = match_detections(boxes[keep], scores[keep], truth, float(cfg["eval"]["iou_threshold"]))
        matched += int(tp.sum())
        total += len(truth)
        n_detections += int(keep.sum())
        per_image[image_id] = {"ground_truth": len(truth), "matched": int(tp.sum()), "detections": int(keep.sum())}
    return {"split": split, "conf": conf, "recall_pct": round(100.0 * matched / max(1, total), 2), "matched": matched,
            "ground_truth": total, "detections_per_image": round(n_detections / max(1, len(detections)), 1),
            "per_image": per_image}
