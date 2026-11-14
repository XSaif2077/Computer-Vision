"""F1: fine-tune the class-agnostic product detector on SKU-110K (requirement: <= 2 GPU-hours on a T4).

``python -m shelfaudit prepare-sku110k``  downloads SKU-110K and converts its CSV boxes to YOLO labels.
``python -m shelfaudit train``            fine-tunes a COCO-pretrained YOLO with a hard time budget.

SKU-110K has a single class ("object"), so the detector learns *where products are* and nothing
about which product it is - exactly what a class-agnostic proposal stage needs.
"""
from __future__ import annotations

import csv
import json
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path

from .config import path_of
from . import data


# --------------------------------------------------------------------------- dataset
def _save_image(raw: bytes, target: Path, max_side: int) -> None:
    """Write one image; training/validation images are shrunk so that their longer side is ``max_side``."""
    import cv2
    import numpy as np

    if max_side and target.name.startswith(("train_", "val_")):
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is not None and max(image.shape[:2]) > max_side:
            scale = max_side / max(image.shape[:2])
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(target), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
            return
    target.write_bytes(raw)


def prepare_sku110k(cfg: dict) -> dict:
    """Download (if needed) and convert SKU-110K into the layout Ultralytics expects.

    Result:  ``<sku110k_root>/images/*.jpg``, ``labels/*.txt`` (``0 xc yc w h``, normalised) and
    ``train.txt`` / ``val.txt`` / ``test.txt`` (the official split lists).

    The photos are about 8 megapixels.  Decoding them again in every epoch would starve the GPU
    (Colab has two CPU cores), so training and validation images are stored with a longer side of
    ``sku110k.train_max_side`` pixels.  Labels are relative coordinates and stay valid.  Test
    images are kept in full resolution.
    """
    from concurrent.futures import ThreadPoolExecutor

    root = path_of(cfg, "sku110k_root")
    images, labels, annotations = root / "images", root / "labels", root / "annotations"
    max_side = int(cfg["sku110k"].get("train_max_side", 0))
    if not (annotations / "annotations_test.csv").exists():
        root.mkdir(parents=True, exist_ok=True)
        print(f"downloading + extracting SKU-110K (about 12 GB) to {root} ...", flush=True)
        pending, done = [], 0
        with urllib.request.urlopen(cfg["sku110k"]["url"], timeout=120) as response, \
                ThreadPoolExecutor(max_workers=4) as pool:
            with tarfile.open(fileobj=response, mode="r|gz") as archive:   # streamed: the .tar.gz is never stored
                for member in archive:
                    parts = Path(member.name).parts[1:]                    # drop the leading "SKU110K_fixed/"
                    if not member.isfile() or len(parts) != 2 or parts[0] not in ("images", "annotations"):
                        continue
                    target = root / parts[0] / parts[1]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    raw = archive.extractfile(member).read()
                    if parts[0] == "annotations":
                        target.write_bytes(raw)
                        continue
                    pending.append(pool.submit(_save_image, raw, target, max_side))
                    if len(pending) >= 16:                                 # keep memory bounded
                        pending.pop(0).result()
                    done += 1
                    if done % 1000 == 0:
                        print(f"  {done} images", flush=True)
            for future in pending:
                future.result()
    labels.mkdir(exist_ok=True)
    present = {p.name for p in images.iterdir()}
    summary = {}
    for split in ("train", "val", "test"):
        boxes_per_image: dict[str, list[str]] = {}
        with open(annotations / f"annotations_{split}.csv", "r", encoding="utf-8") as f:
            for name, x1, y1, x2, y2, _cls, width, height in csv.reader(f):
                if name not in present:
                    continue
                width, height = float(width), float(height)
                x1, x2 = max(0.0, float(x1)), min(width, float(x2))      # a few boxes leave the image
                y1, y2 = max(0.0, float(y1)), min(height, float(y2))
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                boxes_per_image.setdefault(name, []).append(
                    f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                    f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
        for name, rows in boxes_per_image.items():
            (labels / f"{Path(name).stem}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
        names = sorted(boxes_per_image)
        (root / f"{split}.txt").write_text("".join(f"./images/{n}\n" for n in names), encoding="utf-8")
        summary[split] = {"images": len(names), "boxes": sum(len(v) for v in boxes_per_image.values())}
    return summary


def write_data_yaml(cfg: dict) -> Path:
    """Write the small dataset description file that Ultralytics needs; returns its path.

    ``test`` points at OUR fixed test subset (``splits/sku110k_test_subset.txt``), so the reported
    mAP always uses exactly the committed list of images (requirement C4).
    """
    root = path_of(cfg, "sku110k_root")
    subset = data.read_list(path_of(cfg, "splits_dir") / "sku110k_test_subset.txt")
    missing = [n for n in subset if not (root / "images" / n).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images of the fixed SKU-110K test subset are missing, e.g. {missing[:3]}")
    out_dir = path_of(cfg, "runs_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    subset_file = out_dir / "sku110k_test_subset.txt"
    subset_file.write_text("".join(f"{root / 'images' / n}\n" for n in subset), encoding="utf-8")
    yaml_file = out_dir / "sku110k.yaml"
    yaml_file.write_text(
        f"path: {root}\ntrain: train.txt\nval: val.txt\ntest: {subset_file}\nnames:\n  0: object\n", encoding="utf-8")
    return yaml_file


# --------------------------------------------------------------------------- training
def train_detector(cfg: dict) -> dict:
    """Fine-tune YOLO on SKU-110K inside the configured time budget; returns a small training record."""
    import torch
    from ultralytics import YOLO

    settings = cfg["detector"]["train"]
    runs_dir = path_of(cfg, "runs_dir")
    record_file = path_of(cfg, "results_dir") / "detector_training.json"
    record_file.parent.mkdir(parents=True, exist_ok=True)
    record = json.loads(record_file.read_text()) if record_file.exists() else {"sessions": [], "train_hours": 0.0}

    remaining = float(settings["time_hours"]) - record["train_hours"]
    last = runs_dir / "detector" / "weights" / "last.pt"
    if remaining < 0.05:
        print(f"time budget used up ({record['train_hours']:.2f} h); nothing to train")
    else:
        # a previous session was cut off (e.g. Colab disconnected): continue from its last weights
        start_weights = str(last) if (record["sessions"] and last.exists()) else cfg["detector"]["base_model"]
        model = YOLO(start_weights)
        started = time.time()
        session = {"start_weights": start_weights, "hours": 0.0, "imgsz": settings["imgsz"], "batch": settings["batch"],
                   "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
        record["sessions"].append(session)
        hours_before = record["train_hours"]

        def note_progress(trainer=None):
            """After every epoch: store the time used so far (survives a disconnected Colab session)."""
            session["hours"] = round((time.time() - started) / 3600, 3)
            record["train_hours"] = round(hours_before + session["hours"], 3)
            record_file.write_text(json.dumps(record, indent=1))

        model.add_callback("on_fit_epoch_end", note_progress)
        model.train(
            data=str(write_data_yaml(cfg)), imgsz=int(settings["imgsz"]), batch=int(settings["batch"]),
            epochs=int(settings["epochs"]), time=remaining,            # `time` (hours) stops training on budget
            workers=int(settings["workers"]), cache=settings["cache"], patience=int(settings["patience"]),
            close_mosaic=int(settings["close_mosaic"]),
            seed=int(cfg["seed"]), single_cls=True, max_det=int(cfg["detector"]["infer"]["max_det"]),
            project=str(runs_dir), name="detector", exist_ok=True, plots=True)
        note_progress()

    best = runs_dir / "detector" / "weights" / "best.pt"
    target = path_of(cfg, "detector_weights")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, target)
    results_csv = runs_dir / "detector" / "results.csv"
    if results_csv.exists():
        with open(results_csv, "r", encoding="utf-8") as f:
            record["epochs_completed"] = sum(1 for _ in f) - 1
    record["weights"] = str(target)
    record_file.write_text(json.dumps(record, indent=1))
    return record
