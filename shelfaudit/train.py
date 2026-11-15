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
from .prepare import sha256_of_file


# --------------------------------------------------------------------------- dataset
def _save_image(raw: bytes, target: Path, max_side: int) -> None:
    """Write one image.  Training/validation images are shrunk so that their longer side is ``max_side``.

    The CSV boxes refer to the stored pixel grid, so pixels are decoded WITHOUT applying any EXIF
    rotation, and an image that carries a rotating EXIF tag is re-encoded without it (otherwise the
    detector library would rotate the image on reading and the boxes would no longer fit).
    """
    import io

    import cv2
    import numpy as np
    from PIL import Image

    try:
        with Image.open(io.BytesIO(raw)) as probe:
            rotated = probe.getexif().get(274) in (2, 3, 4, 5, 6, 7, 8)
    except Exception:                                      # unreadable header: keep the bytes as they are
        rotated = False
    shrink = max_side and target.name.startswith(("train_", "val_"))
    if shrink or rotated:
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is not None:
            if shrink and max(image.shape[:2]) > max_side:
                scale = max_side / max(image.shape[:2])
                image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(target), image, [cv2.IMWRITE_JPEG_QUALITY, 92 if shrink else 97])
            return
    target.write_bytes(raw)


def prepare_sku110k(cfg: dict, test_only: bool = False) -> dict:
    """Download (if needed) and convert SKU-110K into the layout Ultralytics expects.

    Result:  ``<sku110k_root>/images/*.jpg``, ``labels/*.txt`` (``0 xc yc w h``, normalised) and
    ``train.txt`` / ``val.txt`` / ``test.txt`` (the official split lists).

    The photos are about 8 megapixels.  Decoding them again in every epoch would starve the GPU
    (Colab has two CPU cores), so training and validation images are stored with a longer side of
    ``sku110k.train_max_side`` pixels.  Labels are relative coordinates and stay valid.  Test
    images are kept in full resolution.
    """
    from concurrent.futures import ThreadPoolExecutor

    wanted = set(data.read_list(path_of(cfg, "splits_dir") / "sku110k_test_subset.txt")) if test_only else None

    root = path_of(cfg, "sku110k_root")
    images, labels, annotations = root / "images", root / "labels", root / "annotations"
    max_side = int(cfg["sku110k"].get("train_max_side", 0))
    marker = root / (".download_complete_test_only" if test_only else ".download_complete")  # written at the end
    if test_only and (root / ".download_complete").exists():
        marker = root / ".download_complete"                # a full download also contains the test subset
    if not marker.exists():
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
                    if parts[0] == "images" and wanted is not None and parts[1] not in wanted:
                        continue                                       # --test-only: keep the A1 subset only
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
        marker.write_text(f"{done} images\n")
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
        if test_only and split != "test":
            # the detector library insists on train/val lists; they are never used for training here
            names = sorted(n for n in present if n.startswith("test_"))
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
def _fitness(checkpoint: Path) -> float:
    """Validation fitness stored in an Ultralytics checkpoint (-1 if unknown)."""
    import torch

    try:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    except Exception:
        return -1.0
    value = (ckpt.get("train_metrics") or {}).get("fitness", ckpt.get("best_fitness"))
    return float(value) if value is not None else -1.0


def train_detector(cfg: dict, force: bool = False) -> dict:
    """Fine-tune YOLO on SKU-110K inside the configured time budget; returns a small training record.

    Safe to run again after a disconnected Colab session:
    * a finished training is never repeated (``completed`` flag);
    * an interrupted one continues from ``last.pt`` with the time that is left (no LR warm-up),
      if at least ``min_continue_hours`` remain;
    * the better of the old and the new ``best.pt`` (validation fitness) is kept.
    """
    import torch
    from ultralytics import YOLO

    settings = cfg["detector"]["train"]
    runs_dir = path_of(cfg, "runs_dir")
    weights_dir = runs_dir / "detector" / "weights"
    best, last = weights_dir / "best.pt", weights_dir / "last.pt"
    record_file = path_of(cfg, "results_dir") / "detector_training.json"
    record_file.parent.mkdir(parents=True, exist_ok=True)
    record = json.loads(record_file.read_text()) if record_file.exists() else {"sessions": [], "train_hours": 0.0}

    remaining = float(settings["time_hours"]) - record["train_hours"]
    target = path_of(cfg, "detector_weights")
    if not record["sessions"] and target.exists() and not force:
        raise SystemExit(f"trained weights already exist at {target} but there is no training record here.\n"
                         "Refusing to start a new training run. Use `python -m shelfaudit check-weights` to verify "
                         "them, copy detector_training.json into the results folder, or pass --force to retrain.")
    if (path_of(cfg, "sku110k_root") / ".download_complete_test_only").exists() and \
            not (path_of(cfg, "sku110k_root") / ".download_complete").exists():
        raise SystemExit("only the SKU-110K test subset is on disk (prepare-sku110k --test-only); training needs the full set")
    if record.get("completed"):
        print(f"training already completed ({record['train_hours']:.2f} h); keeping the existing weights")
    elif record["sessions"] and remaining < float(settings.get("min_continue_hours", 0.2)):
        print(f"only {remaining:.2f} h of the budget left; keeping the weights of the interrupted session")
        record["completed"] = True
    else:
        continuing = bool(record["sessions"]) and last.exists()
        previous_best = weights_dir / "best_previous_session.pt"
        if continuing and best.exists():
            shutil.copy2(best, previous_best)
        start_weights = str(last) if continuing else cfg["detector"]["base_model"]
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
            close_mosaic=int(settings["close_mosaic"]), warmup_epochs=0.0 if continuing else 3.0,
            seed=int(cfg["seed"]), single_cls=True, max_det=int(cfg["detector"]["infer"]["max_det"]),
            project=str(runs_dir), name="detector", exist_ok=True, plots=True)
        note_progress()
        record["completed"] = True
        if continuing and previous_best.exists() and best.exists():
            old, new = _fitness(previous_best), _fitness(best)
            session["fitness_previous_best"], session["fitness_new_best"] = old, new
            if old > new:                                          # the earlier session had the better model
                shutil.copy2(previous_best, best)
                print(f"kept the previous session's best.pt (fitness {old:.4f} > {new:.4f})")

    if not best.exists():
        raise FileNotFoundError(f"no trained weights at {best}; look at the training log above")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.resolve() != best.resolve():
        shutil.copy2(best, target)
    results_csv = runs_dir / "detector" / "results.csv"
    if results_csv.exists():
        with open(results_csv, "r", encoding="utf-8") as f:
            record["epochs_completed_last_session"] = sum(1 for _ in f) - 1
    record["weights"] = str(target)
    record["best_fitness"] = _fitness(best)
    record_file.write_text(json.dumps(record, indent=1))
    return record


def inspect_checkpoint(cfg: dict, path=None) -> dict:
    """Verify that a detector file is OUR trained SKU-110K model (not the COCO-pretrained download).

    Writes ``results/detector_checkpoint.json``.  If no training record exists locally, a record is
    reconstructed from the training history stored inside the checkpoint (marked as such).
    """
    import torch
    from ultralytics import YOLO

    configured = path_of(cfg, "detector_weights")
    path = Path(path) if path else configured
    if not path.exists():
        raise FileNotFoundError(f"detector weights not found: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = ckpt.get("ema") or ckpt.get("model")
    names = dict(getattr(model, "names", {}) or {})
    args = ckpt.get("train_args") or {}
    metrics = ckpt.get("train_metrics") or {}
    history = ckpt.get("train_results") or {}
    seconds = [float(t) for t in history.get("time", []) if t is not None]
    info = {
        "path": str(path), "sha256": sha256_of_file(path), "size_mb": round(path.stat().st_size / 1e6, 1),
        "classes": names, "train_data": str(args.get("data", "")), "base_model": str(args.get("model", "")),
        "imgsz": args.get("imgsz"), "time_budget_hours": args.get("time"), "seed": args.get("seed"),
        "epochs_trained": len(history.get("epoch", [])) or None,
        "training_hours_from_history": round(max(seconds) / 3600, 3) if seconds else None,
        "validation_map50": metrics.get("metrics/mAP50(B)"), "validation_map50_95": metrics.get("metrics/mAP50-95(B)"),
        "fitness": metrics.get("fitness"), "saved": ckpt.get("date"), "ultralytics_version": ckpt.get("version"),
    }
    checks = {
        # Ultralytics renames the only class to 'item' when trained with single_cls=True
        "single class 'object'": names == {0: "object"} or (names == {0: "item"} and bool(args.get("single_cls"))),
        "trained on SKU-110K": "sku110k" in info["train_data"].lower(),
        "has validation metrics": info["validation_map50"] is not None,
        "not the COCO-pretrained file": len(names) != 80,
    }
    YOLO(str(path))                                          # must load with the detector library
    info["checks"] = checks
    info["verified"] = all(checks.values())
    if path.resolve() != configured.resolve():           # checking some other file: report only
        return info
    results_dir = path_of(cfg, "results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "detector_checkpoint.json").write_text(json.dumps(info, indent=1, default=str))
    record_file = results_dir / "detector_training.json"
    if info["verified"] and not record_file.exists():
        record_file.write_text(json.dumps({
            "reconstructed_from_checkpoint": True, "completed": True, "sessions": [{"device": "Tesla T4 (Colab)",
            "hours": info["training_hours_from_history"]}], "train_hours": info["training_hours_from_history"],
            "epochs_completed_last_session": info["epochs_trained"], "best_fitness": info["fitness"],
            "weights": str(path)}, indent=1))
    return info
