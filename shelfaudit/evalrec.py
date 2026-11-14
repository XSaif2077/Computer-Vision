"""Recognition experiments on ground-truth crops (A3, A4, F2 comparison, recognition ablations).

Everything expensive is cached under ``artifacts/cache`` so thresholds can be tuned and
tables regenerated without running the networks again:

* ``query_<index>_<split>.npz``  - descriptors of every ground-truth crop of a split,
* ``scores_<method>_<split>.npy`` - score matrix ``[n_crops, n_products]`` of a method.

Protocol reminders
------------------
* A3 (closed set): the whole gallery is used; a crop counts as correct at top-k if its true
  SKU is among the k best-scoring products.
* A4 (open set): the products of ``splits/gallery_unknown.txt`` are removed from the gallery.
  Crops of those products are *unknown* and should be rejected; the other crops are *known*.
  Removing a product from the gallery is the same as deleting its column of the score matrix.
* Thresholds are chosen on the validation split only (:func:`tune_threshold`).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import data
from .config import path_of
from .features import crop_box, load_rgb
from .gallery import describe
from .metrics import topk_accuracy
from .recognizer import Recognizer
from .splits import load_split


def cache_dir(cfg: dict) -> Path:
    directory = path_of(cfg, "index_dir").parent / "cache"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def gallery_products(cfg: dict) -> dict:
    return data.list_gallery(path_of(cfg, "grocery_root"), cfg["gallery"]["category"],
                             cfg["gallery"]["exclude_dir_regex"])


def gt_crops(cfg: dict, split: str):
    """Ground-truth crops of a GP-180 split -> (crops, sku labels, ``(image_id, object index)`` keys)."""
    crops, labels, keys = [], [], []
    for image_id in load_split(cfg, split):
        record = data.load_record(path_of(cfg, "prepared_dir"), image_id)
        image = load_rgb(path_of(cfg, "grocery_root") / record["image"])
        for k, obj in enumerate(record["objects"]):
            if "duplicate_of" in obj:
                continue
            crops.append(crop_box(image, obj["box"]))
            labels.append(obj["sku"])
            keys.append((image_id, k))
    return crops, labels, keys


def ready_recognizer(cfg: dict, method: str, log=print) -> Recognizer:
    """Load the recognizer of a method; build and save its gallery index first if it is missing."""
    recognizer = Recognizer(cfg, method)
    if (recognizer.index_dir / "meta.json").exists():
        return recognizer.load()
    log(f"building the '{recognizer.index_name}' gallery index ...")
    start = time.perf_counter()
    recognizer.build(gallery_products(cfg), progress=lambda done, total: log(f"  {done}/{total}"))
    recognizer.save()
    build_seconds = time.perf_counter() - start
    (recognizer.index_dir / "build_seconds.txt").write_text(f"{build_seconds:.1f}\n")
    return recognizer


def _orb_worker(args):
    """Score a chunk of crops with a local-feature index (runs in a separate process)."""
    index_dir, crops = args
    import cv2
    from .local_features import LocalIndex

    cv2.setNumThreads(1)
    return LocalIndex.load(index_dir).similarities(crops)


def score_matrix(cfg: dict, method: str, split: str, log=print, fresh: bool = False):
    """Scores of every ground-truth crop of ``split`` against the full gallery (cached)."""
    recognizer = ready_recognizer(cfg, method, log)
    score_file = cache_dir(cfg) / f"scores_{method}_{split}.npy"
    crops, labels, _ = gt_crops(cfg, split)
    if score_file.exists() and not fresh:
        scores = np.load(score_file)
        if scores.shape == (len(crops), len(recognizer.skus)):
            return scores, recognizer.skus, labels
    log(f"scoring {len(crops)} {split} crops with {method} ...")
    if recognizer.is_local:                                   # slow method: use every CPU core
        import multiprocessing as mp

        workers = max(1, mp.cpu_count())
        chunks = [crops[i::workers] for i in range(workers)]
        with mp.get_context("spawn").Pool(workers) as pool:
            parts = pool.map(_orb_worker, [(str(recognizer.index_dir), chunk) for chunk in chunks])
        scores = np.zeros((len(crops), len(recognizer.skus)), dtype=np.float32)
        for i, part in enumerate(parts):
            scores[i::workers] = part
    else:
        query_file = cache_dir(cfg) / f"query_{recognizer.index_name}_{split}.npz"
        if query_file.exists() and not fresh:
            with np.load(query_file, allow_pickle=False) as stored:
                query = {k: stored[k] for k in ("vectors", "layout", "hue")}
                query["backbones"] = [str(b) for b in stored["backbones"]]
                query["block_dims"] = [int(d) for d in stored["block_dims"]]
        else:
            query = describe(recognizer.index_embedder, crops)
            np.savez(query_file, vectors=query["vectors"], layout=query["layout"], hue=query["hue"],
                     backbones=np.array(query["backbones"]), block_dims=np.array(query["block_dims"]))
        query = select_backbones(query, recognizer.method_cfg["backbones"])
        scores = recognizer.index.similarities(query, float(recognizer.method_cfg.get("layout_weight", 0.0)),
                                               float(recognizer.method_cfg.get("hue_weight", 0.0)))
    np.save(score_file, scores)
    return scores, recognizer.skus, labels


def select_backbones(query: dict, names: list[str]) -> dict:
    """Keep only the embedding blocks of the given backbones (methods may use a subset of an index)."""
    blocks, start = {}, 0
    for name, dim in zip(query["backbones"], query["block_dims"]):
        blocks[name] = query["vectors"][:, start:start + dim]
        start += dim
    return dict(query, vectors=np.concatenate([blocks[n] for n in names], axis=1), backbones=list(names),
                block_dims=[blocks[n].shape[1] for n in names])


# --------------------------------------------------------------------------- open set
def open_set_view(cfg: dict, recognizer: Recognizer, scores: np.ndarray, skus: list[str], labels: list[str]) -> dict:
    """Apply the open-set protocol to a full-gallery score matrix."""
    unknown_products = set(load_split(cfg, "gallery_unknown"))
    keep = np.array([sku not in unknown_products for sku in skus])
    kept_skus = [sku for sku in skus if sku not in unknown_products]
    reduced = scores[:, keep]                                   # gallery without the held-out products
    is_unknown = np.array([label in unknown_products for label in labels])
    best = reduced.argmax(axis=1)
    correct = np.array([kept_skus[b] == label for b, label in zip(best, labels)]) & ~is_unknown
    return {"confidence": recognizer.confidence(reduced), "is_unknown": is_unknown, "correct": correct,
            "n_known": int((~is_unknown).sum()), "n_unknown": int(is_unknown.sum())}


def open_set_metrics(view: dict, threshold: float) -> dict:
    """A4 numbers for one threshold."""
    known = ~view["is_unknown"]
    accepted = view["confidence"] >= threshold
    before = view["correct"].sum() / max(1, known.sum())
    after = (view["correct"] & accepted).sum() / max(1, known.sum())
    rejected = (~accepted[view["is_unknown"]]).mean() if view["is_unknown"].any() else 0.0
    return {
        "threshold": round(float(threshold), 4),
        "known_top1_before_pct": round(100 * float(before), 2), "known_top1_after_pct": round(100 * float(after), 2),
        "known_top1_drop_pp": round(100 * float(before - after), 2),
        "unknown_rejected_pct": round(100 * float(rejected), 2),
        "known_crops": view["n_known"], "unknown_crops": view["n_unknown"],
    }


def tune_threshold(view: dict, max_drop_pp: float) -> float:
    """Highest threshold whose known-product accuracy drop stays within ``max_drop_pp`` (validation only).

    A higher threshold rejects more unknown products but also more known ones, so the best
    threshold under an accuracy budget is simply the largest one that respects the budget.
    """
    known = ~view["is_unknown"]
    before = view["correct"].sum() / max(1, known.sum())
    best = float(view["confidence"].min()) - 1e-6               # accepts everything
    for candidate in np.unique(view["confidence"]):
        after = (view["correct"] & (view["confidence"] >= candidate)).sum() / max(1, known.sum())
        if 100 * (before - after) <= max_drop_pp:
            best = max(best, float(candidate))
    return best


def auc(view: dict) -> float:
    """Probability that a correctly recognised known crop has a higher confidence than an unknown crop."""
    positive, negative = view["confidence"][view["correct"]], view["confidence"][view["is_unknown"]]
    if len(positive) == 0 or len(negative) == 0:
        return float("nan")
    greater = (positive[:, None] > negative[None, :]).mean()
    ties = (positive[:, None] == negative[None, :]).mean()
    return float(greater + 0.5 * ties)


# --------------------------------------------------------------------------- stages
def tune_recognition(cfg: dict, methods: list[str], log=print) -> dict:
    """Choose the open-set threshold of every method on the VALIDATION split."""
    thresholds, details = {}, {}
    for method in methods:
        scores, skus, labels = score_matrix(cfg, method, "gp180_val", log)
        recognizer = Recognizer(cfg, method)
        view = open_set_view(cfg, recognizer, scores, skus, labels)
        threshold = tune_threshold(view, float(cfg["recognition"]["open_set"]["max_known_drop_pp"]))
        thresholds[method] = round(threshold, 4)
        details[method] = {"validation": {**topk_accuracy(scores, skus, labels), **open_set_metrics(view, threshold),
                                          "auc": round(auc(view), 4)}}
        log(f"  [{method}] val top-1 {100 * details[method]['validation']['top1']:.1f} %, threshold {threshold:.4f}, "
            f"val rejection {details[method]['validation']['unknown_rejected_pct']:.1f} %")
    return {"thresholds": thresholds, "details": details}


def evaluate_recognition(cfg: dict, methods: list[str], split: str = "gp180_test", log=print) -> dict:
    """A3 + A4 on the given split with the thresholds stored in the config."""
    results = {}
    for method in methods:
        scores, skus, labels = score_matrix(cfg, method, split, log)
        recognizer = ready_recognizer(cfg, method, log)
        view = open_set_view(cfg, recognizer, scores, skus, labels)
        accuracy = topk_accuracy(scores, skus, labels)
        build_file = recognizer.index_dir / "build_seconds.txt"
        results[method] = {
            "crops": len(labels), "gallery_products": len(skus),
            "top1_pct": round(100 * accuracy["top1"], 2), "top5_pct": round(100 * accuracy["top5"], 2),
            "open_set": {**open_set_metrics(view, recognizer.threshold), "auc": round(auc(view), 4)},
            "index_memory_mb": round(recognizer.index.memory_bytes() / 1e6, 2),
            "index_build_seconds": float(build_file.read_text()) if build_file.exists() else None,
        }
        log(f"  [{method}] {split}: top-1 {results[method]['top1_pct']:.1f} %, top-5 {results[method]['top5_pct']:.1f} %, "
            f"unknown rejected {results[method]['open_set']['unknown_rejected_pct']:.1f} % at "
            f"-{results[method]['open_set']['known_top1_drop_pp']:.1f} pp")
    return results


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
