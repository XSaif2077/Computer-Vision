"""Recognition experiments on ground-truth crops (A3, A4, F2 comparison, recognition ablations).

Protocol reminders
------------------
* A3 (closed set): the whole gallery is used; a crop is correct at top-k if its true SKU is
  among the k best-scoring products.
* A4 (open set, official protocol): the products of ``splits/gallery_unknown.txt`` are removed
  from the gallery (= their score columns are deleted).  Their crops should be rejected; for
  the other crops, top-1 accuracy before and after applying the threshold is compared.
* Thresholds and the open-set rule are chosen on the VALIDATION split only (``tune``), using
  the leave-product-out protocol of ``openset.py`` (more unknown samples, less noise).

Cached under ``artifacts/cache`` (safe to delete; everything is recomputed):
* ``query_<index>_<hash>_<split>.npz`` - descriptors of the ground-truth crops (expensive part),
* ``scores_<method>_<hash>_<split>.npy`` - score matrices of the slow local-feature methods.
The hash covers every setting that changes the cached values, so a changed config never
reuses stale numbers.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from . import data, openset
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


def _hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:10]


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
    (recognizer.index_dir / "build_seconds.txt").write_text(f"{time.perf_counter() - start:.1f}\n")
    return recognizer


def _orb_worker(args):
    """Score a chunk of crops with a local-feature index (runs in a separate process)."""
    index_dir, crops = args
    import cv2
    from .local_features import LocalIndex

    cv2.setNumThreads(1)
    return LocalIndex.load(index_dir).similarities(crops)


def _query_descriptors(cfg: dict, recognizer: Recognizer, split: str, crops, log) -> dict:
    index_cfg = cfg["recognition"]["methods"][recognizer.index_name]
    key = _hash({k: index_cfg.get(k) for k in ("backbones", "input_size", "pad_to_square")})
    query_file = cache_dir(cfg) / f"query_{recognizer.index_name}_{key}_{split}.npz"
    if query_file.exists():
        with np.load(query_file, allow_pickle=False) as stored:
            query = {k: stored[k] for k in ("vectors", "layout", "hue")}
            query["backbones"] = [str(b) for b in stored["backbones"]]
            query["block_dims"] = [int(d) for d in stored["block_dims"]]
        if len(query["vectors"]) == len(crops):
            return query
    log(f"describing {len(crops)} {split} crops for the '{recognizer.index_name}' index ...")
    query = describe(recognizer.index_embedder, crops)
    np.savez(query_file, vectors=query["vectors"], layout=query["layout"], hue=query["hue"],
             backbones=np.array(query["backbones"]), block_dims=np.array(query["block_dims"]))
    return query


def select_backbones(query: dict, names: list[str]) -> dict:
    """Keep only the embedding blocks of the given backbones (methods may use a subset of an index)."""
    blocks, start = {}, 0
    for name, dim in zip(query["backbones"], query["block_dims"]):
        blocks[name] = query["vectors"][:, start:start + dim]
        start += dim
    return dict(query, vectors=np.concatenate([blocks[n] for n in names], axis=1), backbones=list(names),
                block_dims=[blocks[n].shape[1] for n in names])


def scored(cfg: dict, method: str, split: str, log=print) -> dict:
    """Everything needed to evaluate one method on one split (cue matrices, ranking scores, labels)."""
    recognizer = ready_recognizer(cfg, method, log)
    crops, labels, keys = gt_crops(cfg, split)
    if recognizer.is_local:                                   # slow method: cached, uses every CPU core
        score_file = cache_dir(cfg) / f"scores_{method}_{_hash(recognizer.method_cfg)}_{split}.npy"
        scores = np.load(score_file) if score_file.exists() else None
        if scores is None or scores.shape != (len(crops), len(recognizer.skus)):
            import multiprocessing as mp

            log(f"scoring {len(crops)} {split} crops with {method} (classical, CPU) ...")
            limit = int(cfg["eval"].get("local_workers", 0) or 0)     # each process holds the whole index
            workers = max(1, min(mp.cpu_count(), limit or 8))
            chunks = [crops[i::workers] for i in range(workers)]
            with mp.get_context("spawn").Pool(workers) as pool:
                parts = pool.map(_orb_worker, [(str(recognizer.index_dir), chunk) for chunk in chunks])
            scores = np.zeros((len(crops), len(recognizer.skus)), dtype=np.float32)
            for i, part in enumerate(parts):
                scores[i::workers] = part
            np.save(score_file, scores)
        components = {"local": scores}
    else:
        query = select_backbones(_query_descriptors(cfg, recognizer, split, crops, log),
                                 recognizer.method_cfg["backbones"])
        components = recognizer.index.components(query, list(query["backbones"]) + ["layout", "hue"])  # every cue
    return {"recognizer": recognizer, "skus": recognizer.skus, "labels": labels, "keys": keys, "crops": crops,
            "components": components, "s_rank": openset.combine(components, recognizer.ranking_weights)}


def score_matrix(cfg: dict, method: str, split: str, log=print):
    """Ranking scores of every ground-truth crop of ``split`` -> (scores, skus, labels)."""
    result = scored(cfg, method, split, log)
    return result["s_rank"], result["skus"], result["labels"]


# --------------------------------------------------------------------------- open-set views
def _views(result: dict, settings: dict, held_out: set, gallery_components=None) -> dict:
    """LPO and held-out views of one method under one open-set setting."""
    s_rank = result["s_rank"]
    s_os = s_rank if settings["weights"] == result["recognizer"].ranking_weights else \
        openset.combine(result["components"], settings["weights"])
    stats = None
    if settings["rule"] == "znorm":
        stats = openset.cohort_stats(gallery_components, settings["weights"])
    anchor = settings.get("anchor", "ranking")
    lpo = openset.lpo_view(s_rank, s_os, result["skus"], result["labels"], settings["rule"],
                           settings["margin_weight"], stats, anchor)
    held = openset.heldout_view(s_rank, s_os, result["skus"], result["labels"], held_out, settings["rule"],
                                settings["margin_weight"], gallery_components, settings["weights"], anchor)
    return {"lpo": lpo, "heldout": held}


def _gallery_components(result: dict, settings_list: list[dict]):
    """Gallery-vs-gallery cue matrices, only if some setting needs class-wise calibration."""
    if result["recognizer"].is_local or not any(s["rule"] == "znorm" for s in settings_list):
        return None
    names = sorted({k for s in settings_list for k, v in s["weights"].items() if v})
    return result["recognizer"].index.self_components(names)


# --------------------------------------------------------------------------- tune (validation only)
def tune_recognition(cfg: dict, methods: list[str], log=print) -> dict:
    """Choose the open-set threshold of every method, and the open-set rule of the main method.

    Every choice uses the VALIDATION split only.  Criterion: the most unknown crops rejected in
    the leave-product-out protocol while known top-1 drops by at most ``max_known_drop_pp``.
    """
    budget = float(cfg["recognition"]["open_set"]["max_known_drop_pp"])
    held_out = set(load_split(cfg, "gallery_unknown"))
    main = cfg["recognition"]["method"]
    out = {"thresholds": {}, "details": {}, "main_method": main, "budget_pp": budget}

    for method in methods:
        result = scored(cfg, method, "gp180_val", log)
        recognizer = result["recognizer"]
        settings = recognizer.open_set_settings
        if method == main and not recognizer.is_local:
            settings = _select_rule(cfg, result, held_out, budget, out, log)
        views = _views(result, settings, held_out, _gallery_components(result, [settings]))
        threshold = openset.threshold_for_drop(views["lpo"], budget)
        out["thresholds"][method] = round(threshold, 4)
        accuracy = topk_accuracy(result["s_rank"], result["skus"], result["labels"])
        out["details"][method] = {
            "open_set_settings": settings, "top1": round(accuracy["top1"], 4), "top5": round(accuracy["top5"], 4),
            "lpo": openset.metrics(views["lpo"], threshold), "heldout": openset.metrics(views["heldout"], threshold)}
        log(f"  [{method}] val top-1 {100 * accuracy['top1']:.1f} %, threshold {threshold:.4f}: LPO rejection "
            f"{out['details'][method]['lpo']['unknown_rejected_pct']:.1f} %, held-out rejection "
            f"{out['details'][method]['heldout']['unknown_rejected_pct']:.1f} %")
    return out


def _select_rule(cfg: dict, result: dict, held_out: set, budget: float, out: dict, log) -> dict:
    """Try the candidate open-set rules of the main method on validation; keep the default unless one is better."""
    recognizer = result["recognizer"]
    base_margin = float(recognizer.method_cfg.get("margin_weight", 0.0))
    candidates = openset.candidates(recognizer.ranking_weights, recognizer.method_cfg["backbones"], base_margin)
    default_name = f"ranking|margin|m{base_margin:g}"
    gallery_components = _gallery_components(result, list(candidates.values()))
    rows = {}
    for name, settings in candidates.items():
        views = _views(result, settings, held_out, gallery_components)
        threshold = openset.threshold_for_drop(views["lpo"], budget)
        rows[name] = {"settings": settings, "threshold": round(threshold, 4),
                      "lpo": openset.metrics(views["lpo"], threshold),
                      "heldout": openset.metrics(views["heldout"], threshold)}

    def key(name):
        return rows[name]["lpo"]["unknown_rejected_pct"], rows[name]["lpo"]["auc"]

    best = max(rows, key=key)
    # keep the default rule unless the best candidate rejects clearly more (>= 1 pp) on validation
    chosen = best if key(best)[0] >= key(default_name)[0] + 1.0 else default_name
    families = {}
    for name in rows:                                         # best candidate of every rule family
        family = rows[name]["settings"]["rule"]
        if family not in families or key(name) > key(families[family]):
            families[family] = name
    out["open_set_selection"] = {
        "chosen": chosen, "default": default_name, "best": best,
        "candidates": {n: {k: rows[n][k] for k in ("threshold", "lpo", "heldout")} for n in rows},
        "variants": {label: {"name": name, **rows[name]["settings"], "threshold": rows[name]["threshold"]}
                     for label, name in [("default", default_name), ("chosen", chosen)]
                     + [(f"best_{family}", name) for family, name in families.items()]}}
    log(f"  open-set rule of {cfg['recognition']['method']}: chosen '{chosen}' (LPO rejection "
        f"{rows[chosen]['lpo']['unknown_rejected_pct']:.1f} % vs default {rows[default_name]['lpo']['unknown_rejected_pct']:.1f} %)")
    return rows[chosen]["settings"]


# --------------------------------------------------------------------------- evaluate (test split)
def evaluate_recognition(cfg: dict, methods: list[str], split: str = "gp180_test", log=print,
                         details_dir: Path | None = None) -> dict:
    """A3 + A4 on the given split with the thresholds and rules stored in the config (tuned.yaml)."""
    held_out = set(load_split(cfg, "gallery_unknown"))
    main = cfg["recognition"]["method"]
    results = {}
    for method in methods:
        result = scored(cfg, method, split, log)
        recognizer = result["recognizer"]
        settings = recognizer.open_set_settings
        gallery_components = _gallery_components(result, [settings])
        views = _views(result, settings, held_out, gallery_components)
        threshold = recognizer.threshold
        accuracy = topk_accuracy(result["s_rank"], result["skus"], result["labels"])
        build_file = recognizer.index_dir / "build_seconds.txt"
        entry = {
            "crops": len(result["labels"]), "gallery_products": len(result["skus"]),
            "top1_pct": round(100 * accuracy["top1"], 2), "top5_pct": round(100 * accuracy["top5"], 2),
            "open_set_settings": settings,
            "open_set": openset.metrics(views["heldout"], threshold),            # A4 (official protocol)
            "open_set_lpo": openset.metrics(views["lpo"], threshold),            # supplementary, more samples
            "open_set_curve": openset.curve(views["heldout"]),
            "index_memory_mb": round(recognizer.index.memory_bytes() / 1e6, 2),
            "index_build_seconds": float(build_file.read_text()) if build_file.exists() else None,
        }
        variants = cfg["recognition"]["open_set"].get("variants") or {}
        if method == main and variants:                      # open-set rule ablation (each chosen on validation)
            entry["open_set_rule_ablation"] = {}
            needed = [v for v in variants.values()]
            gallery_all = _gallery_components(result, needed)
            for label, variant in variants.items():
                v_views = _views(result, variant, held_out, gallery_all)
                entry["open_set_rule_ablation"][label] = {
                    "name": variant["name"], "heldout": openset.metrics(v_views["heldout"], variant["threshold"]),
                    "lpo": openset.metrics(v_views["lpo"], variant["threshold"])}
        results[method] = entry
        if details_dir is not None:
            _save_details(details_dir / f"{method}_{split}.npz", result, views, method == main)
        o = entry["open_set"]
        log(f"  [{method}] {split}: top-1 {entry['top1_pct']:.1f} %, top-5 {entry['top5_pct']:.1f} %, unknown rejected "
            f"{o['unknown_rejected_pct']:.1f} % at -{o['known_top1_drop_pp']:.1f} pp (AUC {o['auc']:.3f})")
    return results


def _save_details(path: Path, result: dict, views: dict, with_ranking: bool) -> None:
    """Per-crop numbers for figures and error analysis (small: no score matrices)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {}
    if with_ranking:
        order = np.argsort(-result["s_rank"], axis=1, kind="stable")[:, :5]
        extra["top5"] = np.array([[result["skus"][j] for j in row] for row in order])
    np.savez(path, labels=np.array(result["labels"]),
             keys=np.array([f"{i}:{k}" for i, k in result["keys"]]),
             heldout_conf=views["heldout"]["conf"], heldout_is_unknown=views["heldout"]["is_unknown"],
             lpo_known_conf=views["lpo"]["known_conf"], lpo_unknown_conf=views["lpo"]["unknown_conf"],
             lpo_correct=views["lpo"]["correct"], **extra)


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def convert(value):
        if isinstance(value, dict):
            return {str(k): convert(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [convert(v) for v in value]
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    with open(path, "w", encoding="utf-8") as f:
        json.dump(convert(obj), f, indent=1)
