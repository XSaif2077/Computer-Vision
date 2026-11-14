"""SKU recognition by retrieval: one interface for every method of F2.

A :class:`Recognizer` owns a recognition method and its gallery index and answers one
question: *how similar is this crop to every gallery product?*  Top-k ranking, the open-set
decision (F3) and add/remove-a-SKU (F6) are all built on that score matrix, so they work the
same way for ORB, ResNet-50, DINOv2, CLIP and the fused main method.

Open-set decision (F3).  Every crop gets a *confidence* (see ``openset.py``) and is
called *known* when ``confidence >= threshold``.  The default rule is::

    confidence = best score + margin_weight * (best score - second-best score)

The margin term asks "is one gallery product clearly better than all others?"; a crop of a
product that is NOT in the gallery usually resembles several sibling variants about equally.
``tune`` may replace this rule for the main method by another one (top-1/top-2 ratio,
class-wise z-normalisation, another cue weighting) - chosen on validation data only.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .config import path_of
from . import openset
from .gallery import GalleryIndex, describe, describe_references, top_k


class Recognizer:
    def __init__(self, cfg: dict, method: str | None = None):
        self.cfg = cfg
        self.method = method or cfg["recognition"]["method"]
        if self.method not in cfg["recognition"]["methods"]:
            raise ValueError(f"unknown recognition method {self.method!r}; "
                             f"choose one of {sorted(cfg['recognition']['methods'])}")
        self.method_cfg = cfg["recognition"]["methods"][self.method]
        self.is_local = self.method_cfg["type"] == "local"
        self.index_name = self.method_cfg.get("index", self.method)   # several methods may share one index
        self.index = None
        self._embedders: dict = {}
        self._cohort = None              # per-product calibration statistics (rule "znorm"), built on demand

    # ------------------------------------------------------------------ helpers
    @property
    def index_dir(self) -> Path:
        return path_of(self.cfg, "index_dir") / self.index_name

    def _embedder(self, backbones):
        """Networks are created on first use (loading takes a few seconds) and then kept."""
        from .features import Embedder

        key = tuple(backbones)
        if key not in self._embedders:
            index_cfg = self.cfg["recognition"]["methods"][self.index_name]
            self._embedders[key] = Embedder(list(backbones), index_cfg["input_size"], index_cfg["pad_to_square"],
                                            self.cfg["recognition"]["device"], self.cfg["recognition"]["batch_size"])
        return self._embedders[key]

    @property
    def query_embedder(self):
        """Embeds crops with the backbones this method uses."""
        return self._embedder(self.method_cfg["backbones"])

    @property
    def index_embedder(self):
        """Embeds reference images with every backbone stored in the index."""
        return self._embedder(self.cfg["recognition"]["methods"][self.index_name]["backbones"])

    @property
    def augment_cfg(self) -> dict:
        """Synthetic-view settings; an index can switch augmentation off with ``augment: false`` (ablation)."""
        index_cfg = self.cfg["recognition"]["methods"][self.index_name]
        settings = dict(self.cfg["recognition"]["augment"])
        settings["enabled"] = bool(settings.get("enabled", True)) and bool(index_cfg.get("augment", True))
        return settings

    @property
    def skus(self) -> list[str]:
        return self.index.skus

    @property
    def ranking_weights(self) -> dict:
        """Weight of every cue in the ranking score (which product is it?)."""
        if self.is_local:
            return {"local": 1.0}
        weights = {b: float(self.method_cfg.get("backbone_weights", {}).get(b, 1.0)) for b in self.method_cfg["backbones"]}
        weights.update(layout=float(self.method_cfg.get("layout_weight", 0.0)),
                       hue=float(self.method_cfg.get("hue_weight", 0.0)))
        return weights

    @property
    def open_set_settings(self) -> dict:
        """Cue weights, rule and margin weight of the open-set confidence (defaults: the ranking score)."""
        settings = dict(self.method_cfg.get("open_set") or {})
        weights = settings.get("weights") or self.ranking_weights
        return {"weights": {k: float(v) for k, v in weights.items()}, "rule": settings.get("rule", "margin"),
                "margin_weight": float(settings.get("margin_weight", self.method_cfg.get("margin_weight", 0.0))),
                "anchor": settings.get("anchor", "ranking")}

    def used_cues(self) -> list[str]:
        cues = {k for k, v in self.ranking_weights.items() if v}
        cues |= {k for k, v in self.open_set_settings["weights"].items() if v}
        return sorted(cues)

    @property
    def threshold(self) -> float:
        """Open-set threshold of this method (tuned on validation, stored in tuned.yaml)."""
        open_set = self.cfg["recognition"]["open_set"]
        return float(open_set.get("thresholds", {}).get(self.method, open_set["threshold"]))

    # ------------------------------------------------------------------ index life cycle
    def build(self, products: dict, progress=None) -> "Recognizer":
        """Index every gallery product from scratch.  ``products`` maps SKU id -> image path."""
        if self.is_local:
            from .local_features import LocalIndex

            self.index = LocalIndex(self.method_cfg).build(products, progress)
        else:
            self.index = GalleryIndex.build(self.index_embedder, products, self.augment_cfg, self.cfg["seed"],
                                            self.index_name, progress)
        return self

    def save(self) -> None:
        self.index.save(self.index_dir)

    def load(self) -> "Recognizer":
        if not (self.index_dir / "meta.json").exists():
            raise FileNotFoundError(f"no gallery index at {self.index_dir}; run `python -m shelfaudit index` first")
        if self.is_local:
            from .local_features import LocalIndex

            self.index = LocalIndex.load(self.index_dir)
        else:
            self.index = GalleryIndex.load(self.index_dir)
        return self

    def add_sku(self, sku: str, image_path) -> float:
        """Index one reference image (F6).  Returns the time taken in seconds."""
        start = time.perf_counter()
        self._cohort = None
        if self.is_local:
            self.index.add_sku(sku, image_path)
        else:
            row = describe_references(self.index_embedder, [(sku, image_path)], self.augment_cfg, self.cfg["seed"])
            self.index.add_sku(sku, row)
        return time.perf_counter() - start

    def remove_sku(self, sku: str) -> int:
        self._cohort = None
        return self.index.remove_sku(sku)

    def without(self, skus) -> "Recognizer":
        """A recognizer whose gallery lacks the given products (open-set protocol)."""
        other = Recognizer(self.cfg, self.method)
        other._embedders = self._embedders
        other.index = self.index.without(skus)
        return other

    # ------------------------------------------------------------------ recognition
    def components(self, crops: list[np.ndarray]) -> dict:
        """Cue score matrices of the crops against every gallery product."""
        if self.is_local:
            return {"local": self.index.similarities(crops)}
        return self.index.components(describe(self.query_embedder, crops), self.used_cues())

    def cohort(self):
        """Per-product calibration statistics for the ``znorm`` rule (computed once, reset on add/remove)."""
        if self._cohort is None:
            settings = self.open_set_settings
            used = [k for k, v in settings["weights"].items() if v]
            self._cohort = openset.cohort_stats(self.index.self_components(used), settings["weights"])
        return self._cohort

    def analyse_components(self, components: dict) -> dict:
        """Ranking scores and open-set confidence from precomputed cue matrices."""
        ranking = openset.combine(components, self.ranking_weights)
        settings = self.open_set_settings
        open_set_scores = ranking if settings["weights"] == self.ranking_weights else \
            openset.combine(components, settings["weights"])
        stats = self.cohort() if settings["rule"] == "znorm" else None
        conf = openset.confidence(ranking, open_set_scores, settings["rule"], settings["margin_weight"], stats,
                                  anchor=settings["anchor"])
        return {"scores": ranking, "confidence": conf}

    def analyse(self, crops: list[np.ndarray]) -> dict:
        """``{"scores": [n_crops, n_products] ranking scores, "confidence": [n_crops]}``."""
        if not crops:
            return {"scores": np.zeros((0, len(self.skus)), np.float32), "confidence": np.zeros(0, np.float32)}
        return self.analyse_components(self.components(crops))

    def scores(self, crops: list[np.ndarray]) -> np.ndarray:
        """Ranking score of every crop against every gallery product -> ``[n_crops, n_products]``."""
        return self.analyse(crops)["scores"]

    def recognise(self, crops: list[np.ndarray], analysis: dict | None = None) -> list[dict]:
        """Top-k candidates and the open-set decision for every crop."""
        if analysis is None:
            analysis = self.analyse(crops)
        scores = analysis["scores"]
        if len(scores) == 0:
            return []
        names, values = top_k(scores, self.skus, int(self.cfg["recognition"]["top_k"]))
        results = []
        for candidates, candidate_scores, confidence in zip(names, values, analysis["confidence"]):
            results.append({
                "sku": candidates[0], "score": float(candidate_scores[0]), "confidence": float(confidence),
                "known": bool(confidence >= self.threshold),                 # F3: similarity threshold
                "candidates": [[c, float(v)] for c, v in zip(candidates, candidate_scores)],
            })
        return results
