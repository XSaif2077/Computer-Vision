"""SKU recognition by retrieval: one interface for every method of F2.

A :class:`Recognizer` owns a recognition method and its gallery index and answers one
question: *how similar is this crop to every gallery product?*  Top-k ranking, the open-set
decision (F3) and add/remove-a-SKU (F6) are all built on that score matrix, so they work the
same way for ORB, ResNet-50, DINOv2, CLIP and the fused main method.

Open-set decision (F3).  For every crop we compute a *confidence*::

    confidence = best score + margin_weight * (best score - second-best score)

and call the product *known* when ``confidence >= threshold``.  The margin term asks "is one
gallery product clearly better than all others?".  A crop of a product that is NOT in the
gallery usually resembles several sibling variants about equally, so its margin is small.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .config import path_of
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
        if self.is_local:
            self.index.add_sku(sku, image_path)
        else:
            row = describe_references(self.index_embedder, [(sku, image_path)], self.augment_cfg, self.cfg["seed"])
            self.index.add_sku(sku, row)
        return time.perf_counter() - start

    def remove_sku(self, sku: str) -> int:
        return self.index.remove_sku(sku)

    def without(self, skus) -> "Recognizer":
        """A recognizer whose gallery lacks the given products (open-set protocol)."""
        other = Recognizer(self.cfg, self.method)
        other._embedders = self._embedders
        other.index = self.index.without(skus)
        return other

    # ------------------------------------------------------------------ recognition
    def scores(self, crops: list[np.ndarray]) -> np.ndarray:
        """Score of every crop against every gallery product -> ``[n_crops, n_products]``."""
        if self.is_local:
            return self.index.similarities(crops)
        return self.index.similarities(describe(self.query_embedder, crops),
                                       float(self.method_cfg.get("layout_weight", 0.0)),
                                       float(self.method_cfg.get("hue_weight", 0.0)))

    def confidence(self, scores: np.ndarray) -> np.ndarray:
        """Open-set statistic of every crop: best score plus weighted margin to the runner-up."""
        if scores.shape[1] < 2:
            return scores.max(axis=1)
        best_two = -np.partition(-scores, 1, axis=1)[:, :2]                 # two largest scores per row
        return best_two[:, 0] + float(self.method_cfg.get("margin_weight", 0.0)) * (best_two[:, 0] - best_two[:, 1])

    def recognise(self, crops: list[np.ndarray], scores: np.ndarray | None = None) -> list[dict]:
        """Top-k candidates and the open-set decision for every crop."""
        if scores is None:
            scores = self.scores(crops)
        names, values = top_k(scores, self.skus, int(self.cfg["recognition"]["top_k"]))
        confidences = self.confidence(scores) if len(scores) else []
        results = []
        for candidates, candidate_scores, confidence in zip(names, values, confidences):
            results.append({
                "sku": candidates[0], "score": float(candidate_scores[0]), "confidence": float(confidence),
                "known": bool(confidence >= self.threshold),                 # F3: similarity threshold
                "candidates": [[c, float(s)] for c, s in zip(candidates, candidate_scores)],
            })
        return results
