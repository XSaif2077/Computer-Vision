"""SKU recognition by retrieval: one interface for all three methods of F2.

A :class:`Recognizer` owns a recognition method and its gallery index and
answers one question: *how similar is this crop to every gallery product?*
Top-k ranking, the open-set decision (F3) and add/remove-a-SKU (F6) are all
built on that score matrix, so they work the same way for ORB, ResNet-50 and
DINOv2.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .config import path_of
from .gallery import GalleryIndex, top_k


class Recognizer:
    def __init__(self, cfg: dict, method: str | None = None):
        self.cfg = cfg
        self.method = method or cfg["recognition"]["method"]
        if self.method not in cfg["recognition"]["methods"]:
            raise ValueError(f"unknown recognition method {self.method!r}; "
                             f"choose one of {sorted(cfg['recognition']['methods'])}")
        self.method_cfg = cfg["recognition"]["methods"][self.method]
        self.is_local = self.method_cfg["type"] == "local"
        self.index = None
        self._embedder = None

    # ------------------------------------------------------------------ helpers
    @property
    def index_dir(self) -> Path:
        return path_of(self.cfg, "index_dir") / self.method

    @property
    def embedder(self):
        """The neural network is created on first use (loading it takes a few seconds)."""
        if self._embedder is None and not self.is_local:
            from .features import Embedder

            self._embedder = Embedder(
                self.method_cfg["backbone"], self.method_cfg["input_size"], self.method_cfg["pad_to_square"],
                self.cfg["recognition"]["device"], self.cfg["recognition"]["batch_size"])
        return self._embedder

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
            self.index = GalleryIndex.build(self.embedder, products, self.cfg["recognition"]["augment"],
                                            self.cfg["seed"], self.method, progress)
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
            vectors = GalleryIndex.embed_reference(self.embedder, image_path, sku,
                                                   self.cfg["recognition"]["augment"], self.cfg["seed"])
            self.index.add_sku(sku, vectors)
        return time.perf_counter() - start

    def remove_sku(self, sku: str) -> int:
        return self.index.remove_sku(sku)

    def without(self, skus) -> "Recognizer":
        """A recognizer whose gallery lacks the given products (open-set protocol)."""
        other = Recognizer(self.cfg, self.method)
        other._embedder = self._embedder
        other.index = self.index.without(skus)
        return other

    # ------------------------------------------------------------------ recognition
    def scores(self, crops: list[np.ndarray]) -> np.ndarray:
        """Similarity of every crop to every gallery product -> ``[n_crops, n_products]``."""
        if self.is_local:
            return self.index.similarities(crops)
        return self.index.similarities(self.embedder.embed(crops))

    def recognise(self, crops: list[np.ndarray], scores: np.ndarray | None = None) -> list[dict]:
        """Top-k candidates and the open-set decision for every crop."""
        if scores is None:
            scores = self.scores(crops)
        names, values = top_k(scores, self.skus, int(self.cfg["recognition"]["top_k"]))
        results = []
        for candidates, candidate_scores in zip(names, values):
            best = float(candidate_scores[0])
            results.append({
                "sku": candidates[0], "score": best, "known": best >= self.threshold,   # F3: similarity threshold
                "candidates": [[c, float(s)] for c, s in zip(candidates, candidate_scores)],
            })
        return results
