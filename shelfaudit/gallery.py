"""The reference gallery ("index") for embedding-based recognition (F2, F3, F6).

The index is just a matrix: one L2-normalised vector per gallery product (or
one per synthetic view when ``aggregate: max``).  Recognising a crop is a
k-nearest-neighbour search: embed the crop, multiply with the matrix, sort.

* Adding a product  = append its vector(s)      -> ``add_sku``   (requirement F6)
* Removing a product = delete its vector(s)     -> ``remove_sku``
* No model weights ever change, so nothing has to be retrained.

Files of an index directory:  ``vectors.npy`` (float32 ``[rows, dim]``) and
``meta.json`` (which SKU each row belongs to and how the index was built).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .features import Embedder, gallery_views, load_rgb


class GalleryIndex:
    def __init__(self, vectors: np.ndarray, row_skus: list[str], meta: dict):
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.row_skus = list(row_skus)          # SKU id of every row of ``vectors``
        self.meta = dict(meta)
        self._refresh()

    def _refresh(self) -> None:
        """Rebuild the helper tables after rows were added or removed."""
        self.skus = sorted(set(self.row_skus))                      # the products, in a fixed order
        column = {sku: i for i, sku in enumerate(self.skus)}
        self.row_to_product = np.array([column[s] for s in self.row_skus], dtype=np.int64)

    # ------------------------------------------------------------------ build / update
    @staticmethod
    def embed_reference(embedder: Embedder, image_path, sku: str, cfg_augment: dict, seed: int) -> np.ndarray:
        """Vectors that represent one product: its studio image plus synthetic views, aggregated."""
        views = gallery_views(load_rgb(image_path), sku, cfg_augment, seed)
        vectors = embedder.embed(views)
        if cfg_augment.get("aggregate", "mean") == "mean":
            mean = vectors.mean(axis=0, keepdims=True)
            vectors = mean / np.linalg.norm(mean, axis=1, keepdims=True)  # back to unit length
        return vectors.astype(np.float32)

    @classmethod
    def build(cls, embedder: Embedder, products: dict, cfg_augment: dict, seed: int, method: str,
              progress=None) -> "GalleryIndex":
        """Embed every reference image.  ``products`` maps SKU id -> image path."""
        chunks, row_skus = [], []
        items = sorted(products.items())
        for n, (sku, path) in enumerate(items, 1):
            vectors = cls.embed_reference(embedder, path, sku, cfg_augment, seed)
            chunks.append(vectors)
            row_skus.extend([sku] * len(vectors))
            if progress and (n % 200 == 0 or n == len(items)):
                progress(n, len(items))
        meta = {
            "method": method, "backbone": embedder.backbone_name, "input_size": embedder.input_size,
            "pad_to_square": embedder.pad_to_square, "augment": dict(cfg_augment), "seed": seed,
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        return cls(np.concatenate(chunks), row_skus, meta)

    def add_sku(self, sku: str, vectors: np.ndarray) -> None:
        """Add (or replace) a product.  This is all "indexing a new SKU" needs."""
        if sku in self.skus:
            self.remove_sku(sku)
        self.vectors = np.concatenate([self.vectors, vectors.astype(np.float32)])
        self.row_skus.extend([sku] * len(vectors))
        self._refresh()

    def remove_sku(self, sku: str) -> int:
        """Delete every row of a product; returns how many rows were removed."""
        keep = np.array([s != sku for s in self.row_skus], dtype=bool)
        removed = int((~keep).sum())
        self.vectors = np.ascontiguousarray(self.vectors[keep])
        self.row_skus = [s for s in self.row_skus if s != sku]
        self._refresh()
        return removed

    def without(self, skus) -> "GalleryIndex":
        """A copy of the index with some products removed (open-set protocol)."""
        drop = set(skus)
        keep = np.array([s not in drop for s in self.row_skus], dtype=bool)
        return GalleryIndex(self.vectors[keep], [s for s in self.row_skus if s not in drop], self.meta)

    # ------------------------------------------------------------------ search
    def similarities(self, queries: np.ndarray) -> np.ndarray:
        """Cosine similarity of every query to every product -> ``[n_queries, n_products]``.

        With several rows per product the best row counts (maximum).
        """
        row_scores = queries.astype(np.float32) @ self.vectors.T          # [n, rows]
        if len(self.row_skus) == len(self.skus):                          # one row per product
            order = np.argsort(self.row_to_product)
            return row_scores[:, order]
        product_scores = np.full((len(queries), len(self.skus)), -1.0, dtype=np.float32)
        np.maximum.at(product_scores, (slice(None), self.row_to_product), row_scores)
        return product_scores

    # ------------------------------------------------------------------ disk
    def save(self, directory) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        meta = dict(self.meta, rows=self.row_skus, products=len(self.skus), dim=int(self.vectors.shape[1]))
        tmp = directory / "meta.json.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        tmp.replace(directory / "meta.json")      # atomic: a crash never leaves a half-written file

    @classmethod
    def load(cls, directory) -> "GalleryIndex":
        directory = Path(directory)
        with open(directory / "meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        row_skus = meta.pop("rows")
        return cls(np.load(directory / "vectors.npy"), row_skus, meta)

    def memory_bytes(self) -> int:
        return int(self.vectors.nbytes)


def top_k(scores: np.ndarray, skus: list[str], k: int):
    """Best ``k`` products for every query.  Returns (``[n][k]`` SKU ids, ``[n, k]`` scores)."""
    k = min(k, scores.shape[1])
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    best_scores = np.take_along_axis(scores, order, axis=1)
    return [[skus[j] for j in row] for row in order], best_scores
