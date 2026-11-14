"""The reference gallery ("index") for embedding-based recognition (F2, F3, F6).

The index holds one row per gallery product:

* ``vectors`` - the embedding of its studio image (mean over the original and a few
  synthetic views, each backbone block L2-normalised),
* ``layout`` / ``hue`` - the two classical colour descriptors of the studio image.

Recognising a crop is a nearest-neighbour search over these rows::

    score(crop, product) = embedding similarity                      (sum of cosines)
                         + layout_weight * colour-layout similarity
                         + hue_weight    * hue-histogram similarity

* Adding a product   = append one row   -> ``add_sku``    (requirement F6)
* Removing a product = delete one row   -> ``remove_sku``
* No model weights ever change, so nothing has to be retrained.

Files of an index directory: ``index.npz`` (the three arrays) and ``meta.json``
(SKU id of every row and how the index was built).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import colour
from .features import Embedder, gallery_views, load_rgb


def describe(embedder: Embedder, images: list[np.ndarray]) -> dict:
    """Features of query crops: embedding vectors plus the two colour descriptors."""
    vectors = embedder.embed(images)
    return {
        "vectors": vectors, "backbones": embedder.backbone_names, "block_dims": embedder.block_dims,
        "layout": np.stack([colour.colour_layout(im) for im in images]) if images else np.zeros((0, 1), np.float32),
        "hue": np.stack([colour.hue_histogram(im) for im in images]) if images else np.zeros((0, 1), np.float32),
    }


def describe_references(embedder: Embedder, items: list, cfg_augment: dict, seed: int) -> dict:
    """Gallery rows for several studio images.  ``items`` is a list of ``(sku, image_path)``.

    Each product is represented by the MEAN embedding of its original image and a few
    synthetic "shelf-like" views, plus the colour descriptors of the original image.
    """
    images = [load_rgb(path) for _, path in items]
    views, counts = [], []
    for (sku, _), image in zip(items, images):
        product_views = gallery_views(image, sku, cfg_augment, seed)
        views.extend(product_views)
        counts.append(len(product_views))
    vectors = embedder.embed(views)                                  # one batch for all views of all products
    means, start = [], 0
    for count in counts:
        means.append(vectors[start:start + count].mean(axis=0))
        start += count
    return {
        "vectors": embedder.renormalise(np.stack(means)),
        "layout": np.stack([colour.colour_layout(image) for image in images]),
        "hue": np.stack([colour.hue_histogram(image) for image in images]),
    }


class GalleryIndex:
    ARRAYS = ("vectors", "layout", "hue")

    def __init__(self, skus: list[str], arrays: dict, meta: dict):
        self.skus = list(skus)                                       # SKU id of every row, kept sorted
        self.arrays = {name: np.ascontiguousarray(arrays[name], dtype=np.float32) for name in self.ARRAYS}
        self.meta = dict(meta)

    # ------------------------------------------------------------------ build / update
    @classmethod
    def build(cls, embedder: Embedder, products: dict, cfg_augment: dict, seed: int, method: str,
              progress=None) -> "GalleryIndex":
        """Describe every reference image.  ``products`` maps SKU id -> image path."""
        items = sorted(products.items())
        rows = []
        for start in range(0, len(items), 16):                       # 16 products at a time
            rows.append(describe_references(embedder, items[start:start + 16], cfg_augment, seed))
            done = min(start + 16, len(items))
            if progress and (done % 400 == 0 or done == len(items)):
                progress(done, len(items))
        arrays = {name: np.concatenate([row[name] for row in rows]) for name in cls.ARRAYS}
        meta = {
            "index": method, "backbones": embedder.backbone_names, "block_dims": embedder.block_dims,
            "input_size": embedder.input_size,
            "pad_to_square": embedder.pad_to_square, "augment": dict(cfg_augment), "seed": seed,
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        return cls([sku for sku, _ in items], arrays, meta)

    def add_sku(self, sku: str, row: dict) -> None:
        """Add (or replace) a product.  This is all that "indexing a new SKU" needs."""
        self.remove_sku(sku)
        position = int(np.searchsorted(self.skus, sku))             # keep rows sorted by SKU id
        self.skus.insert(position, sku)
        for name in self.ARRAYS:
            self.arrays[name] = np.insert(self.arrays[name], position, row[name].astype(np.float32), axis=0)

    def remove_sku(self, sku: str) -> int:
        """Delete the row of a product; returns 1 if it existed, else 0."""
        if sku not in self.skus:
            return 0
        position = self.skus.index(sku)
        del self.skus[position]
        for name in self.ARRAYS:
            self.arrays[name] = np.delete(self.arrays[name], position, axis=0)
        return 1

    def without(self, skus) -> "GalleryIndex":
        """A copy of the index with some products removed (open-set protocol)."""
        drop = set(skus)
        keep = np.array([s not in drop for s in self.skus], dtype=bool)
        return GalleryIndex([s for s in self.skus if s not in drop],
                            {name: self.arrays[name][keep] for name in self.ARRAYS}, self.meta)

    # ------------------------------------------------------------------ search
    def block_slices(self) -> dict:
        """Column range of every backbone inside ``vectors`` (blocks are stored side by side)."""
        slices, start = {}, 0
        for name, dim in zip(self.meta["backbones"], self.meta["block_dims"]):
            slices[name] = slice(start, start + dim)
            start += dim
        return slices

    def similarities(self, query: dict, layout_weight: float = 0.0, hue_weight: float = 0.0) -> np.ndarray:
        """Score of every query crop against every product -> ``[n_queries, n_products]``.

        ``query`` comes from :func:`describe`.  Only the backbones the query was embedded with
        are compared, so a method may use a subset of the backbones stored in the index.
        """
        gallery_slices = self.block_slices()
        scores = np.zeros((len(query["vectors"]), len(self.skus)), dtype=np.float32)
        start = 0
        for name, dim in zip(query["backbones"], query["block_dims"]):
            scores += query["vectors"][:, start:start + dim] @ self.arrays["vectors"][:, gallery_slices[name]].T
            start += dim                                                               # sum of cosine similarities
        for begin in range(0, len(scores), 64):                                        # chunked to limit memory
            chunk = slice(begin, begin + 64)
            if layout_weight:
                scores[chunk] += layout_weight * colour.layout_similarity(query["layout"][chunk], self.arrays["layout"])
            if hue_weight:
                scores[chunk] += hue_weight * colour.hue_similarity(query["hue"][chunk], self.arrays["hue"])
        return scores

    # ------------------------------------------------------------------ disk
    def save(self, directory) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez(directory / "index.npz", **self.arrays)
        meta = dict(self.meta, skus=self.skus, products=len(self.skus), dim=int(self.arrays["vectors"].shape[1]))
        tmp = directory / "meta.json.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        tmp.replace(directory / "meta.json")      # atomic: a crash never leaves a half-written file

    @classmethod
    def load(cls, directory) -> "GalleryIndex":
        directory = Path(directory)
        with open(directory / "meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        skus = meta.pop("skus")
        with np.load(directory / "index.npz") as stored:
            arrays = {name: stored[name] for name in cls.ARRAYS}
        return cls(skus, arrays, meta)

    def memory_bytes(self) -> int:
        return int(sum(a.nbytes for a in self.arrays.values()))


def top_k(scores: np.ndarray, skus: list[str], k: int):
    """Best ``k`` products for every query.  Returns (``[n][k]`` SKU ids, ``[n, k]`` scores)."""
    k = min(k, scores.shape[1])
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    best_scores = np.take_along_axis(scores, order, axis=1)
    return [[skus[j] for j in row] for row in order], best_scores
