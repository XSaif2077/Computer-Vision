"""Classical recognition with local features (F2 a) - also the non-deep-learning baseline (C5).

Pipeline for one query crop, straight from the classical part of the course:

1. **Keypoints + descriptors** - ORB (binary, Hamming distance) or SIFT
   (float, Euclidean distance) on the grey-level image.
2. **Lowe's ratio test** - a query descriptor is matched to a gallery image only
   if its nearest neighbour there is clearly closer than the second nearest
   (``d1 < ratio * d2``).  The number of surviving matches ranks the gallery.
3. **RANSAC verification** - for the best ``shortlist`` candidates a homography
   is fitted with RANSAC; matches that agree with it are *inliers*.  A candidate
   with at least ``min_inliers`` inliers is geometrically verified and ranks
   above every unverified one.

There is no learning and no index structure: every query is compared with every
gallery image, which is why this method is slow (see the latency table).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .features import load_rgb

VERIFIED_BONUS = 1000.0  # verified candidates score 1000 + inliers, unverified ones their match count


class LocalIndex:
    def __init__(self, cfg: dict):
        self.cfg = dict(cfg)
        kind = cfg["detector"].upper()
        if kind == "ORB":
            self.extractor = cv2.ORB_create(nfeatures=int(cfg["n_features"]))
            self.norm = cv2.NORM_HAMMING
        elif kind == "SIFT":
            self.extractor = cv2.SIFT_create(nfeatures=int(cfg["n_features"]))
            self.norm = cv2.NORM_L2
        else:
            raise ValueError(f"unknown local feature detector: {kind!r}")
        self.matcher = cv2.BFMatcher(self.norm)   # brute force: exact nearest neighbours
        self.skus: list[str] = []
        self.points: list[np.ndarray] = []        # per product: keypoint coordinates [n, 2]
        self.descriptors: list[np.ndarray] = []   # per product: descriptors [n, 32] (ORB) or [n, 128] (SIFT)

    # ------------------------------------------------------------------ description
    def describe(self, image: np.ndarray):
        """RGB image -> (keypoint coordinates ``[n, 2]``, descriptors ``[n, d]`` uint8)."""
        grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        scale = float(self.cfg["max_side"]) / max(grey.shape[:2])
        grey = cv2.resize(grey, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        keypoints, descriptors = self.extractor.detectAndCompute(grey, None)
        if descriptors is None or len(keypoints) == 0:
            width = 32 if self.norm == cv2.NORM_HAMMING else 128
            return np.zeros((0, 2), np.float32), np.zeros((0, width), np.uint8)
        points = np.float32([kp.pt for kp in keypoints])
        return points, np.clip(np.rint(descriptors), 0, 255).astype(np.uint8)  # SIFT values are 0..255 too

    def _for_matching(self, descriptors: np.ndarray) -> np.ndarray:
        return descriptors if self.norm == cv2.NORM_HAMMING else descriptors.astype(np.float32)

    # ------------------------------------------------------------------ build / update
    def build(self, products: dict, progress=None) -> "LocalIndex":
        items = sorted(products.items())
        for n, (sku, path) in enumerate(items, 1):
            self.add_sku(sku, path)
            if progress and (n % 500 == 0 or n == len(items)):
                progress(n, len(items))
        return self

    def add_sku(self, sku: str, image_path) -> None:
        if sku in self.skus:
            self.remove_sku(sku)
        points, descriptors = self.describe(load_rgb(image_path))
        position = int(np.searchsorted(self.skus, sku))   # keep the products sorted by SKU id
        self.skus.insert(position, sku)
        self.points.insert(position, points)
        self.descriptors.insert(position, descriptors)

    def remove_sku(self, sku: str) -> int:
        if sku not in self.skus:
            return 0
        position = self.skus.index(sku)
        for collection in (self.skus, self.points, self.descriptors):
            del collection[position]
        return 1

    def without(self, skus) -> "LocalIndex":
        drop = set(skus)
        other = LocalIndex(self.cfg)
        keep = [i for i, sku in enumerate(self.skus) if sku not in drop]
        other.skus = [self.skus[i] for i in keep]
        other.points = [self.points[i] for i in keep]
        other.descriptors = [self.descriptors[i] for i in keep]
        return other

    # ------------------------------------------------------------------ matching
    def _good_matches(self, query_desc, gallery_desc):
        """Matches that pass Lowe's ratio test."""
        if len(query_desc) < 2 or len(gallery_desc) < 2:
            return []
        pairs = self.matcher.knnMatch(query_desc, gallery_desc, k=2)
        ratio = float(self.cfg["ratio"])
        return [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]

    def score_one(self, image: np.ndarray) -> np.ndarray:
        """Score of one query crop against every gallery product -> ``[n_products]``."""
        query_points, query_desc = self.describe(image)
        query_desc = self._for_matching(query_desc)
        scores = np.zeros(len(self.skus), dtype=np.float32)
        for p, gallery_desc in enumerate(self.descriptors):
            scores[p] = len(self._good_matches(query_desc, self._for_matching(gallery_desc)))

        # RANSAC verification of the most promising candidates only
        for p in np.argsort(-scores, kind="stable")[: int(self.cfg["shortlist"])]:
            good = self._good_matches(query_desc, self._for_matching(self.descriptors[p]))
            if len(good) < 4:                     # a homography needs at least 4 point pairs
                continue
            src = np.float32([query_points[m.queryIdx] for m in good]).reshape(-1, 1, 2)
            dst = np.float32([self.points[p][m.trainIdx] for m in good]).reshape(-1, 1, 2)
            _, mask = cv2.findHomography(src, dst, cv2.RANSAC, float(self.cfg["ransac_reproj_px"]))
            inliers = int(mask.sum()) if mask is not None else 0
            if inliers >= int(self.cfg["min_inliers"]):
                scores[p] = VERIFIED_BONUS + inliers
        return scores

    def similarities(self, images: list[np.ndarray]) -> np.ndarray:
        """Scores of several query crops -> ``[n_queries, n_products]`` (same interface as GalleryIndex)."""
        if not images:
            return np.zeros((0, len(self.skus)), dtype=np.float32)
        return np.stack([self.score_one(image) for image in images])

    # ------------------------------------------------------------------ disk
    def save(self, directory) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        offsets = np.cumsum([0] + [len(d) for d in self.descriptors])
        width = 32 if self.norm == cv2.NORM_HAMMING else 128
        np.savez(directory / "local.npz", offsets=offsets,
                 points=np.concatenate(self.points) if self.points else np.zeros((0, 2), np.float32),
                 descriptors=np.concatenate(self.descriptors) if self.descriptors else np.zeros((0, width), np.uint8))
        with open(directory / "meta.json", "w", encoding="utf-8") as f:
            json.dump({"method_config": self.cfg, "skus": self.skus, "products": len(self.skus)}, f)

    @classmethod
    def load(cls, directory) -> "LocalIndex":
        directory = Path(directory)
        with open(directory / "meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        index = cls(meta["method_config"])
        # read every array ONCE: NpzFile re-reads the whole array from disk on each key access
        with np.load(directory / "local.npz") as arrays:
            offsets, points, descriptors = arrays["offsets"], arrays["points"], arrays["descriptors"]
        index.skus = list(meta["skus"])
        index.points = [points[offsets[i]:offsets[i + 1]] for i in range(len(index.skus))]
        index.descriptors = [descriptors[offsets[i]:offsets[i + 1]] for i in range(len(index.skus))]
        return index

    def memory_bytes(self) -> int:
        return int(sum(d.nbytes for d in self.descriptors) + sum(p.nbytes for p in self.points))
