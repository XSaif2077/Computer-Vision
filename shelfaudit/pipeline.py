"""The end-to-end shelf audit: detect -> crop -> recognise -> rows -> align -> report."""
from __future__ import annotations

import time

import numpy as np

from .features import crop_box
from .planogram import audit_planogram
from .recognizer import Recognizer
from .rows import group_rows


def make_agree(cfg: dict, skus: list[str], scores: np.ndarray, observations: list[dict]):
    """Build the test "may detection k be the expected SKU?" used by the planogram alignment.

    * ``top1``   - only if the detection is a known product and its best match is the expected SKU.
    * ``verify`` - planogram-aware verification.  The planogram tells us which product *should*
      be there, so we test that hypothesis directly: the expected SKU must be in the gallery,
      reach ``verify_min_score``, be among the ``verify_top_k`` best matches and score within
      ``verify_margin`` of the best match.  This forgives a confusion between two almost
      identical packages without accepting a clearly different product.
    """
    rule = cfg["compliance"]["match_rule"]
    column = {sku: j for j, sku in enumerate(skus)}
    top_k, margin = int(cfg["compliance"]["verify_top_k"]), float(cfg["compliance"]["verify_margin"])
    min_score = float(cfg["compliance"]["verify_min_score"])

    def agree(expected_sku: str, k: int) -> bool:
        obs = observations[k]
        if rule == "top1":
            return obs["known"] and obs["sku"] == expected_sku
        if expected_sku not in column:                      # e.g. the product was removed from the gallery
            return False
        expected_score = float(scores[k, column[expected_sku]])
        rank = 1 + int((scores[k] > expected_score).sum())
        return expected_score >= min_score and rank <= top_k and expected_score >= obs["score"] - margin

    return agree


class ShelfAuditor:
    """Holds the detector and the recognizer and runs audits."""

    def __init__(self, cfg: dict, recognizer: Recognizer | None = None, detector=None):
        self.cfg = cfg
        self.recognizer = recognizer or Recognizer(cfg).load()
        self._detector = detector

    @property
    def detector(self):
        if self._detector is None:                           # loaded on first use
            from .detector import ProductDetector

            self._detector = ProductDetector(self.cfg)
        return self._detector

    def observe(self, image: np.ndarray, boxes=None, detection_scores=None) -> dict:
        """Detect (unless ``boxes`` are given), recognise every crop and group the boxes into rows."""
        timing = {}
        start = time.perf_counter()
        if boxes is None:
            boxes, detection_scores = self.detector.detect(image)
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        if detection_scores is None:
            detection_scores = np.ones(len(boxes), dtype=np.float32)
        timing["detect_ms"] = 1000 * (time.perf_counter() - start)

        start = time.perf_counter()
        crops = [crop_box(image, box) for box in boxes]
        analysis = self.recognizer.analyse(crops)
        scores = analysis["scores"]
        recognised = self.recognizer.recognise(crops, analysis)
        timing["recognise_ms"] = 1000 * (time.perf_counter() - start)

        observations = []
        for box, det_score, rec in zip(boxes, detection_scores, recognised):
            observations.append({"box": [round(float(v), 1) for v in box], "detection_score": round(float(det_score), 4),
                                 **rec})
        rows = group_rows([o["box"] for o in observations], self.cfg["rows"]["method"],
                          float(self.cfg["rows"]["center_tolerance"]))
        return {"observations": observations, "scores": scores, "rows": rows, "timing": timing}

    def compare(self, observed: dict, planogram: dict) -> dict:
        """Align an already observed shelf with a planogram (cheap: no neural network runs here)."""
        start = time.perf_counter()
        agree = make_agree(self.cfg, self.recognizer.skus, observed["scores"], observed["observations"])
        report = audit_planogram(planogram, observed["observations"], observed["rows"], agree,
                                 float(self.cfg["compliance"]["mismatch_penalty"]),
                                 float(self.cfg["compliance"]["gap_penalty"]))
        timing = dict(observed["timing"], align_ms=1000 * (time.perf_counter() - start))
        timing["total_ms"] = sum(timing.values())
        report["detections"] = observed["observations"]
        report["observed_rows"] = observed["rows"]
        report["timing"] = {k: round(v, 1) for k, v in timing.items()}
        report["settings"] = {
            "recognition_method": self.recognizer.method, "open_set_threshold": self.recognizer.threshold,
            "match_rule": self.cfg["compliance"]["match_rule"], "gallery_products": len(self.recognizer.skus),
        }
        return report

    def audit(self, image: np.ndarray, planogram: dict, boxes=None, detection_scores=None) -> dict:
        """Full audit of one shelf image against its planogram (requirements F4 and F7)."""
        return self.compare(self.observe(image, boxes, detection_scores), planogram)
