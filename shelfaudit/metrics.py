"""Small, dependency-free metric functions used by the evaluation (so every number can be explained)."""
from __future__ import annotations

import numpy as np


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every box in ``a`` ``[n, 4]`` with every box in ``b`` ``[m, 4]`` -> ``[n, m]``."""
    a, b = np.asarray(a, dtype=np.float64).reshape(-1, 4), np.asarray(b, dtype=np.float64).reshape(-1, 4)
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match_detections(pred_boxes, pred_scores, gt_boxes, iou_threshold: float = 0.5):
    """Greedy matching, best score first; each ground-truth box can be matched once.

    Returns ``(is_true_positive [n_pred], matched_gt_index [n_pred] or -1)`` in the ORIGINAL order.
    """
    pred_boxes = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    true_positive = np.zeros(len(pred_boxes), dtype=bool)
    matched = np.full(len(pred_boxes), -1, dtype=int)
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return true_positive, matched
    ious = iou_matrix(pred_boxes, gt_boxes)
    taken = np.zeros(len(gt_boxes), dtype=bool)
    for i in np.argsort(-np.asarray(pred_scores), kind="stable"):
        candidates = np.where(~taken, ious[i], -1.0)
        j = int(candidates.argmax())
        if candidates[j] >= iou_threshold:
            true_positive[i], matched[i], taken[j] = True, j, True
    return true_positive, matched


def average_precision(true_positive, scores, n_ground_truth: int) -> float:
    """AP of one class from pooled detections (COCO-style 101-point interpolation)."""
    if n_ground_truth == 0 or len(scores) == 0:
        return 0.0
    order = np.argsort(-np.asarray(scores), kind="stable")
    tp = np.asarray(true_positive, dtype=np.float64)[order]
    cum_tp, cum_fp = np.cumsum(tp), np.cumsum(1.0 - tp)
    recall = cum_tp / n_ground_truth
    precision = cum_tp / (cum_tp + cum_fp)
    recall = np.concatenate([[0.0], recall, [1.0]])
    precision = np.concatenate([[1.0], precision, [0.0]])
    precision = np.flip(np.maximum.accumulate(np.flip(precision)))      # make precision non-increasing
    grid = np.linspace(0, 1, 101)
    integrate = getattr(np, "trapezoid", None) or np.trapz          # NumPy 2 renamed trapz
    return float(integrate(np.interp(grid, recall, precision), grid))


def topk_accuracy(scores: np.ndarray, skus: list[str], labels: list[str], ks=(1, 5)) -> dict:
    """Fraction of queries whose true SKU is among the k best-scoring gallery products."""
    column = {sku: j for j, sku in enumerate(skus)}
    order = np.argsort(-scores, axis=1, kind="stable")[:, : max(ks)]
    truth = np.array([column.get(label, -1) for label in labels])
    return {f"top{k}": float((order[:, :k] == truth[:, None]).any(axis=1).mean()) for k in ks}


def latency_stats(times_ms) -> dict:
    """Mean / median / 95th percentile of a list of timings in milliseconds (C9)."""
    t = np.asarray(times_ms, dtype=np.float64)
    return {"runs": int(len(t)), "mean_ms": round(float(t.mean()), 2), "p50_ms": round(float(np.percentile(t, 50)), 2),
            "p95_ms": round(float(np.percentile(t, 95)), 2), "max_ms": round(float(t.max()), 2),
            "times_ms": [round(float(v), 2) for v in t]}             # raw log of every timed run
