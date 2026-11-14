"""F1: class-agnostic product detector (YOLO fine-tuned on SKU-110K) and its inference modes.

The detector knows a single class, ``object``: it only answers *where* the
products are.  *Which* product a box shows is decided later by retrieval.

Inference modes (``detector.infer.mode``):

* ``single``     - one pass at ``imgsz``.
* ``multiscale`` - one pass per entry of ``scales``; the results are merged.
  Small network inputs find large close-up products, large inputs find the
  small products of dense shelves.
* ``tiled``      - one pass on the full image plus one pass per overlapping
  tile; each tile is enlarged to ``imgsz``, so small products are seen at a
  higher resolution (requirement F1: "high-resolution or tiled inference").

Boxes from several passes are merged with greedy non-maximum suppression.  In
addition to the usual IoU test, a box is dropped when most of it lies inside a
better-scoring box; this removes the half-products that appear at tile borders.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import path_of
from .features import pick_device


def merge_boxes(boxes: np.ndarray, scores: np.ndarray, nms_iou: float, containment: float):
    """Greedy NMS with an extra "contained in a better box" test.  Returns the kept (boxes, scores)."""
    if len(boxes) == 0:
        return boxes.reshape(0, 4), scores.reshape(0)
    order = np.argsort(-scores, kind="stable")
    boxes, scores = boxes[order], scores[order]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep: list[int] = []
    for i in range(len(boxes)):
        if keep:
            kept = boxes[keep]
            iw = np.clip(np.minimum(kept[:, 2], boxes[i, 2]) - np.maximum(kept[:, 0], boxes[i, 0]), 0, None)
            ih = np.clip(np.minimum(kept[:, 3], boxes[i, 3]) - np.maximum(kept[:, 1], boxes[i, 1]), 0, None)
            inter = iw * ih
            iou = inter / (areas[keep] + areas[i] - inter + 1e-9)
            inside = inter / (areas[i] + 1e-9)        # fraction of box i covered by a better box
            if (iou >= nms_iou).any() or (inside >= containment).any():
                continue
        keep.append(i)
    return boxes[keep], scores[keep]


def tile_windows(width: int, height: int, grid, overlap: float) -> list[tuple[int, int, int, int]]:
    """Overlapping tiles ``(x1, y1, x2, y2)`` covering the image in a ``grid = [columns, rows]`` layout."""
    columns, rows = int(grid[0]), int(grid[1])
    tile_w = width / (columns - (columns - 1) * overlap)
    tile_h = height / (rows - (rows - 1) * overlap)
    windows = []
    for r in range(rows):
        for c in range(columns):
            x1 = int(round(c * tile_w * (1 - overlap)))
            y1 = int(round(r * tile_h * (1 - overlap)))
            windows.append((x1, y1, min(width, int(round(x1 + tile_w))), min(height, int(round(y1 + tile_h)))))
    return windows


class ProductDetector:
    def __init__(self, cfg: dict, weights=None):
        from ultralytics import YOLO

        self.cfg = cfg["detector"]["infer"]
        weights = Path(weights) if weights else path_of(cfg, "detector_weights")
        if not weights.exists():
            raise FileNotFoundError(
                f"detector weights not found: {weights}\nTrain them with `python -m shelfaudit train` "
                "(Colab notebook) or copy the trained file to this path.")
        self.weights = weights
        self.model = YOLO(str(weights))
        device = pick_device(self.cfg.get("device", "auto"))
        self.device = 0 if device.startswith("cuda") else "cpu"

    def _predict(self, image_rgb: np.ndarray, imgsz: int, conf: float):
        """One YOLO pass on an RGB array -> (boxes ``[n, 4]`` in pixels of that array, scores ``[n]``)."""
        result = self.model.predict(
            image_rgb[:, :, ::-1],              # Ultralytics expects BGR for numpy input
            imgsz=int(imgsz), conf=float(conf), iou=float(self.cfg["nms_iou"]), max_det=int(self.cfg["max_det"]),
            device=self.device, half=bool(self.cfg.get("half", False)), verbose=False)[0]
        return (result.boxes.xyxy.cpu().numpy().astype(np.float32),
                result.boxes.conf.cpu().numpy().astype(np.float32))

    def detect(self, image_rgb: np.ndarray, conf: float | None = None, mode: str | None = None):
        """Detect all product facings.  Returns ``(boxes [n, 4], scores [n])`` sorted by score."""
        conf = self.cfg["conf"] if conf is None else conf
        mode = mode or self.cfg["mode"]
        height, width = image_rgb.shape[:2]
        all_boxes, all_scores = [], []

        if mode == "single":
            passes = [(None, self.cfg["imgsz"])]
        elif mode == "multiscale":
            passes = [(None, size) for size in self.cfg["scales"]]
        elif mode == "tiled":
            passes = [(None, self.cfg["imgsz"])]
            passes += [(w, self.cfg["imgsz"]) for w in tile_windows(width, height, self.cfg["tile_grid"],
                                                                 self.cfg["tile_overlap"])]
        else:
            raise ValueError(f"unknown detector mode: {mode!r}")

        for window, imgsz in passes:
            if window is None:
                boxes, scores = self._predict(image_rgb, imgsz, conf)
            else:
                x1, y1, x2, y2 = window
                boxes, scores = self._predict(image_rgb[y1:y2, x1:x2], imgsz, conf)
                boxes = boxes + np.float32([x1, y1, x1, y1])      # tile coordinates -> image coordinates
            all_boxes.append(boxes)
            all_scores.append(scores)

        boxes, scores = np.concatenate(all_boxes), np.concatenate(all_scores)
        boxes, scores = merge_boxes(boxes, scores, float(self.cfg["nms_iou"]), float(self.cfg["containment"]))
        return boxes[: int(self.cfg["max_det"])], scores[: int(self.cfg["max_det"])]
