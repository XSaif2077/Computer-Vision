"""Classical colour verification for near-identical product variants (F3: re-ranking).

Why this exists: flavour variants of one brand ("Jasmin" in a blue box, "Basmati" in a pink
box) share logo, layout and shape.  Self-supervised ViT features are trained to *ignore*
colour changes, so such variants look almost the same to them.  Two cheap hand-crafted
descriptors put the colour information back:

* **colour layout** - the image shrunk to an 8 x 8 grid in CIE-Lab: *which colour is where*.
  The mean lightness is removed so that a darker or brighter shelf photo does not matter.
* **hue histogram** - how much of each hue/saturation the package shows (plus four bins for
  white / grey / black pixels), after a grey-world white balance against coloured lighting.

Both are compared with the same descriptors of every gallery image and added to the
embedding similarity (see ``GalleryIndex.similarities``).
"""
from __future__ import annotations

import cv2
import numpy as np

GRID = 8                 # colour layout: GRID x GRID cells
HUE_BINS, SAT_BINS, GREY_BINS = 12, 3, 4
MARGIN = 0.08            # ignore this fraction of every border (neighbouring products, shelf edge)


def _centre(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    dy, dx = int(h * MARGIN), int(w * MARGIN)
    inner = image[dy:h - dy, dx:w - dx]
    return inner if inner.size else image


def colour_layout(image: np.ndarray) -> np.ndarray:
    """RGB image -> ``[GRID * GRID * 3]`` Lab layout (mean lightness removed, lightness half-weighted)."""
    small = cv2.resize(_centre(image), (GRID, GRID), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32).reshape(-1, 3)
    lab[:, 0] = (lab[:, 0] - lab[:, 0].mean()) * 0.5     # exposure-invariant, chroma counts more
    lab[:, 1:] -= 128.0                                   # a and b channels centred on neutral grey
    return lab.reshape(-1)


def hue_histogram(image: np.ndarray) -> np.ndarray:
    """RGB image -> normalised hue/saturation histogram with extra bins for unsaturated pixels."""
    small = cv2.resize(_centre(image), (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    channel_mean = small.reshape(-1, 3).mean(axis=0) + 1e-6
    balanced = np.clip(small * (channel_mean.mean() / channel_mean), 0, 255).astype(np.uint8)   # grey world
    hsv = cv2.cvtColor(balanced, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.float32)
    hue, sat, val = hsv[:, 0] / 180.0, hsv[:, 1] / 255.0, hsv[:, 2] / 255.0
    coloured = (sat >= 0.2) & (val >= 0.2)
    histogram = np.zeros(HUE_BINS * SAT_BINS + GREY_BINS, dtype=np.float32)
    hue_bin = np.minimum((hue[coloured] * HUE_BINS).astype(int), HUE_BINS - 1)
    sat_bin = np.minimum(((sat[coloured] - 0.2) / 0.8 * SAT_BINS).astype(int), SAT_BINS - 1)
    np.add.at(histogram, hue_bin * SAT_BINS + sat_bin, 1.0)
    grey_bin = np.minimum((val[~coloured] * GREY_BINS).astype(int), GREY_BINS - 1)
    np.add.at(histogram, HUE_BINS * SAT_BINS + grey_bin, 1.0)
    return histogram / max(1.0, float(histogram.sum()))


def layout_similarity(query: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    """``[n, d]`` vs ``[p, d]`` -> ``[n, p]``; 0 = identical layout, more negative = more different."""
    return -np.abs(query[:, None, :] - gallery[None, :, :]).mean(axis=2) / 20.0


def hue_similarity(query: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    """Histogram intersection ``[n, p]`` in [0, 1]; 1 = same colour distribution."""
    return np.minimum(query[:, None, :], gallery[None, :, :]).sum(axis=2)
