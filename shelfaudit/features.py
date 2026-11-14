"""Global image embeddings (F2 b and c) and synthetic gallery views.

An *embedding* is a vector that summarises what an image looks like.  We never
train or fine-tune anything here: the backbones are used exactly as published
(ResNet-50 trained on ImageNet, DINOv2 trained without labels), so a new
product only needs its reference image to be embedded (requirement F6 / "no
closed-set classifier retrained per SKU").

Every vector is L2-normalised, so the dot product of two vectors is their
cosine similarity (1 = same direction, 0 = unrelated).
"""
from __future__ import annotations

import hashlib
import os

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PAD_COLOUR = tuple(int(round(255 * m)) for m in IMAGENET_MEAN)  # becomes ~0 after normalisation


# --------------------------------------------------------------------------- image helpers
def load_rgb(path) -> np.ndarray:
    """Read an image as an RGB uint8 array, honouring the EXIF orientation of phone photos."""
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def crop_box(image: np.ndarray, box) -> np.ndarray:
    """Cut ``[x1, y1, x2, y2]`` out of an image (the box is clipped to the image first)."""
    h, w = image.shape[:2]
    x1, y1 = int(max(0, round(box[0]))), int(max(0, round(box[1])))
    x2, y2 = int(min(w, round(box[2]))), int(min(h, round(box[3])))
    if x2 - x1 < 2 or y2 - y1 < 2:  # degenerate box: return a tiny valid patch instead of failing
        x1, y1 = min(x1, w - 2), min(y1, h - 2)
        x2, y2 = x1 + 2, y1 + 2
    return image[y1:y2, x1:x2]


def pick_device(name: str = "auto") -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return "cuda:0" if str(name) == "0" else str(name)


def letterbox_square(image: np.ndarray, size: int, pad: bool) -> np.ndarray:
    """Resize to ``size x size``.  With ``pad`` the aspect ratio is kept and the rest is filled."""
    h, w = image.shape[:2]
    if pad:
        scale = size / max(h, w)
        new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)
        canvas = np.full((size, size, 3), PAD_COLOUR, dtype=np.uint8)
        top, left = (size - new_h) // 2, (size - new_w) // 2
        canvas[top:top + new_h, left:left + new_w] = resized
        return canvas
    interpolation = cv2.INTER_AREA if max(h, w) > size else cv2.INTER_CUBIC
    return cv2.resize(image, (size, size), interpolation=interpolation)


# --------------------------------------------------------------------------- backbones
def load_backbone(name: str, device: str):
    """Return a frozen feature extractor that maps a batch of images to one vector per image."""
    if name == "resnet50":
        import torchvision

        model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        model.fc = torch.nn.Identity()  # drop the 1000-class ImageNet classifier, keep the 2048-d pooled features
    elif name.startswith("dinov2_"):
        # torch.hub downloads the official code + weights once and caches them (~/.cache/torch/hub).
        repo = os.environ.get("DINOV2_REPO", "facebookresearch/dinov2:main")
        source = "local" if os.path.isdir(repo) else "github"
        model = torch.hub.load(repo, name, source=source, trust_repo=True, verbose=False)
    else:
        raise ValueError(f"unknown backbone: {name!r}")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.eval().to(device)


class Embedder:
    """Turns RGB images (numpy arrays) into L2-normalised embedding vectors."""

    def __init__(self, backbone: str, input_size: int = 224, pad_to_square: bool = True,
                 device: str = "auto", batch_size: int = 32):
        self.backbone_name = backbone
        self.input_size = int(input_size)
        self.pad_to_square = bool(pad_to_square)
        self.device = pick_device(device)
        self.batch_size = int(batch_size)
        self.model = load_backbone(backbone, self.device)

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        square = letterbox_square(image, self.input_size, self.pad_to_square)
        x = (square.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return x.transpose(2, 0, 1)  # HWC -> CHW

    @torch.inference_mode()
    def embed(self, images: list[np.ndarray]) -> np.ndarray:
        """``images``: list of RGB uint8 arrays of any size -> float32 array ``[n, dim]``."""
        if not images:
            return np.zeros((0, 1), dtype=np.float32)
        chunks = []
        for start in range(0, len(images), self.batch_size):
            batch = np.stack([self.preprocess(im) for im in images[start:start + self.batch_size]])
            features = self.model(torch.from_numpy(batch).to(self.device))  # DINOv2: CLS token, ResNet: pooled
            features = torch.nn.functional.normalize(features.float(), dim=1)
            chunks.append(features.cpu().numpy())
        return np.concatenate(chunks).astype(np.float32)


# --------------------------------------------------------------------------- synthetic gallery views
def stable_rng(*parts) -> np.random.Generator:
    """Random generator seeded from a stable hash of ``parts`` (same on every machine and run)."""
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def augment_view(image: np.ndarray, rng: np.random.Generator, cfg: dict) -> np.ndarray:
    """One synthetic "shelf-like" view of a studio image.

    Only the four operations allowed by the brief are used: perspective,
    colour jitter, blur and glare.  They imitate what happens between the
    studio and the shelf: oblique viewing angle, different lighting, a soft
    low-resolution crop and reflections on glossy packaging.
    """
    h, w = image.shape[:2]
    out = image

    # 1) perspective: move each corner by a random fraction of the image size
    p = float(cfg.get("perspective", 0.0))
    if p > 0:
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        shift = rng.uniform(-p, p, size=(4, 2)).astype(np.float32) * np.float32([w, h])
        matrix = cv2.getPerspectiveTransform(src, src + shift)
        out = cv2.warpPerspective(out, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # 2) colour jitter: brightness, contrast, saturation
    x = out.astype(np.float32)
    x *= 1.0 + rng.uniform(-cfg.get("brightness", 0.0), cfg.get("brightness", 0.0))
    mean = x.mean()
    x = (x - mean) * (1.0 + rng.uniform(-cfg.get("contrast", 0.0), cfg.get("contrast", 0.0))) + mean
    grey = x.mean(axis=2, keepdims=True)
    x = (x - grey) * (1.0 + rng.uniform(-cfg.get("saturation", 0.0), cfg.get("saturation", 0.0))) + grey

    # 3) glare: a soft bright blob, like a lamp reflected on the packaging
    if rng.random() < cfg.get("glare_prob", 0.0):
        lo, hi = cfg.get("glare_strength", [0.25, 0.6])
        cx, cy = rng.uniform(0.15, 0.85) * w, rng.uniform(0.15, 0.85) * h
        rx, ry = rng.uniform(0.15, 0.45) * w, rng.uniform(0.15, 0.45) * h
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        blob = np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))[..., None]
        x = x + rng.uniform(lo, hi) * blob * (255.0 - x)
    out = np.clip(x, 0, 255).astype(np.uint8)

    # 4) blur: shelf crops are softer than studio photographs
    lo, hi = cfg.get("blur_sigma", [0.0, 0.0])
    sigma = rng.uniform(lo, hi) * max(h, w) / 256.0  # sigma is given for a 256-pixel image
    if sigma > 0.1:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=float(sigma))
    return out


def gallery_views(image: np.ndarray, sku: str, cfg_augment: dict, seed: int) -> list[np.ndarray]:
    """The original studio image followed by ``views`` deterministic synthetic views."""
    views = [image]
    if cfg_augment.get("enabled", False):
        for v in range(int(cfg_augment.get("views", 0))):
            views.append(augment_view(image, stable_rng(seed, sku, v), cfg_augment))
    return views
