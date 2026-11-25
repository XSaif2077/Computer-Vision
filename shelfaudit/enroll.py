"""REMEMBER (teacher's rubric): enrol many products at once, one photo each, without retraining.

Like registering a class from one photo per student: every photo becomes one gallery row (its embedding plus
synthetic views, see ``gallery.describe_references``).  The file name becomes the product id, e.g. the photo
``parle_g.jpg`` with the prefix ``My/`` is remembered as ``My/parle_g``.
"""
from __future__ import annotations

import re
from pathlib import Path

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def product_ids(paths, prefix: str = "My/") -> list[tuple[str, Path]]:
    """``(product id, photo path)`` for every image file; other files are skipped.

    Spaces and unusual characters become ``_``; a repeated name gets ``_2``, ``_3`` ...
    """
    prefix = re.sub(r"[^A-Za-z0-9/_.-]+", "_", (prefix or "").strip()).strip("/")
    prefix = f"{prefix}/" if prefix else ""
    items, seen = [], {}
    for path in paths:
        path = Path(path)
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        sku = prefix + (re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem).strip("._") or "product")
        seen[sku] = seen.get(sku, 0) + 1
        items.append((sku if seen[sku] == 1 else f"{sku}_{seen[sku]}", path))
    return items


def enrol(recognizer, items, log=None) -> list[dict]:
    """Add every ``(product id, photo)`` to the recognizer's gallery; a bad photo is reported, not fatal.

    The caller saves the gallery afterwards (``recognizer.save()``).
    """
    results = []
    for sku, path in items:
        replaced = sku in recognizer.skus
        try:
            seconds = recognizer.add_sku(sku, path)
        except Exception as error:                       # unreadable or corrupt photo
            results.append({"sku": sku, "photo": str(path), "error": f"{type(error).__name__}: {error}"})
            if log:
                log(f"  {sku}: NOT added ({error})")
            continue
        results.append({"sku": sku, "photo": str(path), "seconds": round(float(seconds), 3), "replaced": replaced})
        if log:
            log(f"  {sku}: {'replaced' if replaced else 'remembered'} in {seconds:.2f} s")
    return results
