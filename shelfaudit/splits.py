"""Fixed, seeded splits with SHA-256 hashes (requirement C4).

Files written to ``splits/`` (all committed to git *before* any tuning):

==============================  ===============================================
``gp180_val.txt``               20 GP-180 shelf images - the ONLY data used to choose thresholds
``gp180_test.txt``              50 GP-180 shelf images - used once, for the reported numbers
``gp180_spare.txt``             valid GP-180 images left over (never tuned on, never reported)
``gallery_products.txt``        every SKU id of the reference gallery
``gallery_unknown.txt``         20 % of the gallery products, removed for the open-set protocol
``sku110k_test_subset.txt``     seeded subset of the official SKU-110K test split (A1)
``SHA256SUMS.txt``              one hash per list (compatible with ``sha256sum -c``)
==============================  ===============================================
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

from . import data
from .config import path_of
from .prepare import sha256_of_file

LISTS = [
    "gp180_all.txt",
    "gp180_val.txt",
    "gp180_test.txt",
    "gp180_spare.txt",
    "gallery_products.txt",
    "gallery_unknown.txt",
    "sku110k_test_subset.txt",
]


def _write_list(path: Path, items: list[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:  # LF on every OS so the hash is stable
        f.write("".join(f"{item}\n" for item in items))


def sku110k_official_test_images(sku110k_root: Path) -> list[str]:
    """File names of the official SKU-110K test split (from the Ultralytics list or the raw CSV)."""
    list_file = sku110k_root / "test.txt"
    csv_file = sku110k_root / "annotations" / "annotations_test.csv"
    if csv_file.exists():
        with open(csv_file, "r", encoding="utf-8") as f:
            names = {row[0] for row in csv.reader(f) if row}
    elif list_file.exists():
        names = {Path(line).name for line in data.read_list(list_file)}
    else:
        raise FileNotFoundError(f"no SKU-110K test list under {sku110k_root}")
    return sorted(names)


def make_splits(cfg: dict, summary: dict, sku110k_root: Path | None = None) -> dict:
    """Create all split lists.  ``summary`` is the dict returned by ``prepare_gp180``."""
    seed = cfg["seed"]
    out = path_of(cfg, "splits_dir")
    out.mkdir(parents=True, exist_ok=True)

    # --- GP-180: valid images -> 20 validation / 50 test / rest spare
    images = sorted(summary["valid"])
    random.Random(f"{seed}:gp180").shuffle(images)
    n_val, n_test = cfg["gp180"]["val_size"], cfg["gp180"]["test_size"]
    if len(images) < n_val + n_test:
        raise RuntimeError(f"only {len(images)} valid GP-180 images, need {n_val + n_test}")
    _write_list(out / "gp180_val.txt", sorted(images[:n_val]))
    _write_list(out / "gp180_test.txt", sorted(images[n_val:n_val + n_test]))
    _write_list(out / "gp180_spare.txt", sorted(images[n_val + n_test:]))

    # --- open-set protocol: 20 % of the gallery products are removed and become "unknown"
    gallery = sorted(data.list_gallery(path_of(cfg, "grocery_root"), cfg["gallery"]["category"],
                                       cfg["gallery"]["exclude_dir_regex"]))
    n_unknown = round(cfg["gallery"]["open_set_fraction"] * len(gallery))
    unknown = sorted(random.Random(f"{seed}:open-set").sample(gallery, n_unknown))
    _write_list(out / "gallery_products.txt", gallery)
    _write_list(out / "gallery_unknown.txt", unknown)

    # --- SKU-110K: seeded subset of the official test split
    if sku110k_root is not None:
        official = sku110k_official_test_images(sku110k_root)
        subset = sorted(random.Random(f"{seed}:sku110k").sample(official, cfg["sku110k"]["test_subset_size"]))
        _write_list(out / "sku110k_test_subset.txt", subset)

    return write_hashes(cfg)


def write_hashes(cfg: dict) -> dict:
    out = path_of(cfg, "splits_dir")
    hashes = {name: sha256_of_file(out / name) for name in LISTS if (out / name).exists()}
    with open(out / "SHA256SUMS.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(f"{digest}  {name}\n" for name, digest in hashes.items()))
    return hashes


def verify_splits(cfg: dict) -> dict:
    """Check every committed list against ``SHA256SUMS.txt``; raise if anything changed."""
    out = path_of(cfg, "splits_dir")
    expected = {}
    with open(out / "SHA256SUMS.txt", "r", encoding="utf-8") as f:
        for line in f:
            digest, name = line.split()
            expected[name] = digest
    for name, digest in expected.items():
        actual = sha256_of_file(out / name)
        if actual != digest:
            raise RuntimeError(f"split file {name} does not match its committed SHA-256 hash")
    return expected


def load_split(cfg: dict, name: str) -> list[str]:
    """``load_split(cfg, "gp180_test")`` -> list of entries of ``splits/gp180_test.txt``."""
    return data.read_list(path_of(cfg, "splits_dir") / f"{name}.txt")


def verify_data(cfg: dict) -> dict:
    """Check that the data on disk matches the committed protocol; raise with a clear message if not.

    * the gallery found on disk is exactly ``splits/gallery_products.txt`` (3,286 Food products),
    * the held-out products are part of the gallery,
    * every validation / test image has a prepared, valid record (run ``prepare`` first).
    """
    gallery = sorted(data.list_gallery(path_of(cfg, "grocery_root"), cfg["gallery"]["category"],
                                       cfg["gallery"]["exclude_dir_regex"]))
    committed = load_split(cfg, "gallery_products")
    if gallery != committed:
        missing, extra = sorted(set(committed) - set(gallery)), sorted(set(gallery) - set(committed))
        raise RuntimeError(f"gallery on disk ({len(gallery)} products) differs from splits/gallery_products.txt "
                           f"({len(committed)}): missing {missing[:5]}, unexpected {extra[:5]}. "
                           "Check paths.grocery_root and that the archive was extracted completely.")
    unknown = set(load_split(cfg, "gallery_unknown"))
    if not unknown <= set(gallery):
        raise RuntimeError("splits/gallery_unknown.txt names products that are not in the gallery")
    prepared = path_of(cfg, "prepared_dir")
    counts = {}
    for split in ("gp180_val", "gp180_test"):
        ids = load_split(cfg, split)
        for image_id in ids:
            record_file = prepared / f"{image_id}.json"
            if not record_file.exists():
                raise RuntimeError(f"{record_file} missing - run `python -m shelfaudit prepare` first")
            record = data.load_record(prepared, image_id)
            if not record["valid"]:
                raise RuntimeError(f"{image_id} ({split}) is not valid: {record['issues']}")
            missing_products = {o["sku"] for o in record["objects"]} - set(gallery)
            if missing_products:
                raise RuntimeError(f"{image_id}: products without a gallery image: {sorted(missing_products)[:5]}")
        counts[split] = len(ids)
    return {"gallery_products": len(gallery), "unknown_products": len(unknown), **counts}
