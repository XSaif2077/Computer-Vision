"""Dataset preparation (requirement C10: "a dataset download/preparation script").

``python -m shelfaudit prepare`` converts the raw GP-180 annotation files into
one small JSON record per shelf image::

    {
      "image_id": "s2_10",
      "image": "Testing/store2/images/10.jpg",
      "width": 3264, "height": 2448,
      "objects": [{"sku": "Food/Tea/49", "box": [x1, y1, x2, y2]}, ...],
      "planogram": {"rows": [["Food/Tea/49", ...], ...]},     # top->bottom, left->right
      "planogram_nodes": [[0, 12, 3, 11], ...],               # same shape; index into "objects"
      "valid": true, "issues": []
    }

Nothing here looks at image content or at any model output, so it cannot leak
test information.  The records are generated files (they are not committed).
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

from PIL import Image

from . import data
from .config import path_of, resolve


def sha256_of_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_planogram_fixes(cfg: dict, fixes_dir: Path) -> dict[str, Path]:
    """Download the corrected planograms named in the brief (pinned URL + SHA-256 check)."""
    fixes_dir.mkdir(parents=True, exist_ok=True)
    result = {}
    for fix in cfg["gp180"].get("planogram_fixes", []):
        target = fixes_dir / f"{fix['id']}.json"
        if not target.exists():
            print(f"  downloading planogram fix {fix['id']} ...")
            with urllib.request.urlopen(fix["url"], timeout=60) as response:
                target.write_bytes(response.read())
        digest = sha256_of_file(target)
        if digest != fix["sha256"]:
            raise RuntimeError(f"planogram fix {fix['id']}: SHA-256 mismatch ({digest}); delete {target} and retry")
        result[fix["id"]] = target
    return result


def box_iou(a, b) -> float:
    """Intersection over union of two ``[x1, y1, x2, y2]`` boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def convert_image(grocery_root: Path, image_id: str, fixes: dict[str, Path]) -> dict:
    """Build the prepared record of one GP-180 shelf image and run consistency checks."""
    issues = []
    rel_image = data.shelf_image_relpath(image_id)
    record = {"image_id": image_id, "image": rel_image, "objects": [], "planogram": None, "planogram_nodes": None}

    image_path = grocery_root / rel_image
    if image_path.exists():
        with Image.open(image_path) as im:
            record["width"], record["height"] = im.size
    else:
        issues.append("shelf image missing")

    box_file = grocery_root / "bb" / f"{image_id}.csv"
    if box_file.exists():
        record["objects"] = data.read_boxes(box_file)
    else:
        issues.append("box annotation missing")
    objects = record["objects"]

    # Two annotations on the very same spot are one physical product annotated twice.
    for i, obj in enumerate(objects):
        for j in range(i):
            if box_iou(obj["box"], objects[j]["box"]) > 0.90:
                obj["duplicate_of"] = j
                break

    plan_file = fixes.get(image_id, grocery_root / "planos" / f"{image_id}.json")
    record["planogram_source"] = "brief-fix" if image_id in fixes else "raw"
    if plan_file.exists() and objects:
        nodes = data.read_planogram_graph(plan_file)
        if len(nodes) != len(objects):
            issues.append(f"planogram has {len(nodes)} slots but {len(objects)} boxes are annotated")
        elif any(node["sku"] != obj["sku"] for node, obj in zip(nodes, objects)):
            issues.append("planogram slot i and annotation i name different products")
        else:
            rows = data.order_rows_top_to_bottom(data.graph_rows(nodes), [o["box"] for o in objects])
            record["planogram_nodes"] = rows
            record["planogram"] = {"rows": [[nodes[i]["sku"] for i in row] for row in rows]}
    elif not plan_file.exists():
        issues.append("planogram missing")

    record["issues"] = issues
    record["valid"] = not issues
    return record


def prepare_gp180(cfg: dict) -> dict:
    """Convert every image of ``splits/gp180_all.txt``; returns (and saves) a summary."""
    grocery_root = path_of(cfg, "grocery_root")
    out_dir = path_of(cfg, "prepared_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (grocery_root / "Training").is_dir():
        raise FileNotFoundError(
            f"Grocery Products not found at {grocery_root}. Set paths.grocery_root in configs/local.yaml "
            "(see README, section 'Data')."
        )
    fixes = fetch_planogram_fixes(cfg, out_dir / "_fixes")
    image_ids = data.read_list(resolve(cfg["gp180"]["all_list"]))

    summary = {"images": len(image_ids), "valid": [], "invalid": {}, "instances": 0, "duplicates": 0, "products": 0}
    products = set()
    for image_id in image_ids:
        record = convert_image(grocery_root, image_id, fixes)
        with open(out_dir / f"{image_id}.json", "w", encoding="utf-8") as f:
            json.dump(record, f, indent=1)
        if record["valid"]:
            summary["valid"].append(image_id)
        else:
            summary["invalid"][image_id] = record["issues"]
        summary["instances"] += len(record["objects"])
        summary["duplicates"] += sum("duplicate_of" in o for o in record["objects"])
        products.update(o["sku"] for o in record["objects"])
    summary["products"] = len(products)

    gallery = data.list_gallery(grocery_root, cfg["gallery"]["category"], cfg["gallery"]["exclude_dir_regex"])
    summary["gallery_products"] = len(gallery)
    summary["products_missing_in_gallery"] = sorted(products - set(gallery))
    with open(out_dir / "_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    return summary
