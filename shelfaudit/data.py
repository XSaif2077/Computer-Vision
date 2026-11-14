"""Dataset access: the Grocery Products gallery and the GP-180 boxes / planograms.

Naming used everywhere in this project
--------------------------------------
* **SKU id** (``sku``): path of the studio reference image relative to
  ``Training/`` without the file extension, e.g. ``Food/Tea/44``.
* **image id**: ``s<store>_<number>``, e.g. ``s2_10`` is
  ``Testing/store2/images/10.jpg``.
* **box**: ``[x1, y1, x2, y2]`` in pixels of the original shelf photo.
* **planogram**: ``{"rows": [[sku, sku, ...], ...]}`` - shelf rows from top to
  bottom, each row from left to right.  This simple form is what the audit
  pipeline consumes and what a person can edit by hand.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

IMAGE_EXTS = (".jpg", ".jpeg", ".png")
DIRECTIONS = ("n", "s", "e", "w", "ne", "nw", "se", "sw")


# --------------------------------------------------------------------------- ids and paths
def sku_from_path(path: str) -> str:
    """``X:/.../Training//Food/Rice/17.jpg`` -> ``Food/Rice/17`` (also accepts ``Food/Rice/17.jpg``)."""
    p = str(path).replace("\\", "/")
    if "Training/" in p:
        p = p.split("Training/", 1)[1]
    p = p.lstrip("/")
    return os.path.splitext(p)[0]


def shelf_image_relpath(image_id: str) -> str:
    """``s2_10`` -> ``Testing/store2/images/10.jpg``."""
    m = re.fullmatch(r"s(\d+)_(\d+)", image_id)
    if not m:
        raise ValueError(f"not a GP-180 image id: {image_id!r}")
    return f"Testing/store{m.group(1)}/images/{m.group(2)}.jpg"


def list_gallery(grocery_root, category: str = "Food", exclude_dir_regex: str = r"^originals?$") -> dict[str, Path]:
    """Return ``{sku: image_path}`` for every studio reference image of one category.

    Sub-folders matching ``exclude_dir_regex`` are skipped: in this dataset the
    ``original(s)`` folders hold uncropped copies of the same products, so
    including them would give some products two gallery images.
    """
    training = Path(grocery_root) / "Training"
    skip = re.compile(exclude_dir_regex, re.IGNORECASE)
    gallery: dict[str, Path] = {}
    for dirpath, dirnames, filenames in os.walk(training / category):
        dirnames[:] = sorted(d for d in dirnames if not skip.match(d))
        for name in sorted(filenames):
            if name.lower().endswith(IMAGE_EXTS):
                full = Path(dirpath) / name
                gallery[sku_from_path(full.relative_to(training).as_posix())] = full
    return dict(sorted(gallery.items()))


# --------------------------------------------------------------------------- GP-180 boxes
# Raw annotation row:  <reference image path>,[x, y],[x, y],[x, y],[x, y],
_CORNER_ROW = re.compile(
    r"^(?P<ref>.+?),\s*\[(-?\d+),\s*(-?\d+)\],\s*\[(-?\d+),\s*(-?\d+)\],"
    r"\s*\[(-?\d+),\s*(-?\d+)\],\s*\[(-?\d+),\s*(-?\d+)\],?\s*$"
)
# Published annotation row:  <reference image>, x1, y1, x2, y2
_PLAIN_ROW = re.compile(r"^(?P<ref>.+?),\s*(-?\d+),\s*(-?\d+),\s*(-?\d+),\s*(-?\d+)\s*,?\s*$")


def read_boxes(csv_path) -> list[dict]:
    """Read the instance annotations of one shelf image -> ``[{"sku": ..., "box": [x1, y1, x2, y2]}, ...]``."""
    objects = []
    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            m = _CORNER_ROW.match(line) or _PLAIN_ROW.match(line)
            if not m:
                raise ValueError(f"{csv_path}:{line_no}: cannot parse annotation row: {line[:80]!r}")
            numbers = [int(v) for v in m.groups()[1:]]
            xs, ys = numbers[0::2], numbers[1::2]
            objects.append({"sku": sku_from_path(m.group("ref")), "box": [min(xs), min(ys), max(xs), max(ys)]})
    return objects


# --------------------------------------------------------------------------- GP-180 planograms
def read_planogram_graph(json_path) -> list[dict]:
    """Read a Tonioni planogram -> list of nodes ``{"sku": ..., "n": i, "s": i, "e": i, "w": i, ...}``.

    The planogram is a graph: every node is one product facing and stores the
    index of its neighbour in each of 8 directions (-1 = no neighbour).  The
    raw files use Italian keys (``oggetti`` / ``grafo``), the published ones
    English keys (``objects`` / ``graph``); both are accepted.
    """
    with open(json_path, "r", encoding="utf-8", errors="replace") as f:
        data = json.load(f)
    objects = data["oggetti"] if "oggetti" in data else data["objects"]
    graph = data["grafo"] if "grafo" in data else data["graph"]
    skus = [sku_from_path(o["img_path"]) for o in objects]
    nodes = []
    for entry in graph:
        node = {"sku": skus[entry["ogg"]]}
        for d in DIRECTIONS:
            node[d] = int(entry.get(d, -1))
        nodes.append(node)
    return nodes


def graph_rows(nodes: list[dict]) -> list[list[int]]:
    """Split the planogram graph into rows: chains of nodes linked east/west.

    A row starts at a node without a western neighbour and follows the ``e``
    links.  Broken links (out of range, self-loops, cycles) are treated as
    "no neighbour" so every node ends up in exactly one row.
    """
    n = len(nodes)

    def neighbour(i: int, direction: str) -> int:
        j = nodes[i].get(direction, -1)
        return j if (0 <= j < n and j != i) else -1

    starts = [i for i in range(n) if neighbour(i, "w") == -1]
    leftovers = [i for i in range(n) if i not in starts]
    visited = [False] * n
    rows = []
    for start in starts + leftovers:
        row, i = [], start
        while i != -1 and not visited[i]:
            visited[i] = True
            row.append(i)
            i = neighbour(i, "e")
        if row:
            rows.append(row)
    return rows


def order_rows_top_to_bottom(rows: list[list[int]], boxes: list[list[float]]) -> list[list[int]]:
    """Sort rows by the mean vertical centre of their boxes (node ``i`` is annotation ``i``)."""

    def mean_y(row):
        return sum((boxes[i][1] + boxes[i][3]) / 2 for i in row) / len(row)

    return sorted(rows, key=mean_y)


# --------------------------------------------------------------------------- prepared records
def load_record(prepared_dir, image_id: str) -> dict:
    """Load one prepared GP-180 record (written by ``shelfaudit prepare``)."""
    with open(Path(prepared_dir) / f"{image_id}.json", "r", encoding="utf-8") as f:
        return json.load(f)


def load_planogram(path) -> dict:
    """Load a planogram JSON file: either ``{"rows": [...]}`` or a prepared record containing one."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "rows" not in data and "planogram" in data:
        data = data["planogram"]
    validate_planogram(data)
    return data


def validate_planogram(planogram: dict) -> None:
    """Raise ``ValueError`` with a readable message if the planogram is malformed (used by the demo)."""
    if not isinstance(planogram, dict) or "rows" not in planogram:
        raise ValueError('a planogram must be a JSON object with a "rows" list')
    rows = planogram["rows"]
    if not isinstance(rows, list) or not rows:
        raise ValueError('"rows" must be a non-empty list of rows')
    for r, row in enumerate(rows):
        if not isinstance(row, list) or not row:
            raise ValueError(f"row {r} must be a non-empty list of SKU ids")
        for sku in row:
            if not isinstance(sku, str) or not sku:
                raise ValueError(f"row {r}: every slot must be a SKU id string, got {sku!r}")


def read_list(path) -> list[str]:
    """Read a split file: one entry per line, ``#`` comments and blank lines ignored."""
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


def clip_box(box, width: int, height: int) -> list[float]:
    """Clip a box to the image (some GP-180 boxes extend past the border)."""
    x1, y1, x2, y2 = box
    return [max(0.0, float(x1)), max(0.0, float(y1)), min(float(width), float(x2)), min(float(height), float(y2))]
