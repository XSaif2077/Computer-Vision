"""Audit: the 51 gallery images that are on disk but not in the official TrainingFiles.txt (Food).
Are they referenced by GP-180 annotations / test crops? Are they in the open-set unknown list?
Read-only.  D:\\CV\\venv\\Scripts\\python.exe -I D:\\CV\\work\\audit\\scripts\\gallery_extras.py
"""
import json
import os
import sys
from pathlib import Path

from PIL import Image

CV = Path(os.environ.get("CSE437_CV", r"D:\CV"))           # project folder (was E:\CV until 2026-11-24)
sys.path.insert(0, str(CV / "cse437-p5-shelf-audit"))
from shelfaudit import data  # noqa: E402

ROOT = CV / "Grocery_products"
REPO = CV / "cse437-p5-shelf-audit"
PREP = REPO / "data" / "prepared"
lines = [l.strip().replace("\\", "/") for l in open(ROOT / "TrainingFiles.txt", encoding="utf-8", errors="replace") if l.strip()]
official = {data.sku_from_path(l) for l in lines if l.split("Training/")[-1].lstrip("/").startswith("Food/")}
gallery = data.list_gallery(ROOT, "Food", r"^originals?$")
extra = sorted(set(gallery) - official)
unknown = set(data.read_list(REPO / "splits" / "gallery_unknown.txt"))

def annotated(split):
    skus = {}
    for i in data.read_list(REPO / "splits" / f"{split}.txt"):
        r = data.load_record(PREP, i)
        for o in r["objects"]:
            skus.setdefault(o["sku"], []).append(i)
    return skus

out = {"official_food": len(official), "gallery": len(gallery), "extra": len(extra)}
for split in ("gp180_val", "gp180_test", "gp180_all"):
    a = annotated(split)
    hit = {s: a[s] for s in extra if s in a}
    out[f"{split}: annotated products"] = len(a)
    out[f"{split}: annotated products that are EXTRA (not in TrainingFiles.txt)"] = len(hit)
    out[f"{split}: crops of extra products"] = sum(len(v) for v in hit.values())
    out[f"{split}: extra products used"] = {s: sorted(set(v)) for s, v in hit.items()}
out["extra in unknown list"] = len(set(extra) & unknown)
out["unknown list size"] = len(unknown)
out["20% of 3286"] = round(0.2 * 3286)
out["20% of 3235"] = round(0.2 * 3235)
# image sizes: do extras look like studio images like the others?
sizes = {s: Image.open(gallery[s]).size for s in extra[:10]}
out["extra sizes (first 10)"] = sizes
out["official sizes (first 5)"] = {s: Image.open(gallery[s]).size for s in sorted(official)[:5]}
json.dump(out, sys.stdout, indent=1)
