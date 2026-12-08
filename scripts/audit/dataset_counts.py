"""Audit: count Grocery Products gallery / GP-180 / SKU-110K data on disk vs. the teacher's specification.
Read-only. Run:  D:\\CV\\venv\\Scripts\\python.exe -I D:\\CV\\work\\audit\\scripts\\dataset_counts.py
"""
import collections
import json
import os
import re
import sys
from pathlib import Path

CV = Path(os.environ.get("CSE437_CV", r"D:\CV"))           # project folder (was E:\CV until 2026-11-24)
sys.path.insert(0, str(CV / "cse437-p5-shelf-audit"))
from shelfaudit import data  # noqa: E402

ROOT = CV / "Grocery_products"
REPO = CV / "cse437-p5-shelf-audit"
out = {}

# ---- official training list
lines = [l.strip().replace("\\", "/") for l in open(ROOT / "TrainingFiles.txt", encoding="utf-8", errors="replace") if l.strip()]
out["TrainingFiles.txt lines"] = len(lines)
food_official = [l for l in lines if "Food/" in l.split("Training/")[-1][:6] or l.lstrip("/").startswith("Food/")]
out["TrainingFiles.txt Food entries"] = len(food_official)
out["TrainingFiles sample"] = lines[:3]
official_skus = {data.sku_from_path(l) for l in food_official}

# ---- files on disk under Training/Food
all_food = []
for dp, dn, fn in os.walk(ROOT / "Training" / "Food"):
    for f in fn:
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            all_food.append(Path(dp, f).relative_to(ROOT / "Training").as_posix())
out["image files under Training/Food (all)"] = len(all_food)
dirs = collections.Counter(Path(p).parent.as_posix() for p in all_food)
orig = {d: c for d, c in dirs.items() if re.search(r"/originals?$", d, re.I)}
out["files in original(s) sub-folders"] = sum(orig.values())
out["original(s) folders"] = len(orig)

gallery = data.list_gallery(ROOT, "Food", r"^originals?$")
out["gallery (list_gallery)"] = len(gallery)
gal = set(gallery)
out["gallery SKUs in TrainingFiles.txt Food"] = len(gal & official_skus)
extra = sorted(gal - official_skus)
out["gallery SKUs NOT in TrainingFiles.txt"] = len(extra)
out["extra by folder"] = dict(collections.Counter(s.rsplit("/", 1)[0] for s in extra))
out["extra examples"] = extra[:15]
out["TrainingFiles Food SKUs missing on disk"] = sorted(official_skus - gal)[:15]
out["TrainingFiles Food SKUs missing count"] = len(official_skus - gal)

# per-class counts of gallery
out["gallery per class"] = dict(sorted(collections.Counter(s.rsplit("/", 1)[0] for s in gallery).items()))
idx = ROOT / "Training" / "index.txt"
if idx.exists():
    out["Training/index.txt"] = open(idx, encoding="utf-8", errors="replace").read()[:3000]

# ---- GP-180
bb = sorted(p.stem for p in (ROOT / "bb").glob("*.csv"))
pl = sorted(p.stem for p in (ROOT / "planos").glob("*.json"))
allids = data.read_list(REPO / "splits" / "gp180_all.txt")
out["bb csv"] = len(bb)
out["planos json"] = len(pl)
out["gp180_all.txt"] = len(allids)
out["bb not in gp180_all"] = [b for b in bb if b not in allids][:60]
out["bb not in gp180_all count"] = len([b for b in bb if b not in allids])
out["gp180_all without bb"] = [i for i in allids if i not in bb]
out["gp180_all without planos"] = [i for i in allids if i not in pl]
# do the non-listed bb files have planograms and shelf images?
others = [b for b in bb if b not in allids]
out["non-listed bb with plano"] = sum(b in pl for b in others)
out["non-listed bb with shelf image"] = sum((ROOT / data.shelf_image_relpath(b)).exists() for b in others)
summ = json.load(open(REPO / "data" / "prepared" / "_summary.json", encoding="utf-8"))
out["prepare summary"] = {k: (v if not isinstance(v, list) else len(v)) for k, v in summ.items()}
# shelf images of the Testing folder
out["Testing images"] = sum(1 for _ in (ROOT / "Testing").rglob("*.jpg"))

# gallery source check: every gallery image under Training/Food, none under Testing
out["gallery paths outside Training/Food"] = [str(p) for p in gallery.values() if "Training" not in str(p) or "Food" not in str(p)][:5]
json.dump(out, sys.stdout, indent=1, default=str)
