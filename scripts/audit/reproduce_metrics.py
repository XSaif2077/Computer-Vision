"""Independent re-computation of the acceptance metrics A1-A5 (audit, 2026-11-15).

The metric code here is written separately from shelfaudit/metrics.py, evaldet.py, evalrec.py and
openset.py so that it can catch mistakes in them.  The SYSTEM under test (detector weights, gallery
index, cached crop descriptors, the audit pipeline) is loaded from the project as-is.
Nothing in the project or in D:/CV/work/results is written; outputs go to D:/CV/work/audit/reproduction/.

  D:\\CV\\venv\\Scripts\\python.exe D:\\CV\\work\\audit\\scripts\\reproduce_metrics.py a1 a2 a34 inject a5 cache
"""
import csv
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

CV = Path(os.environ.get("CSE437_CV", r"D:\CV"))           # project folder (was E:\CV until 2026-11-24)
REPO = CV / "cse437-p5-shelf-audit"
sys.path.insert(0, str(REPO))
from shelfaudit.config import load_config, path_of  # noqa: E402
from shelfaudit import data  # noqa: E402

OUT = CV / "work" / "audit" / "reproduction"
OUT.mkdir(parents=True, exist_ok=True)
CFG = load_config()
RESULTS = path_of(CFG, "results_dir")


def split(name):
    return data.read_list(REPO / "splits" / f"{name}.txt")


def save(name, obj):
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))
    print(json.dumps({k: v for k, v in obj.items() if not isinstance(v, (list, dict)) or k in ("summary", "check")},
                     indent=1, default=float), flush=True)


# ------------------------------------------------------------------ independent metric helpers
def iou(a, b):
    """a [n,4], b [m,4] -> [n,m]"""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda c: (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter)


def tp_flags(pred, scores, gt, thr=0.5):
    """COCO-style greedy matching (highest score first, best unmatched GT)."""
    flags = np.zeros(len(pred), bool)
    if len(pred) == 0 or len(gt) == 0:
        return flags
    m = iou(pred.astype(np.float64), gt.astype(np.float64))
    used = np.zeros(len(gt), bool)
    for i in np.argsort(-scores, kind="mergesort"):
        cand = np.where(used, -1, m[i])
        j = cand.argmax()
        if cand[j] >= thr:
            flags[i] = used[j] = True
    return flags


def ap_all_point(tp, scores, n_gt):
    order = np.argsort(-scores, kind="mergesort")
    tp = tp[order].astype(float)
    rec = np.cumsum(tp) / n_gt
    prec = np.cumsum(tp) / np.arange(1, len(tp) + 1)
    mrec = np.r_[0, rec, 1]; mpre = np.r_[1, prec, 0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap_vocall = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    grid = np.linspace(0, 1, 101)
    ap_101 = float(np.mean([mpre[np.searchsorted(mrec, r, side="left")] if r <= mrec[-1] else 0 for r in grid]))
    return ap_vocall, ap_101, float(rec[-1]) if len(rec) else 0.0


# ------------------------------------------------------------------ A1
def a1():
    from ultralytics import YOLO
    from PIL import Image
    root = path_of(CFG, "sku110k_root")
    names = split("sku110k_test_subset")
    gt = {}
    with open(root / "annotations" / "annotations_test.csv", encoding="utf-8") as f:
        for name, x1, y1, x2, y2, _c, w, h in csv.reader(f):
            if name in names:
                w, h = float(w), float(h)
                b = [max(0, float(x1)), max(0, float(y1)), min(w, float(x2)), min(h, float(y2))]
                if b[2] - b[0] >= 2 and b[3] - b[1] >= 2:
                    gt.setdefault(name, []).append(b)
    import cv2
    model = YOLO(str(path_of(CFG, "detector_weights")))
    tps, scs, ngt, t0 = {}, {}, {}, time.time()
    pil_unreadable = []
    for k, name in enumerate(names):
        path = root / "images" / name
        try:
            with Image.open(path) as im:
                im.load()
        except Exception as e:                       # the Ultralytics validator skips such files
            pil_unreadable.append(f"{name}: {e}")
        bgr = cv2.imread(str(path))                  # OpenCV decodes truncated JPEGs (missing tail = grey)
        if bgr is None:                              # never let predict(None) fall back to the library's demo images
            from PIL import ImageFile
            ImageFile.LOAD_TRUNCATED_IMAGES = True
            with Image.open(path) as im:
                bgr = np.asarray(im.convert("RGB"))[:, :, ::-1].copy()
            ImageFile.LOAD_TRUNCATED_IMAGES = False
            pil_unreadable.append(f"{name}: cv2.imread failed, decoded with PIL (truncated allowed)")
        r = model.predict(bgr, imgsz=960, conf=0.001, iou=0.6, max_det=1000, device=0, verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy(); s = r.boxes.conf.cpu().numpy()
        g = np.array(gt.get(name, []), dtype=np.float64).reshape(-1, 4)
        tps[name], scs[name], ngt[name] = tp_flags(boxes, s, g), s, len(g)
        if k % 100 == 0:
            print(f"  A1 {k}/{len(names)} {time.time() - t0:.0f}s", flush=True)

    def ap_over(subset):
        return ap_all_point(np.concatenate([tps[n] for n in subset]), np.concatenate([scs[n] for n in subset]),
                            sum(ngt[n] for n in subset))
    bad = {p.split(":")[0] for p in pil_unreadable}
    readable = [n for n in names if n not in bad]
    v599 = ap_over(readable); v600 = ap_over(names)
    reported = json.loads((RESULTS / "detector.json").read_text())["sku110k_test"]
    save("A1", {"subset_list": len(names), "pil_unreadable": pil_unreadable,
                "readable_images": {"images": len(readable), "gt_boxes": sum(ngt[n] for n in readable),
                                    "ap50_all_point": round(v599[0], 4), "ap50_101_point": round(v599[1], 4),
                                    "max_recall": round(v599[2], 4)},
                "all_600_cv2_decoded": {"images": len(names), "gt_boxes": sum(ngt.values()),
                                        "ap50_all_point": round(v600[0], 4), "ap50_101_point": round(v600[1], 4)},
                "reported_ultralytics_map50": reported["map50"], "reported_images_field": reported["images"],
                "settings": "imgsz 960, conf 0.001, NMS IoU 0.6, max_det 1000, GT from annotations_test.csv",
                "seconds": round(time.time() - t0)})


# ------------------------------------------------------------------ A2
def a2():
    from shelfaudit.detector import ProductDetector
    from shelfaudit.features import load_rgb
    det = ProductDetector(CFG)
    conf = float(CFG["detector"]["infer"]["conf"])
    matched = total = 0
    per = {}
    for image_id in split("gp180_test"):
        rec = data.load_record(path_of(CFG, "prepared_dir"), image_id)
        img = load_rgb(path_of(CFG, "grocery_root") / rec["image"])
        boxes, scores = det.detect(img, conf=0.001)
        keep = scores >= conf
        W, H = rec["width"], rec["height"]
        g = np.array([[max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])] for b in (o["box"] for o in rec["objects"])],
                     dtype=np.float64).reshape(-1, 4)
        f = tp_flags(boxes[keep], scores[keep], g, 0.5)
        # also an upper bound: any detection with IoU >= 0.5 (no one-to-one constraint)
        any_cover = int((iou(g, boxes[keep].astype(np.float64)) >= 0.5).any(axis=1).sum()) if keep.any() else 0
        matched += int(f.sum()); total += len(g)
        per[image_id] = {"gt": len(g), "matched": int(f.sum()), "covered_any": any_cover, "detections": int(keep.sum())}
    reported = json.loads((RESULTS / "detector.json").read_text())["gp180_test"]
    save("A2", {"images": len(per), "gt_boxes": total, "matched": matched, "recall_pct": round(100 * matched / total, 2),
                "covered_any_pct": round(100 * sum(p["covered_any"] for p in per.values()) / total, 2),
                "conf": conf, "mode": CFG["detector"]["infer"]["mode"], "scales": CFG["detector"]["infer"].get("scales"),
                "reported_recall_pct": reported["recall_pct"], "reported_matched": reported["matched"],
                "reported_ground_truth": reported["ground_truth"], "per_image": per})


# ------------------------------------------------------------------ A3 / A4
def _fusion_scores():
    from shelfaudit import colour
    idx_dir = path_of(CFG, "index_dir") / "fusion"
    meta = json.loads((idx_dir / "meta.json").read_text())
    with np.load(idx_dir / "index.npz") as z:
        G = {k: z[k] for k in ("vectors", "layout", "hue")}
    qfile = sorted(glob.glob(str(path_of(CFG, "index_dir").parent / "cache" / "query_fusion_[0-9a-f]*_gp180_test.npz")))
    assert len(qfile) == 1, qfile
    with np.load(qfile[0]) as z:
        Q = {k: z[k] for k in ("vectors", "layout", "hue", "backbones", "block_dims")}
    dims = [int(d) for d in Q["block_dims"]]
    assert list(meta["block_dims"]) == dims and [str(b) for b in Q["backbones"]] == meta["backbones"]
    cos = {}
    s = 0
    for name, d in zip(meta["backbones"], dims):
        cos[name] = Q["vectors"][:, s:s + d] @ G["vectors"][:, s:s + d].T
        s += d
    lay = np.concatenate([colour.layout_similarity(Q["layout"][i:i + 64], G["layout"]) for i in range(0, len(Q["layout"]), 64)])
    hue = np.concatenate([colour.hue_similarity(Q["hue"][i:i + 64], G["hue"]) for i in range(0, len(Q["hue"]), 64)])
    return meta["skus"], cos, lay, hue, qfile[0]


def a34():
    skus, cos, lay, hue, qfile = _fusion_scores()
    labels = []
    for image_id in split("gp180_test"):
        rec = data.load_record(path_of(CFG, "prepared_dir"), image_id)
        labels += [o["sku"] for o in rec["objects"] if "duplicate_of" not in o]
    labels = np.array(labels)
    assert len(labels) == cos["dinov2_vits14"].shape[0], (len(labels), cos["dinov2_vits14"].shape)
    m = CFG["recognition"]["methods"]["fusion"]
    rank = cos["dinov2_vits14"] + cos["clip_vitb32"] + m["layout_weight"] * lay + m["hue_weight"] * hue
    col = {s: j for j, s in enumerate(skus)}
    truth = np.array([col[l] for l in labels])
    order = np.argsort(-rank, axis=1)[:, :5]
    top1 = float((order[:, 0] == truth).mean()); top5 = float((order == truth[:, None]).any(1).mean())
    per_method = {}
    for name, sc in {"dinov2": cos["dinov2_vits14"], "clip": cos["clip_vitb32"],
                     "dinov2_clip": cos["dinov2_vits14"] + cos["clip_vitb32"], "fusion": rank}.items():
        o = np.argsort(-sc, axis=1)[:, :5]
        per_method[name] = {"top1_pct": round(100 * float((o[:, 0] == truth).mean()), 2),
                            "top5_pct": round(100 * float((o == truth[:, None]).any(1).mean()), 2)}
    # ---- A4: held-out products removed from the gallery
    os_cfg = m["open_set"]
    w = os_cfg["weights"]
    s_os = w["dinov2_vits14"] * cos["dinov2_vits14"] + w["clip_vitb32"] * cos["clip_vitb32"] + w["layout"] * lay + w["hue"] * hue
    unknown = set(split("gallery_unknown"))
    keep = np.array([s not in unknown for s in skus])
    kept = [s for s in skus if s not in unknown]
    R, S = rank[:, keep], s_os[:, keep]
    anchor = R.argmax(1)
    a = S[np.arange(len(S)), anchor]
    S2 = S.copy(); S2[np.arange(len(S)), anchor] = -np.inf
    o = S2.max(1)
    conf = a + float(os_cfg["margin_weight"]) * (a - o)
    thr = float(CFG["recognition"]["open_set"]["thresholds"]["fusion"])
    is_unk = np.array([l in unknown for l in labels])
    pred = np.array([kept[j] for j in anchor])
    correct = pred == labels
    before = correct[~is_unk].mean(); after = (correct & (conf >= thr))[~is_unk].mean()
    rejected = (conf[is_unk] < thr).mean()
    # upper-bound check: best possible rejection at <= 5 pp drop on TEST (diagnostic only, not a tuned result)
    known_ok = np.sort(conf[~is_unk & correct]); n_known = int((~is_unk).sum())
    allowed = int(np.floor(0.05 * n_known))
    oracle_thr = known_ok[allowed] if allowed < len(known_ok) else np.inf
    oracle_rej = float((conf[is_unk] < oracle_thr).mean())
    rec = json.loads((RESULTS / "recognition.json").read_text())["fusion"]
    save("A3_A4", {"query_cache": qfile, "crops": int(len(labels)), "gallery": len(skus),
                   "A3": {"top1_pct": round(100 * top1, 2), "top5_pct": round(100 * top5, 2),
                          "reported": {"top1_pct": rec["top1_pct"], "top5_pct": rec["top5_pct"]}},
                   "methods_from_same_cache": per_method,
                   "A4": {"gallery_after_removal": int(keep.sum()), "unknown_crops": int(is_unk.sum()),
                          "known_crops": n_known, "threshold": thr, "rule": os_cfg["rule"],
                          "known_top1_before_pct": round(100 * before, 2), "known_top1_after_pct": round(100 * after, 2),
                          "drop_pp": round(100 * (before - after), 2), "unknown_rejected_pct": round(100 * rejected, 2),
                          "reported": rec["open_set"],
                          "diagnostic_only_best_rejection_at_5pp_on_test": round(100 * oracle_rej, 2)}})


def cache():
    """Do the cached test-crop descriptors match freshly computed ones? (30 crops re-embedded)"""
    from shelfaudit.features import Embedder, crop_box, load_rgb
    from shelfaudit.gallery import describe
    _, cos, *_ , qfile = _fusion_scores()
    with np.load(qfile) as z:
        V = z["vectors"]; L = z["layout"]
    crops, idx, k = [], [], 0
    for image_id in split("gp180_test")[:6]:
        rec = data.load_record(path_of(CFG, "prepared_dir"), image_id)
        img = load_rgb(path_of(CFG, "grocery_root") / rec["image"])
        for o in rec["objects"]:
            if len(crops) < 30:
                crops.append(crop_box(img, o["box"])); idx.append(k)
            k += 1
    fcfg = CFG["recognition"]["methods"]["fusion"]
    emb = Embedder(fcfg["backbones"], fcfg["input_size"], fcfg["pad_to_square"], "auto", 32)
    q = describe(emb, crops)
    sims = (q["vectors"] * V[idx]).sum(1) / 2.0           # two unit blocks -> max 2
    save("cache_check", {"crops": len(crops), "min_cosine_cached_vs_fresh": round(float(sims.min()), 6),
                         "max_abs_layout_diff": round(float(np.abs(q["layout"] - L[idx]).max()), 4)})


# ------------------------------------------------------------------ F5 injection truth
def inject():
    from shelfaudit.violations import inject_violations
    catalogue = data.read_list(REPO / "splits" / "gallery_products.txt")
    rates, problems, n, kinds = [], [], 0, {"swap": 0, "insert": 0, "remove": 0}
    for sp in ("gp180_test",):
        for image_id in split(sp):
            orig = data.load_record(path_of(CFG, "prepared_dir"), image_id)["planogram"]["rows"]
            total = sum(len(r) for r in orig)
            for rep in range(int(CFG["violations"]["repeats"])):
                seed = f"{CFG['seed']}:{sp}:{image_id}:{rep}"
                edited, truth = inject_violations({"rows": orig}, seed, CFG["violations"]["rate_range"],
                                                  CFG["violations"]["kinds"], catalogue)
                again, truth2 = inject_violations({"rows": orig}, seed, CFG["violations"]["rate_range"],
                                                  CFG["violations"]["kinds"], catalogue)
                if again != edited or truth2 != truth:
                    problems.append(f"{seed}: not deterministic")
                n += 1
                e = edited["rows"]
                edits_per_row = {}
                v = 0
                for s in truth["slots"]:
                    val = e[s["row"]][s["position"]]
                    if s["kind"] == "unchanged" and val != orig[s["row"]][s["origin"]]:
                        problems.append(f"{seed}: unchanged slot differs")
                    if s["kind"] == "swap":
                        kinds["swap"] += 1; v += 1
                        if val == orig[s["row"]][s["origin"]]:
                            problems.append(f"{seed}: swap slot unchanged")
                        edits_per_row.setdefault(s["row"], set()).add("swap")
                    if s["kind"] == "insert":
                        kinds["insert"] += 1; v += 1
                        row = e[s["row"]]; p = s["position"]
                        nb = {row[p - 1] if p > 0 else None, row[p + 1] if p + 1 < len(row) else None}
                        if val in nb:
                            problems.append(f"{seed}: inserted SKU equals a neighbour")
                        edits_per_row.setdefault(s["row"], set()).add("insert")
                for r in truth["removed"]:
                    kinds["remove"] += 1; v += 1
                    edits_per_row.setdefault(r["row"], set()).add("remove")
                    if len(e[r["row"]]) != len(orig[r["row"]]) - 1:
                        problems.append(f"{seed}: removal length mismatch")
                if any(len(k) > 1 for k in edits_per_row.values()):
                    problems.append(f"{seed}: >1 edit kind in a row")
                if v != truth["violations"]:
                    problems.append(f"{seed}: violation count {v} != {truth['violations']}")
                rates.append(v / total)
    r = np.array(rates)
    save("F5_injection", {"injected_planograms": n, "violated_slots": kinds, "problems": problems[:20],
                          "n_problems": len(problems),
                          "rate_mean_pct": round(100 * r.mean(), 2), "rate_min_pct": round(100 * r.min(), 2),
                          "rate_max_pct": round(100 * r.max(), 2),
                          "within_10_20_pct": round(100 * float(((r >= 0.0999) & (r <= 0.2001)).mean()), 1),
                          "below_10": int((r < 0.0999).sum()), "above_20": int((r > 0.2001).sum()),
                          "rate_histogram": {f"{lo:.2f}-{lo + 0.05:.2f}": int(((r >= lo) & (r < lo + 0.05)).sum())
                                             for lo in np.arange(0, 0.5, 0.05)}})


# ------------------------------------------------------------------ A5 re-run (fresh process, same code path)
def a5():
    from shelfaudit import evalcomp, evaldet
    from shelfaudit.detector import ProductDetector
    from shelfaudit.evalrec import ready_recognizer
    from shelfaudit.pipeline import ShelfAuditor
    rec = ready_recognizer(CFG, CFG["recognition"]["method"])
    auditor = ShelfAuditor(CFG, rec)
    dets = evaldet.gp180_detections(CFG, "gp180_test", ProductDetector(CFG), conf=0.001)
    conf = float(CFG["detector"]["infer"]["conf"])
    operating = {i: (b[s >= conf], s[s >= conf]) for i, (b, s) in dets.items()}
    obs = evalcomp.observe_split(CFG, auditor, "gp180_test", "detector", operating)
    m = evalcomp.compliance_metrics(CFG, auditor, obs, "gp180_test", rec.skus)
    reported = json.loads((RESULTS / "compliance.json").read_text())["full_pipeline"]
    keys = ("violations_injected", "violations_detected_pct", "unchanged_slots", "false_alarm_pct", "mean_violation_rate_pct")
    save("A5", {"rerun": {k: m[k] for k in keys}, "by_kind": m["by_kind"], "reported": {k: reported[k] for k in keys},
                "identical": all(m[k] == reported[k] for k in keys)})


if __name__ == "__main__":
    parts = sys.argv[1:] or ["inject", "a34", "cache", "a2", "a5", "a1"]
    for p in parts:
        print(f"==== {p}", flush=True)
        globals()[p]()
