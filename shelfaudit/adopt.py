"""Re-use work that was already done in another place (for example a Google Drive folder from Colab).

``python -m shelfaudit adopt --from <folder>`` looks inside ``<folder>`` for

* ``artifacts/index/<method>/``   gallery indexes   -> copied when their product list and backbones
                                                       match this configuration exactly;
* ``artifacts/cache/*``           cached descriptors / classical scores (keys contain a hash of the
                                                       settings, and shapes are checked when loaded);
* ``tuned.yaml`` (or ``configs/tuned.yaml``) + ``results/tuning_validation.json``
                                  validation tuning  -> adopted ONLY if it was made with the same
                                                       detector weights as the local ones.

Nothing that measures the TEST split is adopted: every reported number is recomputed locally.
Existing local files are never overwritten (an existing ``tuned.yaml`` is backed up first).
Everything that was checked is written to ``results/adoption.json``.
"""
from __future__ import annotations

import copy
import json
import shutil
import time
from pathlib import Path

from .config import DEFAULT_CONFIG, _read_yaml, path_of

# allowed difference between the recorded and the re-measured validation recall of one inference
# mode; the numbers move only by floating-point noise between GPUs when the weights are identical
RECALL_TOLERANCE_PP = 0.5
BOXES_TOLERANCE = 0.015
FINGERPRINT_MODES = ("single 640", "single 1280")


def _first(folder: Path, *names: str) -> Path | None:
    for name in names:
        if (folder / name).exists():
            return folder / name
    return None


def adopt_indexes(cfg: dict, source: Path, log=print) -> dict:
    from .evalrec import gallery_products

    found = source / "artifacts" / "index"
    report = {}
    if not found.is_dir():
        return report
    expected = sorted(gallery_products(cfg))
    local_root = path_of(cfg, "index_dir")
    methods = cfg["recognition"]["methods"]
    for directory in sorted(p for p in found.iterdir() if p.is_dir()):
        name, meta_file = directory.name, directory / "meta.json"
        target = local_root / name
        if not meta_file.exists():
            report[name] = "skipped: incomplete (no meta.json)"
        elif target.joinpath("meta.json").exists():
            report[name] = "skipped: a local index already exists"
        elif name not in methods:
            report[name] = "skipped: unknown method"
        else:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            wanted = methods[name].get("backbones")
            if sorted(meta.get("skus", [])) != expected:
                report[name] = f"rejected: {len(meta.get('skus', []))} products, expected the {len(expected)} gallery products"
            elif wanted is not None and list(meta.get("backbones", [])) != list(wanted):
                report[name] = f"rejected: backbones {meta.get('backbones')} differ from {wanted}"
            else:
                shutil.copytree(directory, target)
                report[name] = f"adopted ({len(expected)} products)"
        log(f"  index {name}: {report[name]}")
    return report


def adopt_cache(cfg: dict, source: Path, log=print) -> dict:
    found = source / "artifacts" / "cache"
    if not found.is_dir():
        return {}
    local = path_of(cfg, "index_dir").parent / "cache"
    local.mkdir(parents=True, exist_ok=True)
    copied = skipped = 0
    for f in sorted(found.iterdir()):
        if f.is_file() and f.suffix in (".npy", ".npz") and not f.name.endswith(".tmp"):
            if (local / f.name).exists():
                skipped += 1
            else:
                shutil.copy2(f, local / f.name)
                copied += 1
    log(f"  cache: {copied} files copied, {skipped} already present")
    return {"copied": copied, "already_present": skipped}


def _fingerprint(cfg: dict, recorded: dict, log=print) -> dict:
    """Re-measure the validation recall of some inference modes and compare with the recorded values."""
    from . import evaldet
    from .detector import ProductDetector

    base = copy.deepcopy(cfg)
    device = cfg["detector"]["infer"].get("device")
    base["detector"]["infer"] = copy.deepcopy(_read_yaml(DEFAULT_CONFIG)["detector"]["infer"])
    if device is not None:
        base["detector"]["infer"]["device"] = device
    rows, ok = {}, True
    for label in FINGERPRINT_MODES:
        if label not in recorded:
            continue
        detector = ProductDetector(evaldet.variant(base, **evaldet.INFERENCE_VARIANTS[label]))
        found = evaldet.gp180_detections(base, "gp180_val", detector, conf=0.10)
        measured = evaldet.gp180_recall(base, "gp180_val", found, conf=0.25)
        want = recorded[label]
        same = (abs(measured["recall_pct"] - want["recall_pct"]) <= RECALL_TOLERANCE_PP and
                abs(measured["detections_per_image"] - want["detections_per_image"])
                <= BOXES_TOLERANCE * max(1.0, want["detections_per_image"]))
        rows[label] = {"recorded": want, "measured": {k: measured[k] for k in ("recall_pct", "detections_per_image")},
                       "match": same}
        log(f"  {label}: recorded {want['recall_pct']:.2f} % / {want['detections_per_image']} boxes, "
            f"measured {measured['recall_pct']:.2f} % / {measured['detections_per_image']} boxes -> "
            f"{'match' if same else 'DIFFERENT'}")
        ok = ok and same
    return {"modes": rows, "match": ok and bool(rows)}


def adopt_tuning(cfg: dict, source: Path, log=print) -> dict:
    from .evaluate import has_detector
    from .prepare import sha256_of_file

    tuned = _first(source, "tuned.yaml", "configs/tuned.yaml")
    record_file = _first(source, "results/tuning_validation.json", "tuning_validation.json")
    if not tuned or not record_file:
        return {"status": "not found"}
    record = json.loads(record_file.read_text(encoding="utf-8"))
    if "compliance" not in record or "recognition" not in record:
        return {"status": "rejected: the tuning record is incomplete (tuning was interrupted)"}
    if not has_detector(cfg):
        return {"status": "rejected: no local detector weights to compare with"}
    local_sha = sha256_of_file(path_of(cfg, "detector_weights"))
    if record.get("detector_sha256"):
        same = record["detector_sha256"] == local_sha
        evidence = {"method": "sha256 recorded by tune", "match": same}
    elif "detector_mode" in record:
        log("  the tuning record has no weights hash -> re-measuring validation recall (fingerprint) ...")
        evidence = dict(_fingerprint(cfg, record["detector_mode"]["validation"], log), method="validation-recall fingerprint")
        same = evidence["match"]
    else:
        return {"status": "rejected: tuned without detector weights"}
    if not same:
        return {"status": "rejected: made with DIFFERENT detector weights", "evidence": evidence}

    local_tuned = Path(cfg["_config_path"]).with_name("tuned.yaml")
    if local_tuned.exists():
        backup = local_tuned.with_name(f"tuned.backup_{time.strftime('%Y%m%d_%H%M%S')}.yaml")
        shutil.copy2(local_tuned, backup)
        log(f"  existing tuned.yaml backed up to {backup.name}")
    shutil.copy2(tuned, local_tuned)
    record["detector_sha256"] = local_sha
    record["adopted_from"] = str(record_file)
    results = path_of(cfg, "results_dir")
    results.mkdir(parents=True, exist_ok=True)
    target = results / "tuning_validation.json"
    if target.exists():
        shutil.copy2(target, target.with_name(f"tuning_validation.backup_{time.strftime('%Y%m%d_%H%M%S')}.json"))
    target.write_text(json.dumps(record, indent=1), encoding="utf-8")
    return {"status": "adopted", "evidence": evidence, "source": str(tuned)}


def adopt(cfg: dict, source: str | Path, tuning: bool = True, log=print) -> dict:
    source = Path(source)
    if not source.is_dir():
        raise SystemExit(f"folder not found: {source}")
    log(f"looking for reusable work in {source}")
    report = {"source": str(source), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
              "indexes": adopt_indexes(cfg, source, log), "cache": adopt_cache(cfg, source, log)}
    if tuning:
        report["tuning"] = adopt_tuning(cfg, source, log)
        log(f"  tuning: {report['tuning']['status']}")
    results = path_of(cfg, "results_dir")
    results.mkdir(parents=True, exist_ok=True)
    history = results / "adoption.json"
    previous = json.loads(history.read_text(encoding="utf-8")) if history.exists() else []
    history.write_text(json.dumps(previous + [report], indent=1, default=str), encoding="utf-8")
    return report
