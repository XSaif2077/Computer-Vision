"""Compliance evaluation with injected violations (A5) and the compliance ablations."""
from __future__ import annotations

import numpy as np

from . import data
from .config import path_of
from .features import load_rgb
from .rows import group_rows
from .splits import load_split
from .violations import inject_violations, score_injection


def observe_split(cfg: dict, auditor, split: str, boxes: str = "detector", detections: dict | None = None) -> dict:
    """Detect + recognise every image of a split once -> ``{image_id: observed}``.

    ``boxes="gt"`` uses the annotated boxes instead of the detector (isolates recognition and
    alignment from detection errors).  ``detections`` may hold precomputed ``(boxes, scores)``.
    """
    observed = {}
    for image_id in load_split(cfg, split):
        record = data.load_record(path_of(cfg, "prepared_dir"), image_id)
        image = load_rgb(path_of(cfg, "grocery_root") / record["image"])
        if boxes == "gt":
            gt = [data.clip_box(o["box"], record["width"], record["height"]) for o in record["objects"]
                  if "duplicate_of" not in o]
            observed[image_id] = auditor.observe(image, gt)
        elif detections is not None:
            observed[image_id] = auditor.observe(image, *detections[image_id])
        else:
            observed[image_id] = auditor.observe(image)
    return observed


def keep_confident(cfg: dict, observed: dict, conf: float) -> dict:
    """Drop detections below ``conf`` and regroup the rows (used to tune the confidence threshold)."""
    keep = [k for k, o in enumerate(observed["observations"]) if o["detection_score"] >= conf]
    observations = [observed["observations"][k] for k in keep]
    rows = group_rows([o["box"] for o in observations], cfg["rows"]["method"], float(cfg["rows"]["center_tolerance"]))
    return {"observations": observations, "scores": observed["scores"][keep], "rows": rows, "timing": observed["timing"]}


def compliance_metrics(cfg: dict, auditor, observed_by_image: dict, split: str, catalogue: list[str]) -> dict:
    """A5: audit the true planograms (baseline) and ``violations.repeats`` injected copies per image."""
    totals = {"injected": 0, "detected": 0, "unchanged": 0, "false_alarms": 0, "exact_type": 0}
    by_kind = {k: {"injected": 0, "detected": 0} for k in ("swap", "insert", "remove")}
    baseline = {"slots": 0, "correct": 0, "misplaced": 0, "missing": 0, "unknown": 0, "extra": 0}
    rates, per_image, confusion = [], {}, {}
    for image_id, observed in observed_by_image.items():
        planogram = data.load_record(path_of(cfg, "prepared_dir"), image_id)["planogram"]
        base_report = auditor.compare(observed, planogram)
        for key in baseline:
            baseline[key] += base_report["summary"][key]
        per_image[image_id] = {"baseline": base_report["summary"]}
        for repeat in range(int(cfg["violations"]["repeats"])):
            seed = f"{cfg['seed']}:{split}:{image_id}:{repeat}"
            edited, truth = inject_violations(planogram, seed, cfg["violations"]["rate_range"],
                                              cfg["violations"]["kinds"], catalogue)
            score = score_injection(truth, auditor.compare(observed, edited), base_report)
            rates.append(truth["rate"])
            for key in totals:
                totals[key] += score[key]
            for kind in by_kind:
                for key in ("injected", "detected"):
                    by_kind[kind][key] += score["by_kind"][kind][key]
            for key, value in score["confusion"].items():
                confusion[key] = confusion.get(key, 0) + value

    def pct(a, b):
        return round(100.0 * a / max(1, b), 2)

    return {
        "split": split, "images": len(observed_by_image), "injections_per_image": int(cfg["violations"]["repeats"]),
        "mean_violation_rate_pct": round(100 * float(np.mean(rates)), 2) if rates else 0.0,
        "violations_injected": totals["injected"], "violations_detected_pct": pct(totals["detected"], totals["injected"]),
        "exact_type_pct": pct(totals["exact_type"], totals["injected"]),
        "unchanged_slots": totals["unchanged"], "false_alarm_pct": pct(totals["false_alarms"], totals["unchanged"]),
        "by_kind": {k: {**v, "detected_pct": pct(v["detected"], v["injected"])} for k, v in by_kind.items()},
        "confusion": dict(sorted(confusion.items())),
        "baseline": {**baseline, "compliance_pct": pct(baseline["correct"], baseline["slots"]),
                     "false_alarm_pct": pct(baseline["slots"] - baseline["correct"], baseline["slots"]),
                     "extras_per_image": round(baseline["extra"] / max(1, len(observed_by_image)), 2)},
        "per_image": per_image,
    }
