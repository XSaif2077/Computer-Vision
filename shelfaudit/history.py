"""REVIEW (teacher's rubric): a dated history of every audit run from the demo or the command line.

Every audit gets its own folder ``<history_dir>/<YYYYmmdd_HHMMSS>_<photo name>/`` with the annotated photo and
the JSON / CSV report, plus one line in ``<history_dir>/audit_history.csv`` - like a daily attendance sheet:
it can be reviewed later, per day, and exported.  ``tune`` and ``evaluate`` never write here.
"""
from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path

LOG_NAME = "audit_history.csv"
COLUMNS = ["timestamp", "audit_id", "photo", "planogram", "slots", "correct", "misplaced", "missing", "unknown",
           "extra", "compliance_pct", "gallery_products", "open_set_threshold", "seconds", "folder"]


def safe_label(text, fallback: str = "photo") -> str:
    """A short, file-system safe label made from a photo or planogram name."""
    label = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "")).strip("._")
    return label[:40] or fallback


def record(history_dir, report: dict, image_rgb, photo: str, planogram: str = "", seconds: float | None = None) -> dict:
    """Keep the evidence of one audit in a new dated folder and append one line to the history log.

    Returns the logged row plus ``paths`` of the saved annotated image, JSON and CSV report.
    """
    from .report import save_report

    history_dir = Path(history_dir)
    now = time.localtime()
    base = f"{time.strftime('%Y%m%d_%H%M%S', now)}_{safe_label(photo)}"
    folder, n = history_dir / base, 1
    while folder.exists():                                   # two audits in the same second
        n += 1
        folder = history_dir / f"{base}_{n}"
    paths = save_report(report, image_rgb, folder, "audit")
    summary, settings = report["summary"], report.get("settings", {})
    row = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S", now), "audit_id": folder.name, "photo": photo or "photo",
           "planogram": planogram or "", "slots": summary["slots"], "correct": summary["correct"],
           "misplaced": summary["misplaced"], "missing": summary["missing"], "unknown": summary["unknown"],
           "extra": summary["extra"], "compliance_pct": summary["compliance_pct"],
           "gallery_products": settings.get("gallery_products", ""),
           "open_set_threshold": settings.get("open_set_threshold", ""),
           "seconds": "" if seconds is None else round(float(seconds), 2), "folder": str(folder)}
    log = history_dir / LOG_NAME
    new_log = not log.exists()
    with open(log, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_log:
            writer.writeheader()
        writer.writerow(row)
    return {**row, "paths": paths}


def load(history_dir) -> list[dict]:
    """All logged audits, oldest first (an empty list when nothing has been audited yet)."""
    log = Path(history_dir) / LOG_NAME
    if not log.exists():
        return []
    with open(log, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def summarise(rows: list[dict]) -> dict:
    """Totals for the review dashboard: number of audits, photos, mean compliance overall and per day."""
    if not rows:
        return {"audits": 0, "photos": 0, "per_day": {}}
    per_day: dict = {}
    for r in rows:
        day = per_day.setdefault(r["timestamp"][:10], {"audits": 0, "compliance": [], "issues": 0})
        day["audits"] += 1
        day["compliance"].append(float(r["compliance_pct"]))
        day["issues"] += int(r["misplaced"]) + int(r["missing"]) + int(r["unknown"])
    compliance = [float(r["compliance_pct"]) for r in rows]
    return {"audits": len(rows), "photos": len({r["photo"] for r in rows}),
            "first": rows[0]["timestamp"], "last": rows[-1]["timestamp"],
            "mean_compliance_pct": round(sum(compliance) / len(compliance), 1),
            "per_day": {d: {"audits": v["audits"], "issues": v["issues"],
                            "mean_compliance_pct": round(sum(v["compliance"]) / len(v["compliance"]), 1)}
                        for d, v in sorted(per_day.items())}}


def load_audit(row: dict) -> dict:
    """The saved JSON report of one logged audit."""
    with open(Path(row["folder"]) / "audit_report.json", "r", encoding="utf-8") as f:
        return json.load(f)
