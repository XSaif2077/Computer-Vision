"""F7: outputs of an audit - annotated image, JSON report and CSV report."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .planogram import CORRECT, MISPLACED, MISSING, UNKNOWN

# RGB colours of the annotations
COLOURS = {
    CORRECT: (40, 170, 60),       # green
    MISPLACED: (225, 40, 40),     # red
    UNKNOWN: (245, 150, 20),      # orange
    MISSING: (200, 30, 200),      # magenta (dashed placeholder)
    "extra": (60, 120, 235),      # blue: detected product that the planogram does not list
}


def short_name(sku: str | None) -> str:
    """``Food/Jars-Cans/Sauces/12`` -> ``Sauces/12`` (keeps labels readable on the image)."""
    if not sku:
        return "?"
    return "/".join(sku.split("/")[-2:])


def _label(image, text, x, y, colour, scale, thickness):
    """Text on a filled background, kept inside the image."""
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x = int(max(0, min(x, image.shape[1] - tw - 4)))
    y = int(max(th + 4, min(y, image.shape[0] - baseline - 2)))
    cv2.rectangle(image, (x, y - th - 4), (x + tw + 4, y + baseline), colour, -1)
    cv2.putText(image, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def _dashed_rectangle(image, box, colour, thickness, dash):
    x1, y1, x2, y2 = [int(v) for v in box]
    for (ax, ay), (bx, by) in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        length = max(1, int(np.hypot(bx - ax, by - ay)))
        for start in range(0, length, 2 * dash):
            end = min(length, start + dash)
            p = (int(ax + (bx - ax) * start / length), int(ay + (by - ay) * start / length))
            q = (int(ax + (bx - ax) * end / length), int(ay + (by - ay) * end / length))
            cv2.line(image, p, q, colour, thickness, cv2.LINE_AA)


def missing_slot_boxes(report: dict) -> dict:
    """Estimate where each missing slot should be, from its detected neighbours in the same row.

    Returns ``{(row, position): [x1, y1, x2, y2]}``; slots of rows without any detection are skipped.
    """
    placed = {}
    rows = {}
    for slot in report["slots"]:
        rows.setdefault(slot["row"], []).append(slot)
    for row_slots in rows.values():
        row_slots.sort(key=lambda s: s["position"])
        boxes = [s["box"] for s in row_slots if s["box"]]
        if not boxes:
            continue
        width = float(np.median([b[2] - b[0] for b in boxes]))
        for index, slot in enumerate(row_slots):
            if slot["status"] != MISSING:
                continue
            left = next((s for s in reversed(row_slots[:index]) if s["box"]), None)
            right = next((s for s in row_slots[index + 1:] if s["box"]), None)
            reference = (left or right)["box"]
            if left and right:
                gap_slots = right["position"] - left["position"]            # slots between the two anchors
                step = (right["box"][0] - left["box"][2]) / max(1, gap_slots - 1) if gap_slots > 1 else width
                x1 = left["box"][2] + step * (slot["position"] - left["position"] - 1)
                x2 = x1 + max(step, 0.4 * width)
            elif left:
                x1 = left["box"][2] + width * (slot["position"] - left["position"] - 1)
                x2 = x1 + width
            else:
                x2 = right["box"][0] - width * (right["position"] - slot["position"] - 1)
                x1 = x2 - width
            placed[(slot["row"], slot["position"])] = [x1, reference[1], x2, reference[3]]
    return placed


def draw_report(image_rgb: np.ndarray, report: dict) -> np.ndarray:
    """Return a copy of the shelf photo with every slot and extra detection marked (requirement F7)."""
    canvas = image_rgb.copy()
    scale = max(canvas.shape[:2]) / 1600.0
    thickness = max(2, int(round(4 * scale)))
    font = 0.75 * scale

    for extra in report["extras"]:
        x1, y1, x2, y2 = [int(v) for v in extra["box"]]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), COLOURS["extra"], thickness)
        _label(canvas, f"extra: {short_name(extra['observed'])}", x1, y1 + int(34 * scale), COLOURS["extra"], font,
               max(1, thickness // 2))

    for slot in report["slots"]:
        if slot["status"] == MISSING or not slot["box"]:
            continue
        colour = COLOURS[slot["status"]]
        x1, y1, x2, y2 = [int(v) for v in slot["box"]]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, thickness)
        if slot["status"] == CORRECT:
            text = short_name(slot["expected"])
        elif slot["status"] == MISPLACED:
            text = f"WRONG {short_name(slot['observed'])} (want {short_name(slot['expected'])})"
        else:
            text = f"UNKNOWN (want {short_name(slot['expected'])})"
        _label(canvas, text, x1, y1 + int(34 * scale), colour, font, max(1, thickness // 2))

    for (row, position), box in missing_slot_boxes(report).items():
        expected = next(s["expected"] for s in report["slots"] if s["row"] == row and s["position"] == position)
        _dashed_rectangle(canvas, box, COLOURS[MISSING], thickness, int(24 * scale))
        _label(canvas, f"MISSING {short_name(expected)}", box[0], box[1] + int(34 * scale), COLOURS[MISSING], font,
               max(1, thickness // 2))

    s = report["summary"]
    banner = (f"compliance {s['compliance_pct']:.1f}%   correct {s['correct']}  misplaced {s['misplaced']}  "
              f"missing {s['missing']}  unknown {s['unknown']}  extra {s['extra']}")
    _label(canvas, banner, 8, int(44 * scale), (30, 30, 30), 1.1 * font, max(1, thickness // 2))
    return canvas


def _jsonable(value):
    """Convert numpy types so ``json.dump`` accepts the report."""
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def save_report(report: dict, image_rgb: np.ndarray, out_dir, stem: str = "audit") -> dict:
    """Write ``<stem>_annotated.jpg``, ``<stem>_report.json`` and ``<stem>_report.csv``; returns their paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "image": out_dir / f"{stem}_annotated.jpg",
        "json": out_dir / f"{stem}_report.json",
        "csv": out_dir / f"{stem}_report.csv",
    }
    cv2.imwrite(str(paths["image"]), cv2.cvtColor(draw_report(image_rgb, report), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    with open(paths["json"], "w", encoding="utf-8") as f:
        json.dump(_jsonable(report), f, indent=1)
    with open(paths["csv"], "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row", "position", "expected_sku", "status", "observed_sku", "similarity", "x1", "y1", "x2", "y2"])
        for slot in report["slots"]:
            box = slot["box"] or ["", "", "", ""]
            score = "" if slot["score"] is None else f"{slot['score']:.4f}"
            writer.writerow([slot["row"], slot["position"], slot["expected"], slot["status"], slot["observed"] or "",
                             score, *box])
        for extra in report["extras"]:
            row = "" if extra["row"] is None else extra["row"]
            position = "" if extra["before_position"] is None else extra["before_position"]
            writer.writerow([row, position, "", "extra", extra["observed"] or "", f"{extra['score']:.4f}", *extra["box"]])
        s = report["summary"]
        writer.writerow([])
        writer.writerow(["compliance_pct", s["compliance_pct"], "slots", s["slots"], "correct", s["correct"],
                         "misplaced", s["misplaced"], "missing", s["missing"], "unknown", s["unknown"]])
    return {k: str(v) for k, v in paths.items()}
