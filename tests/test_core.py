"""Unit tests of the parts that contain our own logic (no dataset, no model needed).

Run with:  python -m pytest -q
"""
import random

import numpy as np

from shelfaudit import data, planogram, rows, violations
from shelfaudit.detector import merge_boxes, tile_windows


# ----------------------------------------------------------------------------- helpers
def perfect_observer(plan):
    """Observations of a shelf that looks exactly like ``plan`` (one box per slot, on a grid)."""
    observations = []
    for r, row in enumerate(plan["rows"]):
        for p, sku in enumerate(row):
            observations.append({"box": [100 * p, 300 * r, 100 * p + 90, 300 * r + 200], "sku": sku,
                                 "known": True, "score": 1.0})
    return observations


def audit(plan, observations, tolerance=0.5, method="chain"):
    observed_rows = rows.group_rows([o["box"] for o in observations], method, tolerance)
    return planogram.audit_planogram(plan, observations, observed_rows,
                                     lambda sku, k: observations[k]["known"] and observations[k]["sku"] == sku)


# ----------------------------------------------------------------------------- data parsing
def test_sku_from_path():
    assert data.sku_from_path("X:/Grocery stores/Grocery_products/Training//Food/Rice/17.jpg") == "Food/Rice/17"
    assert data.sku_from_path("Food/Tea/67.JPG") == "Food/Tea/67"
    assert data.shelf_image_relpath("s2_10") == "Testing/store2/images/10.jpg"


def test_graph_rows_handles_broken_links():
    nodes = [{"sku": "a", "e": 1, "w": -1}, {"sku": "b", "e": -1, "w": 0},
             {"sku": "c", "e": 2, "w": 2}]                      # node 2 points at itself
    assert data.graph_rows(nodes) == [[0, 1], [2]]


# ----------------------------------------------------------------------------- alignment
def test_identical_shelf_is_fully_compliant():
    plan = {"rows": [["A", "A", "B"], ["C", "D"]]}
    report = audit(plan, perfect_observer(plan))
    assert report["summary"]["compliance_pct"] == 100.0 and not report["extras"]


def test_missing_product_is_reported_as_missing():
    plan = {"rows": [["A", "B", "C", "D"]]}
    observations = [o for o in perfect_observer(plan) if o["sku"] != "B"]
    statuses = [s["status"] for s in audit(plan, observations)["slots"]]
    assert statuses == ["correct", "missing", "correct", "correct"]


def test_wrong_and_unknown_products():
    plan = {"rows": [["A", "B", "C"]]}
    observations = perfect_observer(plan)
    observations[1]["sku"] = "Z"                               # a different known product stands there
    observations[2]["known"] = False                           # rejected by the open-set test
    statuses = [s["status"] for s in audit(plan, observations)["slots"]]
    assert statuses == ["correct", "misplaced", "unknown"]


def test_extra_product_does_not_shift_the_row():
    plan = {"rows": [["A", "B"]]}
    observations = perfect_observer({"rows": [["A", "X", "B"]]})
    report = audit(plan, observations)
    assert [s["status"] for s in report["slots"]] == ["correct", "correct"]
    assert len(report["extras"]) == 1 and report["extras"][0]["before_position"] == 1


def test_swapped_neighbours_are_both_misplaced():
    plan = {"rows": [["A", "B", "C", "D"]]}
    observations = perfect_observer({"rows": [["A", "C", "B", "D"]]})
    assert [s["status"] for s in audit(plan, observations)["slots"]] == ["correct", "misplaced", "misplaced", "correct"]


def test_missing_whole_row():
    plan = {"rows": [["A", "B"], ["C", "D"], ["E", "F"]]}
    observations = [o for o in perfect_observer(plan) if o["sku"] not in ("C", "D")]
    report = audit(plan, observations)
    assert [s["status"] for s in report["slots"]] == ["correct", "correct", "missing", "missing", "correct", "correct"]


# ----------------------------------------------------------------------------- row grouping
def test_rows_survive_a_slanted_photo():
    """Rotate a 3 x 8 grid of boxes by 12 degrees: chaining still finds 3 rows, naive clustering does not."""
    angle = np.deg2rad(12)
    boxes = []
    for r in range(3):
        for c in range(8):
            cx, cy = 150 + 300 * c, 200 + 420 * r
            x = cx * np.cos(angle) - cy * np.sin(angle)
            y = cx * np.sin(angle) + cy * np.cos(angle)
            boxes.append([x - 120, y - 180, x + 120, y + 180])
    chained = rows.group_rows(boxes, "chain", 0.5)
    assert [len(row) for row in chained] == [8, 8, 8]
    assert all(row == sorted(row) for row in chained)          # left-to-right order inside each row
    assert [len(row) for row in rows.group_rows(boxes, "ycluster", 0.5)] != [8, 8, 8]


def test_stacked_small_boxes_form_two_rows():
    """A small box whose centre is level with its tall neighbours joins their row; the one below it does not."""
    tall = [[0, 0, 100, 300], [110, 0, 210, 300]]
    small = [[220, 80, 300, 200], [220, 205, 300, 300]]        # two small boxes stacked next to the tall ones
    grouped = rows.group_rows(tall + small, "chain", 0.5)
    assert grouped == [[0, 1, 2], [3]]


# ----------------------------------------------------------------------------- violation injection
def test_injection_is_seeded_and_consistent():
    plan = {"rows": [["A", "A", "B", "B", "C", "D"], ["E", "F", "F", "G", "H"], ["I", "J", "K"]]}
    edited_1, truth_1 = violations.inject_violations(plan, seed="demo")
    edited_2, truth_2 = violations.inject_violations(plan, seed="demo")
    assert edited_1 == edited_2 and truth_1 == truth_2         # same seed -> same edit
    assert sum(len(r) for r in edited_1["rows"]) == len(truth_1["slots"])
    for slot in truth_1["slots"]:                              # unchanged slots really are unchanged
        if slot["kind"] == "unchanged":
            assert edited_1["rows"][slot["row"]][slot["position"]] == plan["rows"][slot["row"]][slot["origin"]]
    assert 1 <= truth_1["violations"] <= 3                     # 10-20 % of 14 slots, one edit per row


def test_perfect_observer_detects_every_injected_violation():
    """With perfect detection and recognition the audit must find 100 % of the edits and raise no false alarm."""
    rng = random.Random(0)
    skus = [f"P{i}" for i in range(12)]
    for trial in range(2000):
        plan = {"rows": [[rng.choice(skus) for _ in range(rng.randint(2, 9))] for _ in range(rng.randint(1, 5))]}
        observations = perfect_observer(plan)
        baseline = audit(plan, observations)
        assert baseline["summary"]["compliance_pct"] == 100.0
        edited, truth = violations.inject_violations(plan, seed=f"t{trial}", catalogue=skus + ["Q1", "Q2"])
        score = violations.score_injection(truth, audit(edited, observations), baseline)
        assert score["injected"] >= 1
        assert score["detected"] == score["injected"], (plan, edited, truth)
        assert score["false_alarms"] == 0, (plan, edited, truth)


# ----------------------------------------------------------------------------- detector helpers
def test_merge_boxes_removes_duplicates_and_fragments():
    boxes = np.float32([[0, 0, 100, 100], [2, 2, 102, 102], [10, 10, 50, 50], [300, 300, 400, 400]])
    scores = np.float32([0.9, 0.8, 0.7, 0.6])
    kept, _ = merge_boxes(boxes, scores, nms_iou=0.5, containment=0.8)
    assert kept.tolist() == [[0, 0, 100, 100], [300, 300, 400, 400]]


def test_tiles_cover_the_image():
    windows = tile_windows(3264, 2448, [2, 2], 0.25)
    assert len(windows) == 4
    assert min(w[0] for w in windows) == 0 and max(w[2] for w in windows) == 3264
    assert min(w[1] for w in windows) == 0 and max(w[3] for w in windows) == 2448
