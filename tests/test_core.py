"""Unit tests of the parts that contain our own logic (no dataset, no model needed).

Run with:  python -m pytest -q
"""
import math
import random
from pathlib import Path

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
    assert truth_1["violations"] == 2                          # 10-20 % of 14 slots = 1.4-2.8 -> exactly 2


def test_injection_rate_stays_in_range():
    """F5: the actual violated fraction is 10-20 % whenever a whole number of slots allows it."""
    rng = random.Random(1)
    skus = [f"P{i}" for i in range(12)]
    for trial in range(2000):
        plan = {"rows": [[rng.choice(skus) for _ in range(rng.randint(3, 9))] for _ in range(rng.randint(2, 6))]}
        total = sum(len(r) for r in plan["rows"])
        _, truth = violations.inject_violations(plan, seed=f"r{trial}", catalogue=skus + ["Q1", "Q2"])
        if math.ceil(0.10 * total - 1e-9) <= math.floor(0.20 * total + 1e-9):
            assert 0.10 - 1e-9 <= truth["violations"] / total <= 0.20 + 1e-9, (plan, truth)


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


# ----------------------------------------------------------------------------- metrics
def test_average_precision_perfect_and_half():
    from shelfaudit.metrics import average_precision, match_detections

    gt = np.float32([[0, 0, 10, 10], [20, 20, 30, 30]])
    tp, _ = match_detections(gt + 1, [0.9, 0.8], gt, 0.5)                 # both found
    assert tp.all() and average_precision(tp, [0.9, 0.8], 2) > 0.99      # 101-point interpolation tops out at 0.995
    tp, _ = match_detections(np.float32([[0, 0, 10, 10], [100, 100, 110, 110]]), [0.9, 0.8], gt, 0.5)
    assert tp.tolist() == [True, False]
    assert 0.60 < average_precision(tp, [0.9, 0.8], 2) < 0.65             # one of two found (interpolated curve)


def test_one_ground_truth_box_is_matched_only_once():
    from shelfaudit.metrics import match_detections

    gt = np.float32([[0, 0, 10, 10]])
    tp, _ = match_detections(np.float32([[0, 0, 10, 10], [1, 1, 11, 11]]), [0.9, 0.8], gt, 0.5)
    assert tp.tolist() == [True, False]                                   # the duplicate is a false positive


# ----------------------------------------------------------------------------- colour verification
def _flat(colour_rgb, size=(60, 40)):
    return np.full((size[1], size[0], 3), colour_rgb, dtype=np.uint8)


def test_colour_descriptors_separate_colour_variants():
    from shelfaudit import colour

    blue, pink, dark_blue = _flat((40, 80, 200)), _flat((230, 90, 160)), _flat((30, 60, 150))
    layout = [colour.colour_layout(im)[None] for im in (blue, pink, dark_blue)]
    hue = [colour.hue_histogram(im)[None] for im in (blue, pink, dark_blue)]
    # a darker photo of the blue box is closer to the blue box than the pink variant is
    assert colour.layout_similarity(layout[0], layout[2]) > colour.layout_similarity(layout[0], layout[1])
    assert colour.hue_similarity(hue[0], hue[0]) > 0.99


# ----------------------------------------------------------------------------- gallery index (F6)
class FakeEmbedder:
    """Stands in for the neural networks: the 'embedding' is the normalised mean colour."""
    backbone_names, block_dims, input_size, pad_to_square = ["fake"], [3], 8, True

    def embed(self, images):
        v = np.float32([im.reshape(-1, 3).mean(axis=0) + 1.0 for im in images])
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def renormalise(self, vectors):
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_add_and_remove_sku_without_retraining(tmp_path):
    import cv2

    from shelfaudit.gallery import GalleryIndex, describe, describe_references

    embedder, no_aug = FakeEmbedder(), {"enabled": False}
    colours = {"red": (220, 30, 30), "green": (30, 200, 40), "blue": (30, 40, 220)}
    paths = {}
    for name, rgb in colours.items():
        paths[name] = tmp_path / f"{name}.png"
        cv2.imwrite(str(paths[name]), cv2.cvtColor(_flat(rgb), cv2.COLOR_RGB2BGR))
    index = GalleryIndex.build(embedder, {k: paths[k] for k in ("red", "green")}, no_aug, seed=1, method="fake")
    query = describe(embedder, [_flat((25, 35, 210))])                    # a blue product
    assert index.skus == ["green", "red"]
    index.add_sku("blue", describe_references(embedder, [("blue", paths["blue"])], no_aug, 1))   # one image, no training
    assert index.skus == ["blue", "green", "red"]
    assert index.skus[int(index.similarities(query).argmax())] == "blue"
    index.save(tmp_path / "idx")
    reloaded = GalleryIndex.load(tmp_path / "idx")
    assert reloaded.skus == index.skus and reloaded.remove_sku("blue") == 1 and reloaded.remove_sku("blue") == 0
    assert reloaded.skus[int(reloaded.similarities(query).argmax())] != "blue"


# ----------------------------------------------------------------------------- remember (batch enrolment)
def test_product_ids_from_photo_names():
    from shelfaudit.enroll import product_ids

    items = product_ids(["a/Parle G.jpg", "b/lux-soap.PNG", "c/notes.txt", "d/tea.jpeg", "e/tea.png"], "My")
    assert [sku for sku, _ in items] == ["My/Parle_G", "My/lux-soap", "My/tea", "My/tea_2"]   # .txt skipped
    assert [sku for sku, _ in product_ids(["x/biscuit.jpg"], "")] == ["biscuit"]


def test_enrol_reports_bad_photos_and_replacements(tmp_path):
    import cv2

    from shelfaudit.enroll import enrol, product_ids

    class FakeRecognizer:                                      # stands in for the real one (no networks)
        skus = ["Food/Tea/44"]

        def add_sku(self, sku, path):
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError("unreadable image")
            if sku not in self.skus:
                self.skus.append(sku)
            return 0.01

    for name in ("biscuit.png", "soap.png"):
        cv2.imwrite(str(tmp_path / name), np.zeros((20, 20, 3), np.uint8))
    (tmp_path / "broken.jpg").write_bytes(b"not an image")
    recognizer = FakeRecognizer()
    results = enrol(recognizer, product_ids(sorted(tmp_path.iterdir()), "My/"))
    assert [r["sku"] for r in results] == ["My/biscuit", "My/broken", "My/soap"]
    assert "error" in results[1] and all("error" not in r for r in (results[0], results[2]))
    assert "My/broken" not in recognizer.skus and "My/soap" in recognizer.skus
    again = enrol(recognizer, product_ids([tmp_path / "soap.png"], "My/"))
    assert again[0]["replaced"] is True                         # re-enrolling a product replaces its gallery row


# ----------------------------------------------------------------------------- review (audit history)
def test_audit_history_is_dated_and_reviewable(tmp_path):
    from shelfaudit import history

    plan = {"rows": [["A", "B", "C"], ["D", "E"]]}
    observations = perfect_observer(plan)
    report = audit(plan, observations)
    report["settings"] = {"gallery_products": 5, "open_set_threshold": 1.41}
    image = np.zeros((600, 400, 3), np.uint8)
    first = history.record(tmp_path, report, image, "shelf Monday", "my shelf", 0.5)
    second = history.record(tmp_path, report, image, "shelf Monday", "my shelf", 0.4)   # same second
    assert first["audit_id"] != second["audit_id"]               # never overwrites an earlier audit
    for key in ("image", "json", "csv"):
        assert Path(first["paths"][key]).exists()
    rows = history.load(tmp_path)
    assert len(rows) == 2 and list(rows[0]) == history.COLUMNS and rows[0]["photo"] == "shelf Monday"
    assert float(rows[0]["compliance_pct"]) == 100.0 and rows[0]["timestamp"][:4].isdigit()
    s = history.summarise(rows)
    assert s["audits"] == 2 and s["photos"] == 1 and s["mean_compliance_pct"] == 100.0
    assert list(s["per_day"].values())[0]["audits"] == 2
    assert history.load_audit(rows[1])["summary"]["correct"] == 5
    assert history.load(tmp_path / "nothing_yet") == [] and history.summarise([])["audits"] == 0


# ----------------------------------------------------------------------------- public online demo
def test_public_demo_keeps_every_browser_tab_private(tmp_path):
    import cv2

    from shelfaudit import app
    from shelfaudit.config import load_config
    from shelfaudit.gallery import GalleryIndex
    from shelfaudit.pipeline import ShelfAuditor
    from shelfaudit.recognizer import Recognizer

    paths = {}
    for name, rgb in {"red": (220, 30, 30), "green": (30, 200, 40), "blue": (30, 40, 220)}.items():
        paths[name] = tmp_path / f"{name}.png"
        cv2.imwrite(str(paths[name]), cv2.cvtColor(_flat(rgb), cv2.COLOR_RGB2BGR))
    cfg = load_config(overrides=[f"paths.history_dir={(tmp_path / 'history').as_posix()}",
                                 f"paths.index_dir={(tmp_path / 'index').as_posix()}",
                                 f"paths.grocery_root={(tmp_path / 'no_dataset').as_posix()}",
                                 "demo.public_mode=true", "demo.max_sessions=2"])
    shared = Recognizer(cfg)
    shared.index = GalleryIndex.build(FakeEmbedder(), paths, {"enabled": False}, seed=1, method="fake")
    app.STATE.clear(), app.SESSIONS.clear()
    app.STATE["auditor"] = ShelfAuditor(cfg, recognizer=shared, detector=object())
    try:
        assert not app.has_dataset(cfg) and app._dataset_images(cfg) == []
        assert "removed" in app.remove_skus(cfg, "red", session="tab_a")
        assert app._auditor(cfg, "tab_a").recognizer.skus == ["blue", "green"]       # this tab forgot "red" ...
        assert shared.skus == app._auditor(cfg, "tab_b").recognizer.skus == ["blue", "green", "red"]   # others did not
        assert not (tmp_path / "index").exists()                     # nothing is written back to the stored gallery
        assert "upload a reference photo" in app.add_sku(cfg, "My/tea", None, session="tab_b")   # no dataset photos
        a, b = app.session_history_dir(cfg, "tab_a"), app.session_history_dir(cfg, "tab_b")
        assert a != b and a.parent == b.parent == tmp_path / "history"                # one history per tab
        a.mkdir(parents=True)
        (a / "audit.json").write_text("{}")
        app.end_session(cfg, "tab_a")                                # closing the tab deletes its photos and copy
        assert not a.exists() and "tab_a" not in app.SESSIONS
        for tab in ("t1", "t2", "t3"):
            app.remove_skus(cfg, "green", session=tab)
        assert list(app.SESSIONS) == ["t2", "t3"]                     # at most demo.max_sessions copies are kept
        local = dict(cfg, demo=dict(cfg["demo"], public_mode=False))   # locally: one shared gallery and history
        assert app._own_auditor(local, "t9") is app.STATE["auditor"]
        assert app.session_history_dir(local, "t9") == tmp_path / "history"
        (tmp_path / "no_dataset" / "Testing").mkdir(parents=True)     # a machine that HAS the dataset photos ...
        with_photos = dict(local, paths=dict(local["paths"], prepared_dir=tmp_path.as_posix()))
        assert app.has_dataset(with_photos)                           # ... offers them locally,
        assert not app.has_dataset(dict(with_photos, demo=cfg["demo"]))   # but never in public mode (C14)
    finally:
        app.STATE.clear(), app.SESSIONS.clear()


# ----------------------------------------------------------------------------- open-set rules (F3 / A4)
def test_open_set_rules_and_leave_product_out():
    from shelfaudit import openset

    # 3 crops, 3 products; crop 0 = clear product 0, crop 1 = ambiguous between 1 and 2, crop 2 = clear product 2
    s = np.float32([[0.9, 0.2, 0.1], [0.2, 0.6, 0.58], [0.1, 0.3, 0.8]])
    margin = openset.confidence(s, s, "margin", 1.0)
    assert margin[0] > margin[2] > margin[1]                               # ambiguity lowers confidence
    ratio = openset.confidence(s, s, "ratio")
    assert abs(ratio[1] - (1 - 0.58 / 0.6)) < 1e-6
    stats = (np.float32([0.2, 0.2, 0.2]), np.float32([0.1, 0.1, 0.1]))
    z = openset.confidence(s, s, "znorm", 0.0, stats)
    assert abs(z[0] - (0.9 - 0.2) / 0.1) < 1e-4
    view = openset.lpo_view(s, s, ["a", "b", "c"], ["a", "b", "c"], "margin", 1.0)
    assert view["correct"].all() and len(view["unknown_conf"]) == 3
    assert view["unknown_conf"][0] < view["known_conf"][0] and view["unknown_conf"][2] < view["known_conf"][2]
    # crop 1 resembled products 1 and 2 equally; with product 1 removed only ONE look-alike is left, so the
    # margin grows and the unknown crop looks MORE confident than before - the typical A4 failure (sibling variants)
    assert view["unknown_conf"][1] > view["known_conf"][1]
    threshold = openset.threshold_for_drop(view, max_drop_pp=0.0)          # may not lose any correct crop
    assert (view["known_conf"] >= threshold).all()
    m = openset.metrics(view, threshold)
    assert m["known_top1_drop_pp"] == 0.0 and 0.0 <= m["unknown_rejected_pct"] <= 100.0


def test_injection_confusion_table():
    plan = {"rows": [["A", "B", "C", "D"], ["E", "F", "G"]]}
    observations = perfect_observer(plan)
    baseline = audit(plan, observations)
    edited, truth = violations.inject_violations(plan, seed="confusion")
    score = violations.score_injection(truth, audit(edited, observations), baseline)
    assert sum(score["confusion"].values()) == len(truth["slots"]) + len(truth["removed"])
    assert all(key.split(" -> ")[0] in ("unchanged", "swap", "insert", "remove") for key in score["confusion"])


def test_results_of_other_weights_are_never_mixed(tmp_path):
    import json

    import pytest

    from shelfaudit.config import load_config
    from shelfaudit.evaluate import _check_run_identity, tuning_is_current

    weights = tmp_path / "w.pt"
    weights.write_bytes(b"weights A")
    cfg = load_config(overrides=[f"paths.detector_weights={weights.as_posix()}",
                                 f"paths.results_dir={(tmp_path / 'res').as_posix()}"])
    res = tmp_path / "res"
    res.mkdir()
    _check_run_identity(cfg, res, skip_done=True)              # first run records the identity
    _check_run_identity(cfg, res, skip_done=True)              # same weights: fine
    weights.write_bytes(b"weights B")
    with pytest.raises(SystemExit):
        _check_run_identity(cfg, res, skip_done=True)          # resuming with other weights is refused
    (res / "tuning_validation.json").write_text(json.dumps({"detector_sha256": "0" * 64}))
    assert not tuning_is_current(cfg)                          # tuning of other weights is not current


def test_public_link_comes_from_the_tunnel_log_and_needs_public_mode(tmp_path, capsys):
    from shelfaudit import app
    from shelfaudit.config import load_config

    box = "2026-12-08T18:50:20Z INF |  https://scsi-magical-patients-ensure.trycloudflare.com                |"
    assert app.tunnel_link(box) == "https://scsi-magical-patients-ensure.trycloudflare.com"
    assert app.tunnel_link("2026-12-08T18:50:14Z INF Requesting new quick Tunnel on trycloudflare.com...") is None
    assert app.tunnel_link('ERR failed to request quick Tunnel: Post "https://api.trycloudflare.com/tunnel"') is None
    program = tmp_path / "cloudflared.exe"
    program.write_bytes(b"")
    tunnel = f"demo.tunnel={program.as_posix()}"
    assert app.tunnel_program(load_config(overrides=[tunnel])) is None       # never for the local demo (C14)
    assert app.tunnel_program(load_config(overrides=[tunnel, "demo.public_mode=true"])) == program.as_posix()
    missing = f"demo.tunnel={(tmp_path / 'missing.exe').as_posix()}"
    assert app.tunnel_program(load_config(overrides=[missing, "demo.public_mode=true"])) is None
    assert app.tunnel_program(load_config(overrides=["demo.public_mode=true"])) is None   # default: no link
    printed = capsys.readouterr().out
    assert "needs demo.public_mode=true" in printed and "tunnel program not found" in printed
