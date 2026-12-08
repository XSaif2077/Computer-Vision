"""C11: live demo (Gradio).  Start it with ``scripts/windows/demo.ps1`` (works on a COPY of the gallery) or
``python -m shelfaudit demo``.

The three tabs follow the teacher's Recognize - Remember - Review rubric:

1. *Audit (recognize)*  - load, upload or photograph a shelf, edit its planogram by hand (plain JSON),
   optionally inject seeded violations, run the audit and download the annotated image and the JSON / CSV
   report.  A slider changes the unknown-product threshold for this session only: it starts at the value
   chosen on validation data, and the stored settings and the reported test results are not touched.
2. *Gallery (remember)* - remember several products at once from one photo each, or add / remove single
   products; no classifier is retrained (requirement F6).
3. *History (review)*   - every audit with date and time, totals per day, re-open any past audit, export CSV.

Public online demo (``demo.public_mode: true``; ``START_ONLINE_DEMO.bat`` opens a free Cloudflare link to it with
``demo.tunnel``, and the Hugging Face Space files in ``deploy/hf_space`` use it too): the dataset photos are not
online (licence, C14), so visitors use their own photos; every browser tab gets a private copy of the gallery (made
on its first change) and its own audit history, both forgotten when the tab is closed, and nothing is written back
to the stored gallery.  Locally (the default) nothing of this changes.
"""
from __future__ import annotations

import atexit
import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path

import gradio as gr       # imported here (not inside build) so that the gr.Request type hints below resolve
import numpy as np

from . import data, history
from .config import path_of
from .enroll import enrol, product_ids
from .features import load_rgb
from .pipeline import ShelfAuditor
from .report import save_report
from .splits import load_split
from .violations import inject_violations

STATE: dict = {}          # the loaded models and the shared gallery live here while the demo runs
SESSIONS: OrderedDict = OrderedDict()   # public mode only: browser tab -> its private copy of the gallery
SLOT_HEADERS = ["row", "slot", "expected", "status", "observed", "score"]
HISTORY_HEADERS = ["date & time", "photo", "planogram", "compliance %", "correct", "misplaced", "missing",
                   "unknown", "extra", "threshold", "audit id"]


def public_mode(cfg: dict) -> bool:
    """True for the public online demo (see the module docstring)."""
    return bool(cfg["demo"].get("public_mode", False))


def _auditor(cfg: dict, session: str | None = None) -> ShelfAuditor:
    """The auditor whose gallery this browser tab sees (public mode: its own copy once it changed the gallery)."""
    if "auditor" not in STATE:
        STATE["auditor"] = ShelfAuditor(cfg)
    if session and session in SESSIONS:
        SESSIONS.move_to_end(session)
        return SESSIONS[session]
    return STATE["auditor"]


def _own_auditor(cfg: dict, session: str | None = None) -> ShelfAuditor:
    """The auditor whose gallery this tab may CHANGE (remember / forget products).

    Locally that is the one shared gallery.  In public mode a tab gets a private copy of the gallery on its first
    change (copy-on-write, about 14 MB; the networks and the detector are shared), so a visitor never changes what
    another visitor sees.  At most ``demo.max_sessions`` copies are kept; the least recently used one goes first.
    """
    shared = _auditor(cfg)
    if not (public_mode(cfg) and session):
        return shared
    if session not in SESSIONS:
        while len(SESSIONS) >= max(1, int(cfg["demo"].get("max_sessions", 30))):
            SESSIONS.popitem(last=False)
        SESSIONS[session] = ShelfAuditor(cfg, recognizer=shared.recognizer.without([]), detector=shared.detector)
    SESSIONS.move_to_end(session)
    return SESSIONS[session]


def _keep(cfg: dict, auditor: ShelfAuditor) -> None:
    """Write a changed gallery back to disk - locally only; the public demo keeps its changes in memory."""
    if not public_mode(cfg):
        auditor.recognizer.save()


def end_session(cfg: dict, session: str | None) -> None:
    """Public mode: forget a closed tab's gallery copy and delete its audit history (its photos included)."""
    if public_mode(cfg) and session:
        SESSIONS.pop(session, None)
        shutil.rmtree(session_history_dir(cfg, session), ignore_errors=True)


def validated_threshold(cfg: dict) -> float:
    """The unknown-product threshold chosen on VALIDATION data (tuned.yaml); the demo slider starts here."""
    if "validated_threshold" not in STATE:
        open_set = cfg["recognition"]["open_set"]
        STATE["validated_threshold"] = float(open_set.get("thresholds", {}).get(cfg["recognition"]["method"],
                                                                               open_set["threshold"]))
    return STATE["validated_threshold"]


def _set_threshold(cfg: dict, value) -> float:
    """Use ``value`` as the unknown-product threshold for the rest of this demo session (in memory only)."""
    value = validated_threshold(cfg) if value is None else float(value)
    cfg["recognition"]["open_set"].setdefault("thresholds", {})[cfg["recognition"]["method"]] = value
    return value


def has_dataset(cfg: dict) -> bool:
    """True when the GP-180 shelf photos and their prepared records are on this machine and may be shown.

    Never in public mode, even on a machine that has them (e.g. a public share link from the project PC): the
    dataset licence allows academic use only and the course forbids redistributing dataset images (C14).
    """
    if public_mode(cfg):
        return False
    return (path_of(cfg, "grocery_root") / "Testing").is_dir() and path_of(cfg, "prepared_dir").is_dir()


def _dataset_images(cfg: dict) -> list[str]:
    """Image ids offered in the drop-down: held-out test and spare images first, then validation (none online)."""
    if not has_dataset(cfg):
        return []
    prepared = path_of(cfg, "prepared_dir")
    return [f"{i}  ({label})" for split, label in (("gp180_test", "test"), ("gp180_spare", "spare"),
                                                   ("gp180_val", "validation"))
            for i in load_split(cfg, split) if (prepared / f"{i}.json").exists()]


def session_history_dir(cfg: dict, session: str | None = None) -> Path:
    """Where the audits of this browser tab are kept.

    In the public online demo every tab gets its own folder, so no visitor sees another visitor's photos.
    Locally there is one shared, dated history.
    """
    base = path_of(cfg, "history_dir")
    if public_mode(cfg):
        return base / f"session_{history.safe_label(session, 'anonymous')}"
    return base


def planogram_to_text(planogram: dict) -> str:
    """One shelf row per line, so the JSON is easy to read and edit by hand."""
    rows = ",\n".join("    " + json.dumps(row) for row in planogram["rows"])
    return '{\n  "rows": [\n' + rows + "\n  ]\n}"


def parse_planogram(text: str) -> dict:
    try:
        planogram = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"the planogram is not valid JSON: {error}") from None
    data.validate_planogram(planogram)
    return planogram


def _slot_table(report: dict) -> list[list]:
    table = [[slot["row"], slot["position"], slot["expected"], slot["status"], slot["observed"] or "",
              "" if slot["score"] is None else round(slot["score"], 3)] for slot in report["slots"]]
    table += [["" if e["row"] is None else e["row"], "", "", "extra", e["observed"] or "", round(e["score"], 3)]
              for e in report["extras"]]
    return table


# --------------------------------------------------------------------------- 1. audit (recognize)
def load_dataset_image(cfg: dict, choice: str):
    image_id = choice.split()[0]
    record = data.load_record(path_of(cfg, "prepared_dir"), image_id)
    image = load_rgb(path_of(cfg, "grocery_root") / record["image"])
    STATE["record"] = record
    return (image, planogram_to_text(record["planogram"]), f"Loaded **{image_id}** with its reference planogram.",
            image_id, f"{image_id} reference")


def draft_planogram(cfg: dict, image: np.ndarray, session: str | None = None):
    """Build a planogram from what the system sees in the photo (a starting point for your own shelves)."""
    if image is None:
        return "", "Upload or load a shelf photo first.", ""
    auditor = _auditor(cfg, session)
    observed = auditor.observe(image)
    rows = [[observed["observations"][k]["sku"] for k in row] for row in observed["rows"]]
    return (planogram_to_text({"rows": rows}),
            f"Drafted a planogram with {sum(map(len, rows))} slots from the photo. **Correct any wrong product ids** "
            "so that it shows the intended layout, and keep a copy - it is the reference for later audits.",
            "drafted from photo")


def inject(cfg: dict, planogram_text: str, seed: str, planogram_name: str, session: str | None = None):
    try:
        planogram = parse_planogram(planogram_text)
    except ValueError as error:
        return planogram_text, f"**Error:** {error}", planogram_name
    edited, truth = inject_violations(planogram, seed or "demo", cfg["violations"]["rate_range"],
                                      cfg["violations"]["kinds"], _auditor(cfg, session).recognizer.skus)
    lines = [f"Injected **{truth['violations']}** violated slot(s) with seed `{seed or 'demo'}`:"]
    for slot in truth["slots"]:
        if slot["kind"] != "unchanged":
            lines.append(f"- {slot['kind']}: row {slot['row']}, slot {slot['position']} now expects "
                         f"`{edited['rows'][slot['row']][slot['position']]}`")
    lines += [f"- remove: row {r['row']} lost `{r['sku']}` (was slot {r['origin']})" for r in truth["removed"]]
    name = f"{planogram_name or 'planogram'} + {truth['violations']} injected (seed {seed or 'demo'})"
    return planogram_to_text(edited), "\n".join(lines), name


def run_audit(cfg: dict, image: np.ndarray, planogram_text: str, use_annotated_boxes: bool, threshold=None,
              photo_name: str = "", planogram_name: str = "", session: str | None = None):
    empty = (None, "", [], None)
    if image is None:
        return (*empty[:1], "**Error:** load, upload or photograph a shelf first.", *empty[2:])
    try:
        planogram = parse_planogram(planogram_text)
    except ValueError as error:
        return (*empty[:1], f"**Error:** {error}", *empty[2:])
    auditor = _auditor(cfg, session)
    used = _set_threshold(cfg, threshold)
    boxes = None
    record = STATE.get("record")
    if use_annotated_boxes and record and (record["height"], record["width"]) == image.shape[:2]:
        boxes = [data.clip_box(o["box"], record["width"], record["height"]) for o in record["objects"]]
    start = time.perf_counter()
    try:
        report = auditor.audit(image, planogram, boxes=boxes)
    except FileNotFoundError as error:                      # e.g. detector weights not installed yet
        return (*empty[:1], f"**Error:** {error}", *empty[2:])
    seconds = time.perf_counter() - start
    try:                                                    # REVIEW: keep a dated copy in the audit history
        row = history.record(session_history_dir(cfg, session), report, image,
                             (photo_name or "").strip() or "photo", (planogram_name or "").strip(), seconds)
        paths, saved = row["paths"], f"Saved in the **History** tab as `{row['audit_id']}`."
    except OSError as error:
        paths = save_report(report, image, Path(tempfile.mkdtemp(prefix="shelfaudit_")), "audit")
        saved = f"(could not write the history: {error})"
    s = report["summary"]
    validated = validated_threshold(cfg)
    threshold_note = ("validated value" if abs(used - validated) < 1e-9 else f"validated value {validated:.2f}")
    summary = (f"### Compliance {s['compliance_pct']:.1f} %\n"
               f"{s['slots']} slots: **{s['correct']} correct**, {s['misplaced']} misplaced, {s['missing']} missing, "
               f"{s['unknown']} unknown; {s['extra']} extra detection(s). "
               f"Gallery: {report['settings']['gallery_products']} products. Time: {seconds:.2f} s. "
               f"Unknown-product threshold {used:.2f} ({threshold_note}).\n\n{saved}")
    annotated = load_rgb(paths["image"])
    return annotated, summary, _slot_table(report), [paths["image"], paths["json"], paths["csv"]]


# --------------------------------------------------------------------------- 2. gallery (remember)
def list_skus(cfg: dict, contains: str, session: str | None = None):
    skus = _auditor(cfg, session).recognizer.skus
    shown = [s for s in skus if (contains or "").lower() in s.lower()]
    return "\n".join(shown[:400]), f"{len(shown)} of {len(skus)} gallery products match."


def remove_skus(cfg: dict, text: str, session: str | None = None):
    wanted = [s.strip() for s in (text or "").replace(",", "\n").split("\n") if s.strip()]
    if not wanted:
        return "**Error:** enter one or more product ids to remove."
    auditor = _own_auditor(cfg, session)
    recognizer = auditor.recognizer
    lines = [f"- `{sku}`: {'removed' if recognizer.remove_sku(sku) else 'was not in the gallery'}" for sku in wanted]
    _keep(cfg, auditor)
    return "\n".join(lines + [f"\nGallery now holds **{len(recognizer.skus)}** products."])


def add_sku(cfg: dict, sku: str, image_path, session: str | None = None):
    sku = (sku or "").strip()
    if not sku:
        return "**Error:** enter a product id such as `Food/Tea/44` or `My/parle_g`."
    if image_path is None:                                  # no upload: use the dataset's studio image
        if not has_dataset(cfg):
            return "**Error:** upload a reference photo of the product (the dataset photos are not available here)."
        from .evalrec import gallery_products

        image_path = gallery_products(cfg).get(sku)
        if image_path is None:
            return f"**Error:** no reference image for `{sku}` in the dataset - upload one."
    auditor = _own_auditor(cfg, session)
    recognizer = auditor.recognizer
    replaced = sku in recognizer.skus
    try:
        seconds = recognizer.add_sku(sku, image_path)
    except (OSError, ValueError) as error:                  # e.g. a file that is not a readable image
        return f"**Error:** could not read the photo of `{sku}` ({error})."
    _keep(cfg, auditor)
    return (f"`{sku}` {'replaced' if replaced else 'remembered'} from one reference image in **{seconds:.2f} s** - "
            f"no retraining. Gallery now holds **{len(recognizer.skus)}** products.")


def enrol_photos(cfg: dict, files, prefix: str, session: str | None = None):
    """REMEMBER several products at once: one photo per product, the file name becomes the product id."""
    if not files:
        return "**Error:** choose one or more product photos first (one photo per product)."
    uploads = [getattr(f, "name", f) for f in files]
    items = product_ids(uploads, prefix)
    if not items:
        return "**Error:** none of the uploads is an image (.jpg .jpeg .png .bmp .webp)."
    auditor = _own_auditor(cfg, session)
    recognizer = auditor.recognizer
    results = enrol(recognizer, items)
    _keep(cfg, auditor)
    remembered = sum("error" not in r for r in results)
    skipped = len(uploads) - len(items)
    lines = [f"Remembered **{remembered}** of {len(items)} products from one photo each - no retraining."
             + (f" Skipped {skipped} file(s) that are not images." if skipped else "")]
    lines += [f"- `{r['sku']}`: " + (f"**not added** ({r['error']})" if "error" in r else
                                     f"{'replaced' if r['replaced'] else 'remembered'} in {r['seconds']:.2f} s")
              for r in results]
    lines.append(f"\nGallery now holds **{len(recognizer.skus)}** products. Use these ids in your planogram.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- 3. history (review)
def history_view(cfg: dict, session: str | None = None):
    """Summary, table (newest first), choices of the 'open a past audit' list and the CSV log."""
    history_dir = session_history_dir(cfg, session)
    rows = history.load(history_dir)
    if not rows:
        return ("No audits yet - run one in the **Audit** tab; it is kept here with its date and time.", [],
                gr.Dropdown(choices=[], value=None), None)
    s = history.summarise(rows)
    lines = [f"### {s['audits']} audit(s) of {s['photos']} photo(s) - mean compliance {s['mean_compliance_pct']} %",
             "", "| day | audits | mean compliance | flagged slots |", "|---|---|---|---|"]
    lines += [f"| {day} | {d['audits']} | {d['mean_compliance_pct']} % | {d['issues']} |" for day, d in s["per_day"].items()]
    lines += ["", "Kept for this browser tab only - download the CSV below to keep it." if public_mode(cfg)
              else f"Log file: `{history_dir / history.LOG_NAME}`"]
    newest = list(reversed(rows))
    table = [[r["timestamp"], r["photo"], r["planogram"], float(r["compliance_pct"]), r["correct"], r["misplaced"],
              r["missing"], r["unknown"], r["extra"], r["open_set_threshold"], r["audit_id"]] for r in newest]
    choices = [(f"{r['timestamp']}  {r['photo']}  ({float(r['compliance_pct']):.1f} %)", r["audit_id"]) for r in newest]
    return "\n".join(lines), table, gr.Dropdown(choices=choices, value=None), str(history_dir / history.LOG_NAME)


def open_past_audit(cfg: dict, audit_id: str, session: str | None = None):
    if not audit_id:
        return None, [], ""
    row = next((r for r in history.load(session_history_dir(cfg, session)) if r["audit_id"] == audit_id), None)
    if row is None:
        return None, [], f"**Error:** audit `{audit_id}` is not in the history."
    try:
        report = history.load_audit(row)
        image = load_rgb(Path(row["folder"]) / "audit_annotated.jpg")
    except OSError as error:
        return None, [], f"**Error:** the files of this audit are missing ({error})."
    s = report["summary"]
    note = (f"**{row['timestamp']}** - photo *{row['photo']}* against *{row['planogram'] or 'its planogram'}*: "
            f"compliance {s['compliance_pct']:.1f} % ({s['correct']} correct, {s['misplaced']} misplaced, "
            f"{s['missing']} missing, {s['unknown']} unknown, {s['extra']} extra)."
            + ("" if public_mode(cfg) else f" Files: `{row['folder']}`"))
    return image, _slot_table(report), note


# --------------------------------------------------------------------------- user interface
PUBLIC_NOTE = """
**Online demo** - an audit takes a few seconds, depending on the connection. The GP-180 dataset photos cannot be
shared (licence), so please use **your own photos**:
1. **Audit** - upload or photograph a shelf, press **Draft planogram from photo**, correct the product ids so they show
   the intended layout, then **Run audit**. Change one id (or press **Inject violations**) and run it again.
2. **Gallery** - remember your own products from one photo each (the file name becomes the product id), then draft
   or audit again.
3. **History** - every audit of this tab with its date and time; re-open one or download the CSV.

The gallery starts with the 3,286 food products of the Grocery Products dataset (only their embeddings are here,
no images). Your photos, gallery changes and history are private to this browser tab and are deleted when
you close it.
"""


def _session(request: gr.Request | None) -> str | None:
    """The id of the browser tab that sent an event (Gradio's session hash)."""
    return getattr(request, "session_hash", None) if request is not None else None


def build(cfg: dict):
    validated = validated_threshold(cfg)
    low, high = (float(v) for v in cfg["demo"].get("threshold_range", [0.5, 2.5]))
    low, high = min(low, validated), max(high, validated)
    public = public_mode(cfg)
    choices = _dataset_images(cfg)
    dataset = bool(choices)                              # the GP-180 photos are on this machine (never online)

    with gr.Blocks(title="Shelf planogram audit", delete_cache=(1800, 3600) if public else None) as demo:
        gr.Markdown("# Retail shelf planogram audit\nCSE437 Project 5 - **Recognize** every product on a shelf photo, "
                    "**Remember** new products from one photo each (no retraining), **Review** every audit with "
                    "its date and time.")
        if public:
            gr.Markdown(PUBLIC_NOTE)
        with gr.Tab("1 · Audit (recognize)"):
            with gr.Row():
                with gr.Column(scale=1):
                    choice = gr.Dropdown(choices, label="GP-180 shelf image", value=None, visible=dataset)
                    image = gr.Image(label="Shelf photo (pick a dataset image, upload one, or use the camera)"
                                     if dataset else "Shelf photo (upload one or use the camera)",
                                     type="numpy", height=380)
                    with gr.Row():
                        photo_name = gr.Textbox(label="Photo name (kept in the history)", value="", scale=1)
                        planogram_name = gr.Textbox(label="Planogram name", value="", scale=1)
                    planogram = gr.Code(label="Planogram (edit by hand: rows top to bottom, slots left to right)",
                                        language="json", lines=12)
                    with gr.Row():
                        seed = gr.Textbox(label="Injection seed", value="viva", scale=1)
                        inject_button = gr.Button("Inject violations", scale=1)
                        draft_button = gr.Button("Draft planogram from photo", scale=1)
                    threshold = gr.Slider(low, high, value=validated, step=0.01,
                                          label=f"Unknown-product threshold: a product that does NOT match its slot is "
                                                f"called UNKNOWN below it, MISPLACED above it (validated value "
                                                f"{validated:.2f}; changes this session only)")
                    annotated_boxes = gr.Checkbox(label="Use annotated boxes instead of the detector (dataset images only)",
                                                  value=False, visible=dataset)
                    run_button = gr.Button("Run audit", variant="primary")
                    note = gr.Markdown()
                with gr.Column(scale=1):
                    annotated = gr.Image(label="Annotated shelf", height=480)
                    summary = gr.Markdown()
                    table = gr.Dataframe(headers=SLOT_HEADERS, label="Per-slot report", wrap=True)
                    files = gr.File(label="Download: annotated image, JSON, CSV", file_count="multiple")
        with gr.Tab("2 · Gallery (remember)"):
            gr.Markdown("**Remember** products from **one photo each** - the photo is embedded and added to the "
                        "gallery in a fraction of a second; no classifier is retrained (requirement F6).")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Remember several products at once")
                    enrol_files = gr.File(label="Product photos: one per product, front face filling the frame; "
                                                "the file name becomes the product name",
                                          file_count="multiple", file_types=["image"], type="filepath")
                    enrol_prefix = gr.Textbox(label="Name prefix of the new products", value="My/")
                    enrol_button = gr.Button("Remember these products", variant="primary")
                    enrol_note = gr.Markdown()
                with gr.Column():
                    gr.Markdown("### One product at a time")
                    add_id = gr.Textbox(label="Product id to add, e.g. Food/Tea/44 or My/parle_g")
                    add_image = gr.Image(label="Reference photo (leave empty to use the dataset image)" if dataset
                                         else "Reference photo of the product (front face filling the frame)",
                                         type="filepath", height=200)
                    add_button = gr.Button("Remember this product")
                    remove_text = gr.Textbox(label="Forget these product ids (one per line)", lines=3)
                    remove_button = gr.Button("Remove from gallery")
                    gallery_note = gr.Markdown()
                with gr.Column():
                    gr.Markdown("### What the gallery holds")
                    filter_text = gr.Textbox(label="Find product ids containing", value="My/")
                    list_button = gr.Button("List")
                    listing = gr.Textbox(label="Product ids", lines=12)
                    list_note = gr.Markdown()
        with gr.Tab("3 · History (review)"):
            gr.Markdown("Every audit run in this browser tab is kept with its **date and time**, the annotated photo "
                        "and the JSON / CSV report - like a daily attendance sheet. Online the history belongs to this "
                        "tab only and is deleted when you close it." if public else
                        "Every audit run here or with `python -m shelfaudit audit` is kept with its **date and time**, "
                        "the annotated photo and the JSON / CSV report - like a daily attendance sheet.")
            refresh = gr.Button("Refresh")
            history_summary = gr.Markdown()
            history_table = gr.Dataframe(headers=HISTORY_HEADERS, label="Audits, newest first", wrap=True)
            pick = gr.Dropdown(choices=[], value=None, label="Open a past audit")
            past_note = gr.Markdown()
            with gr.Row():
                past_image = gr.Image(label="Annotated photo of that audit", height=380)
                past_table = gr.Dataframe(headers=SLOT_HEADERS, label="Its per-slot report", wrap=True)
            history_file = gr.File(label="Download the whole history (CSV)")

        # Every handler receives the browser tab's session id (gr.Request): in public mode each tab has its own
        # gallery copy and history; locally the id is ignored and everything is shared, as before.
        def on_inject(p, s, n, request: gr.Request):
            return inject(cfg, p, s, n, _session(request))

        def on_draft(im, request: gr.Request):
            return draft_planogram(cfg, im, _session(request))

        def on_run(im, p, b, t, pn, gn, request: gr.Request):
            return run_audit(cfg, im, p, b, t, pn, gn, _session(request))

        def on_enrol(f, p, request: gr.Request):
            return enrol_photos(cfg, f, p, _session(request))

        def on_add(s, im, request: gr.Request):
            return add_sku(cfg, s, im, _session(request))

        def on_remove(t, request: gr.Request):
            return remove_skus(cfg, t, _session(request))

        def on_list(t, request: gr.Request):
            return list_skus(cfg, t, _session(request))

        def on_history(request: gr.Request):
            return history_view(cfg, _session(request))

        def on_pick(a, request: gr.Request):
            return open_past_audit(cfg, a, _session(request))

        def on_close(request: gr.Request):
            end_session(cfg, _session(request))

        history_outputs = [history_summary, history_table, pick, history_file]
        if dataset:
            choice.change(lambda c: load_dataset_image(cfg, c), choice,
                          [image, planogram, note, photo_name, planogram_name])
        image.upload(lambda: "uploaded photo", None, photo_name)
        inject_button.click(on_inject, [planogram, seed, planogram_name], [planogram, note, planogram_name])
        draft_button.click(on_draft, image, [planogram, note, planogram_name])
        run_button.click(on_run, [image, planogram, annotated_boxes, threshold, photo_name, planogram_name],
                         [annotated, summary, table, files]).then(on_history, None, history_outputs)
        enrol_button.click(on_enrol, [enrol_files, enrol_prefix], enrol_note)
        add_button.click(on_add, [add_id, add_image], gallery_note)
        remove_button.click(on_remove, remove_text, gallery_note)
        list_button.click(on_list, filter_text, [listing, list_note])
        refresh.click(on_history, None, history_outputs)
        pick.change(on_pick, pick, [past_image, past_table, past_note])
        demo.load(on_history, None, history_outputs)
        if public:
            demo.unload(on_close)
    return demo


TUNNEL_LINK = re.compile(r"https://(?!api\.)[-a-z0-9]+\.trycloudflare\.com")


def tunnel_link(line: str) -> str | None:
    """The public https link that cloudflared prints for a quick tunnel, if this log line holds it."""
    found = TUNNEL_LINK.search(line)
    return found.group(0) if found else None


def tunnel_program(cfg: dict) -> str | None:
    """The cloudflared program that opens the public link (``demo.tunnel``), or None when there is none to use.

    Only in public mode: a link to the local demo would publish the dataset photos (C14) and let visitors change
    the stored gallery.
    """
    program = str(cfg["demo"].get("tunnel") or "")
    if not program:
        return None
    if not public_mode(cfg):
        print("[error] demo.tunnel needs demo.public_mode=true (the dataset photos must never be published, C14); "
              "the demo runs on this PC only", flush=True)
        return None
    if not Path(program).is_file():
        print(f"[error] tunnel program not found: {program}; the demo runs on this PC only", flush=True)
        return None
    return program


def start_tunnel(program: str, port: int) -> subprocess.Popen:
    """Open a free Cloudflare quick tunnel to the demo and print its public link once Cloudflare has registered it.

    START_ONLINE_DEMO.bat uses this instead of Gradio's own share link, because Windows Defender blocks Gradio's
    helper program (frpc) as PUA:Win32/FRProxy. No account is needed and the link changes at every start. The
    tunnel shares this console window, so closing the window stops it together with the demo.
    """
    tunnel = subprocess.Popen([program, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                              text=True, encoding="utf-8", errors="replace")
    atexit.register(tunnel.terminate)
    shown = threading.Event()

    def announce() -> None:
        link, registered = None, False
        for line in tunnel.stderr:
            link = link or tunnel_link(line)
            registered = registered or "Registered tunnel connection" in line
            if link and registered and not shown.is_set():
                shown.set()
                print(f"\n{'=' * 78}\n  PUBLIC LINK - works on any phone or PC while this window stays open\n"
                      f"  (if it does not open at once, wait a minute and reload the page):\n\n      {link}\n\n"
                      f"  On this PC: http://127.0.0.1:{port}     To stop the demo and the link, close this window.\n"
                      f"{'=' * 78}\n", flush=True)
            elif " ERR " in line and not shown.is_set():
                print("tunnel:", line.strip(), flush=True)
        print("the public link has stopped (the tunnel program ended)", flush=True)

    def late() -> None:
        if not shown.is_set():
            print(f"the public link is not ready after 60 s - check the internet connection; on this PC the demo "
                  f"still works at http://127.0.0.1:{port}", flush=True)

    threading.Thread(target=announce, daemon=True).start()
    timer = threading.Timer(60, late)
    timer.daemon = True
    timer.start()
    return tunnel


def launch(cfg: dict) -> None:
    print("loading models ...", flush=True)
    start = time.perf_counter()
    auditor = _auditor(cfg)
    auditor.recognizer.scores([np.zeros((64, 64, 3), np.uint8)])       # warm-up so the first audit is fast
    history_dir = path_of(cfg, "history_dir")
    history_dir.mkdir(parents=True, exist_ok=True)
    public = public_mode(cfg)
    if public:                                    # load the detector now, not during the first visitor's audit
        auditor.detector.detect(np.zeros((320, 320, 3), np.uint8))
    print(f"ready in {time.perf_counter() - start:.1f} s; gallery holds {len(auditor.recognizer.skus)} products "
          f"({auditor.recognizer.index_dir}); audit history: {history_dir}"
          + ("; PUBLIC mode (no dataset photos, one private gallery and history per browser tab)" if public else ""))
    program = tunnel_program(cfg)                 # START_ONLINE_DEMO.bat: a free Cloudflare link instead of share
    port = int(cfg["demo"]["server_port"])
    demo = build(cfg)
    demo.launch(server_port=port, share=bool(cfg["demo"]["share"]) and not program,
                allowed_paths=[str(history_dir)],                 # lets the browser download files kept there
                max_file_size=f"{int(cfg['demo'].get('max_upload_mb', 20))}mb" if public else None,
                inbrowser=bool(cfg["demo"].get("inbrowser", False)),        # START_DEMO.bat opens the browser
                quiet=bool(program),                     # Gradio's "set share=True" hint would only confuse there
                prevent_thread_lock=bool(program))       # the web server is up before the link is opened
    if program:
        print("opening the public link (Cloudflare) ...", flush=True)
        start_tunnel(program, port)
        demo.block_thread()
