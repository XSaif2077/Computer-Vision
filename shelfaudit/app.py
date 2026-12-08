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
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np

from . import data, history
from .config import path_of
from .enroll import enrol, product_ids
from .features import load_rgb
from .pipeline import ShelfAuditor
from .report import save_report
from .splits import load_split
from .violations import inject_violations

STATE: dict = {}          # the loaded models and the current gallery live here for the whole session
SLOT_HEADERS = ["row", "slot", "expected", "status", "observed", "score"]
HISTORY_HEADERS = ["date & time", "photo", "planogram", "compliance %", "correct", "misplaced", "missing",
                   "unknown", "extra", "threshold", "audit id"]


def _auditor(cfg: dict) -> ShelfAuditor:
    if "auditor" not in STATE:
        STATE["auditor"] = ShelfAuditor(cfg)
    return STATE["auditor"]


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


def _dataset_images(cfg: dict) -> list[str]:
    """Image ids offered in the drop-down: held-out test and spare images first, then validation."""
    return ([f"{i}  (test)" for i in load_split(cfg, "gp180_test")]
            + [f"{i}  (spare)" for i in load_split(cfg, "gp180_spare")]
            + [f"{i}  (validation)" for i in load_split(cfg, "gp180_val")])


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


def draft_planogram(cfg: dict, image: np.ndarray):
    """Build a planogram from what the system sees in the photo (a starting point for your own shelves)."""
    if image is None:
        return "", "Upload or load a shelf photo first.", ""
    auditor = _auditor(cfg)
    observed = auditor.observe(image)
    rows = [[observed["observations"][k]["sku"] for k in row] for row in observed["rows"]]
    return (planogram_to_text({"rows": rows}),
            f"Drafted a planogram with {sum(map(len, rows))} slots from the photo. **Correct any wrong product ids** "
            "so that it shows the intended layout, and keep a copy - it is the reference for later audits.",
            "drafted from photo")


def inject(cfg: dict, planogram_text: str, seed: str, planogram_name: str):
    try:
        planogram = parse_planogram(planogram_text)
    except ValueError as error:
        return planogram_text, f"**Error:** {error}", planogram_name
    edited, truth = inject_violations(planogram, seed or "demo", cfg["violations"]["rate_range"],
                                      cfg["violations"]["kinds"], _auditor(cfg).recognizer.skus)
    lines = [f"Injected **{truth['violations']}** violated slot(s) with seed `{seed or 'demo'}`:"]
    for slot in truth["slots"]:
        if slot["kind"] != "unchanged":
            lines.append(f"- {slot['kind']}: row {slot['row']}, slot {slot['position']} now expects "
                         f"`{edited['rows'][slot['row']][slot['position']]}`")
    lines += [f"- remove: row {r['row']} lost `{r['sku']}` (was slot {r['origin']})" for r in truth["removed"]]
    name = f"{planogram_name or 'planogram'} + {truth['violations']} injected (seed {seed or 'demo'})"
    return planogram_to_text(edited), "\n".join(lines), name


def run_audit(cfg: dict, image: np.ndarray, planogram_text: str, use_annotated_boxes: bool, threshold=None,
              photo_name: str = "", planogram_name: str = ""):
    empty = (None, "", [], None)
    if image is None:
        return (*empty[:1], "**Error:** load, upload or photograph a shelf first.", *empty[2:])
    try:
        planogram = parse_planogram(planogram_text)
    except ValueError as error:
        return (*empty[:1], f"**Error:** {error}", *empty[2:])
    auditor = _auditor(cfg)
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
        row = history.record(path_of(cfg, "history_dir"), report, image, (photo_name or "").strip() or "photo",
                             (planogram_name or "").strip(), seconds)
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
def list_skus(cfg: dict, contains: str):
    skus = _auditor(cfg).recognizer.skus
    shown = [s for s in skus if (contains or "").lower() in s.lower()]
    return "\n".join(shown[:400]), f"{len(shown)} of {len(skus)} gallery products match."


def remove_skus(cfg: dict, text: str):
    recognizer = _auditor(cfg).recognizer
    wanted = [s.strip() for s in (text or "").replace(",", "\n").split("\n") if s.strip()]
    if not wanted:
        return "**Error:** enter one or more product ids to remove."
    lines = [f"- `{sku}`: {'removed' if recognizer.remove_sku(sku) else 'was not in the gallery'}" for sku in wanted]
    recognizer.save()
    return "\n".join(lines + [f"\nGallery now holds **{len(recognizer.skus)}** products."])


def add_sku(cfg: dict, sku: str, image_path):
    recognizer = _auditor(cfg).recognizer
    sku = (sku or "").strip()
    if not sku:
        return "**Error:** enter a product id such as `Food/Tea/44` or `My/parle_g`."
    if image_path is None:                                  # no upload: use the dataset's studio image
        from .evalrec import gallery_products

        image_path = gallery_products(cfg).get(sku)
        if image_path is None:
            return f"**Error:** no reference image for `{sku}` in the dataset - upload one."
    replaced = sku in recognizer.skus
    seconds = recognizer.add_sku(sku, image_path)
    recognizer.save()
    return (f"`{sku}` {'replaced' if replaced else 'remembered'} from one reference image in **{seconds:.2f} s** - "
            f"no retraining. Gallery now holds **{len(recognizer.skus)}** products.")


def enrol_photos(cfg: dict, files, prefix: str):
    """REMEMBER several products at once: one photo per product, the file name becomes the product id."""
    if not files:
        return "**Error:** choose one or more product photos first (one photo per product)."
    uploads = [getattr(f, "name", f) for f in files]
    items = product_ids(uploads, prefix)
    if not items:
        return "**Error:** none of the uploads is an image (.jpg .jpeg .png .bmp .webp)."
    recognizer = _auditor(cfg).recognizer
    results = enrol(recognizer, items)
    recognizer.save()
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
def history_view(cfg: dict):
    """Summary, table (newest first), choices of the 'open a past audit' list and the CSV log."""
    import gradio as gr

    history_dir = path_of(cfg, "history_dir")
    rows = history.load(history_dir)
    if not rows:
        return ("No audits yet - run one in the **Audit** tab; it is kept here with its date and time.", [],
                gr.Dropdown(choices=[], value=None), None)
    s = history.summarise(rows)
    lines = [f"### {s['audits']} audit(s) of {s['photos']} photo(s) - mean compliance {s['mean_compliance_pct']} %",
             "", "| day | audits | mean compliance | flagged slots |", "|---|---|---|---|"]
    lines += [f"| {day} | {d['audits']} | {d['mean_compliance_pct']} % | {d['issues']} |" for day, d in s["per_day"].items()]
    lines += ["", f"Log file: `{history_dir / history.LOG_NAME}`"]
    newest = list(reversed(rows))
    table = [[r["timestamp"], r["photo"], r["planogram"], float(r["compliance_pct"]), r["correct"], r["misplaced"],
              r["missing"], r["unknown"], r["extra"], r["open_set_threshold"], r["audit_id"]] for r in newest]
    choices = [(f"{r['timestamp']}  {r['photo']}  ({float(r['compliance_pct']):.1f} %)", r["audit_id"]) for r in newest]
    return "\n".join(lines), table, gr.Dropdown(choices=choices, value=None), str(history_dir / history.LOG_NAME)


def open_past_audit(cfg: dict, audit_id: str):
    if not audit_id:
        return None, [], ""
    row = next((r for r in history.load(path_of(cfg, "history_dir")) if r["audit_id"] == audit_id), None)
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
            f"{s['missing']} missing, {s['unknown']} unknown, {s['extra']} extra). Files: `{row['folder']}`")
    return image, _slot_table(report), note


# --------------------------------------------------------------------------- user interface
def build(cfg: dict):
    import gradio as gr

    validated = validated_threshold(cfg)
    low, high = (float(v) for v in cfg["demo"].get("threshold_range", [0.5, 2.5]))
    low, high = min(low, validated), max(high, validated)

    with gr.Blocks(title="Shelf planogram audit") as demo:
        gr.Markdown("# Retail shelf planogram audit\nCSE437 Project 5 - **Recognize** every product on a shelf photo, "
                    "**Remember** new products from one photo each (no retraining), **Review** every audit with "
                    "its date and time.")
        with gr.Tab("1 · Audit (recognize)"):
            with gr.Row():
                with gr.Column(scale=1):
                    choice = gr.Dropdown(_dataset_images(cfg), label="GP-180 shelf image", value=None)
                    image = gr.Image(label="Shelf photo (pick a dataset image, upload one, or use the camera)",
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
                                                  value=False)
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
                    add_image = gr.Image(label="Reference photo (leave empty to use the dataset image)", type="filepath",
                                         height=200)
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
            gr.Markdown("Every audit run here or with `python -m shelfaudit audit` is kept with its **date and time**, "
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

        history_outputs = [history_summary, history_table, pick, history_file]
        choice.change(lambda c: load_dataset_image(cfg, c), choice, [image, planogram, note, photo_name, planogram_name])
        image.upload(lambda: "uploaded photo", None, photo_name)
        inject_button.click(lambda p, s, n: inject(cfg, p, s, n), [planogram, seed, planogram_name],
                            [planogram, note, planogram_name])
        draft_button.click(lambda im: draft_planogram(cfg, im), image, [planogram, note, planogram_name])
        run_button.click(lambda im, p, b, t, pn, gn: run_audit(cfg, im, p, b, t, pn, gn),
                         [image, planogram, annotated_boxes, threshold, photo_name, planogram_name],
                         [annotated, summary, table, files]).then(lambda: history_view(cfg), None, history_outputs)
        enrol_button.click(lambda f, p: enrol_photos(cfg, f, p), [enrol_files, enrol_prefix], enrol_note)
        add_button.click(lambda s, im: add_sku(cfg, s, im), [add_id, add_image], gallery_note)
        remove_button.click(lambda t: remove_skus(cfg, t), remove_text, gallery_note)
        list_button.click(lambda t: list_skus(cfg, t), filter_text, [listing, list_note])
        refresh.click(lambda: history_view(cfg), None, history_outputs)
        pick.change(lambda a: open_past_audit(cfg, a), pick, [past_image, past_table, past_note])
        demo.load(lambda: history_view(cfg), None, history_outputs)
    return demo


def launch(cfg: dict) -> None:
    print("loading models ...", flush=True)
    start = time.perf_counter()
    auditor = _auditor(cfg)
    auditor.recognizer.scores([np.zeros((64, 64, 3), np.uint8)])       # warm-up so the first audit is fast
    history_dir = path_of(cfg, "history_dir")
    history_dir.mkdir(parents=True, exist_ok=True)
    print(f"ready in {time.perf_counter() - start:.1f} s; gallery holds {len(auditor.recognizer.skus)} products "
          f"({auditor.recognizer.index_dir}); audit history: {history_dir}")
    build(cfg).launch(server_port=int(cfg["demo"]["server_port"]), share=bool(cfg["demo"]["share"]),
                      allowed_paths=[str(history_dir)],           # lets the browser download files kept there
                      inbrowser=bool(cfg["demo"].get("inbrowser", False)))   # START_DEMO.bat opens the browser
