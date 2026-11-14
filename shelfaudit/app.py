"""C11: live demo (Gradio).  Start it with ``python -m shelfaudit demo``.

The demo covers the live change announced in the brief:

1. *Gallery* tab  - remove products from the gallery, add them back from one reference image.
2. *Audit* tab    - load or upload a shelf photo, edit its planogram by hand (plain JSON),
   optionally inject seeded violations, run the audit and download the annotated image and
   the JSON / CSV report.
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np

from . import data
from .config import path_of
from .features import load_rgb
from .pipeline import ShelfAuditor
from .report import save_report
from .splits import load_split
from .violations import inject_violations

STATE: dict = {}          # the loaded models and the current gallery live here for the whole session


def _auditor(cfg: dict) -> ShelfAuditor:
    if "auditor" not in STATE:
        STATE["auditor"] = ShelfAuditor(cfg)
    return STATE["auditor"]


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


# --------------------------------------------------------------------------- callbacks
def load_dataset_image(cfg: dict, choice: str):
    image_id = choice.split()[0]
    record = data.load_record(path_of(cfg, "prepared_dir"), image_id)
    image = load_rgb(path_of(cfg, "grocery_root") / record["image"])
    STATE["record"] = record
    return image, planogram_to_text(record["planogram"]), f"Loaded **{image_id}** with its reference planogram."


def draft_planogram(cfg: dict, image: np.ndarray):
    """Build a planogram from what the system sees in the photo (useful for photos without one)."""
    if image is None:
        return "", "Upload or load a shelf photo first."
    auditor = _auditor(cfg)
    observed = auditor.observe(image)
    rows = [[observed["observations"][k]["sku"] for k in row] for row in observed["rows"]]
    return planogram_to_text({"rows": rows}), f"Drafted a planogram with {sum(map(len, rows))} slots from the photo."


def inject(cfg: dict, planogram_text: str, seed: str):
    try:
        planogram = parse_planogram(planogram_text)
    except ValueError as error:
        return planogram_text, f"**Error:** {error}"
    edited, truth = inject_violations(planogram, seed or "demo", cfg["violations"]["rate_range"],
                                      cfg["violations"]["kinds"], _auditor(cfg).recognizer.skus)
    lines = [f"Injected **{truth['violations']}** violated slot(s) with seed `{seed or 'demo'}`:"]
    for slot in truth["slots"]:
        if slot["kind"] != "unchanged":
            lines.append(f"- {slot['kind']}: row {slot['row']}, slot {slot['position']} now expects "
                         f"`{edited['rows'][slot['row']][slot['position']]}`")
    lines += [f"- remove: row {r['row']} lost `{r['sku']}` (was slot {r['origin']})" for r in truth["removed"]]
    return planogram_to_text(edited), "\n".join(lines)


def run_audit(cfg: dict, image: np.ndarray, planogram_text: str, use_annotated_boxes: bool):
    empty = (None, "", [], None)
    if image is None:
        return (*empty[:1], "**Error:** load or upload a shelf photo first.", *empty[2:])
    try:
        planogram = parse_planogram(planogram_text)
    except ValueError as error:
        return (*empty[:1], f"**Error:** {error}", *empty[2:])
    auditor = _auditor(cfg)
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
    out_dir = Path(tempfile.mkdtemp(prefix="shelfaudit_"))
    paths = save_report(report, image, out_dir, "audit")
    s = report["summary"]
    summary = (f"### Compliance {s['compliance_pct']:.1f} %\n"
               f"{s['slots']} slots: **{s['correct']} correct**, {s['misplaced']} misplaced, {s['missing']} missing, "
               f"{s['unknown']} unknown; {s['extra']} extra detection(s). "
               f"Gallery: {report['settings']['gallery_products']} products. Time: {seconds:.2f} s.")
    table = [[slot["row"], slot["position"], slot["expected"], slot["status"], slot["observed"] or "",
              "" if slot["score"] is None else round(slot["score"], 3)] for slot in report["slots"]]
    table += [["" if e["row"] is None else e["row"], "", "", "extra", e["observed"] or "", round(e["score"], 3)]
              for e in report["extras"]]
    annotated = load_rgb(paths["image"])
    return annotated, summary, table, [paths["image"], paths["json"], paths["csv"]]


def list_skus(cfg: dict, contains: str):
    skus = _auditor(cfg).recognizer.skus
    shown = [s for s in skus if (contains or "").lower() in s.lower()]
    return "\n".join(shown[:400]), f"{len(shown)} of {len(skus)} gallery products match."


def remove_skus(cfg: dict, text: str):
    recognizer = _auditor(cfg).recognizer
    wanted = [s.strip() for s in text.replace(",", "\n").split("\n") if s.strip()]
    lines = [f"- `{sku}`: {'removed' if recognizer.remove_sku(sku) else 'was not in the gallery'}" for sku in wanted]
    recognizer.save()
    return "\n".join(lines + [f"\nGallery now holds **{len(recognizer.skus)}** products."])


def add_sku(cfg: dict, sku: str, image_path):
    recognizer = _auditor(cfg).recognizer
    sku = (sku or "").strip()
    if not sku:
        return "**Error:** enter a SKU id such as `Food/Tea/44`."
    if image_path is None:                                  # no upload: use the dataset's studio image
        from .evalrec import gallery_products

        image_path = gallery_products(cfg).get(sku)
        if image_path is None:
            return f"**Error:** no reference image for `{sku}` in the dataset - upload one."
    seconds = recognizer.add_sku(sku, image_path)
    recognizer.save()
    return (f"`{sku}` indexed from one reference image in **{seconds:.2f} s** - no retraining. "
            f"Gallery now holds **{len(recognizer.skus)}** products.")


# --------------------------------------------------------------------------- user interface
def build(cfg: dict):
    import gradio as gr

    with gr.Blocks(title="Shelf planogram audit") as demo:
        gr.Markdown("# Retail shelf planogram audit\nCSE437 Project 5 - open-set SKU recognition and planogram compliance.")
        with gr.Tab("Audit"):
            with gr.Row():
                with gr.Column(scale=1):
                    choice = gr.Dropdown(_dataset_images(cfg), label="GP-180 shelf image", value=None)
                    image = gr.Image(label="Shelf photo (or upload your own)", type="numpy", height=380)
                    planogram = gr.Code(label="Planogram (edit by hand: rows top to bottom, slots left to right)",
                                        language="json", lines=12)
                    with gr.Row():
                        seed = gr.Textbox(label="Injection seed", value="viva", scale=1)
                        inject_button = gr.Button("Inject violations", scale=1)
                        draft_button = gr.Button("Draft planogram from photo", scale=1)
                    annotated_boxes = gr.Checkbox(label="Use annotated boxes instead of the detector (dataset images only)",
                                                  value=False)
                    run_button = gr.Button("Run audit", variant="primary")
                    note = gr.Markdown()
                with gr.Column(scale=1):
                    annotated = gr.Image(label="Annotated shelf", height=480)
                    summary = gr.Markdown()
                    table = gr.Dataframe(headers=["row", "slot", "expected", "status", "observed", "score"],
                                         label="Per-slot report", wrap=True)
                    files = gr.File(label="Download: annotated image, JSON, CSV", file_count="multiple")
            choice.change(lambda c: load_dataset_image(cfg, c), choice, [image, planogram, note])
            inject_button.click(lambda p, s: inject(cfg, p, s), [planogram, seed], [planogram, note])
            draft_button.click(lambda im: draft_planogram(cfg, im), image, [planogram, note])
            run_button.click(lambda im, p, b: run_audit(cfg, im, p, b), [image, planogram, annotated_boxes],
                             [annotated, summary, table, files])
        with gr.Tab("Gallery"):
            gr.Markdown("Remove products from the gallery, then add them back from a single reference image "
                        "(requirement F6: no classifier is retrained).")
            with gr.Row():
                with gr.Column():
                    filter_text = gr.Textbox(label="Find SKU ids containing", value="Food/Tea")
                    list_button = gr.Button("List")
                    listing = gr.Textbox(label="SKU ids", lines=12)
                    list_note = gr.Markdown()
                with gr.Column():
                    remove_text = gr.Textbox(label="Remove these SKU ids (one per line)", lines=3)
                    remove_button = gr.Button("Remove from gallery")
                    add_id = gr.Textbox(label="Add this SKU id")
                    add_image = gr.Image(label="Reference image (leave empty to use the dataset image)", type="filepath",
                                         height=200)
                    add_button = gr.Button("Index this SKU", variant="primary")
                    gallery_note = gr.Markdown()
            list_button.click(lambda t: list_skus(cfg, t), filter_text, [listing, list_note])
            remove_button.click(lambda t: remove_skus(cfg, t), remove_text, gallery_note)
            add_button.click(lambda s, im: add_sku(cfg, s, im), [add_id, add_image], gallery_note)
    return demo


def launch(cfg: dict) -> None:
    print("loading models ...", flush=True)
    start = time.perf_counter()
    auditor = _auditor(cfg)
    auditor.recognizer.scores([np.zeros((64, 64, 3), np.uint8)])       # warm-up so the first audit is fast
    print(f"ready in {time.perf_counter() - start:.1f} s; gallery holds {len(auditor.recognizer.skus)} products")
    build(cfg).launch(server_port=int(cfg["demo"]["server_port"]), share=bool(cfg["demo"]["share"]))
