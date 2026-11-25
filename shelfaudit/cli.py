"""Command line interface:  python -m shelfaudit <command> [options]

Run ``python -m shelfaudit --help`` for the list of commands.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import load_config, path_of


# --------------------------------------------------------------------------- commands
def cmd_prepare(cfg, args):
    """Convert the raw GP-180 annotations and planograms into prepared JSON records."""
    from .prepare import prepare_gp180

    summary = prepare_gp180(cfg)
    print(f"GP-180: {summary['images']} images, {len(summary['valid'])} valid, "
          f"{summary['instances']} instances ({summary['duplicates']} duplicate annotations), "
          f"{summary['products']} products; gallery: {summary['gallery_products']} products")
    for image_id, issues in summary["invalid"].items():
        print(f"  excluded {image_id}: {'; '.join(issues)}")
    if summary["products_missing_in_gallery"]:
        print("  WARNING products without a gallery image:", summary["products_missing_in_gallery"])


def cmd_splits(cfg, args):
    """Verify the committed split lists (default) or create them (--make)."""
    from . import splits

    if args.make:
        target = path_of(cfg, "splits_dir") / "gp180_test.txt"
        if target.exists() and not args.force:
            raise SystemExit("split lists already exist - they are fixed (C4). Use --force only to start over.")
        with open(path_of(cfg, "prepared_dir") / "_summary.json", "r", encoding="utf-8") as f:
            summary = json.load(f)
        sku_root = Path(args.sku110k_root) if args.sku110k_root else None
        hashes = splits.make_splits(cfg, summary, sku_root)
    else:
        hashes = splits.verify_splits(cfg)
        print("all split lists match their committed SHA-256 hashes")
        if (path_of(cfg, "prepared_dir") / "_summary.json").exists():
            counts = splits.verify_data(cfg)
            print(f"data check passed: {counts['gallery_products']} gallery products ({counts['unknown_products']} held out "
                  f"as unknown), {counts['gp180_val']} validation / {counts['gp180_test']} test images prepared and valid")
        else:
            print("(run `python -m shelfaudit prepare` to also check the data on disk)")
    for name, digest in hashes.items():
        print(f"  {digest}  {name}")


def _products(cfg) -> dict:
    """SKU id -> reference image path for the whole gallery category."""
    from . import data

    return data.list_gallery(path_of(cfg, "grocery_root"), cfg["gallery"]["category"],
                             cfg["gallery"]["exclude_dir_regex"])


def _built_methods(cfg) -> list[str]:
    """Recognition methods whose gallery index exists on disk."""
    index_dir = path_of(cfg, "index_dir")
    return [m for m in cfg["recognition"]["methods"] if (index_dir / m / "meta.json").exists()]


def cmd_index(cfg, args):
    """Build the gallery index (one studio image per product) from scratch."""
    from .recognizer import Recognizer

    products = _products(cfg)
    for method in (args.method or [cfg["recognition"]["method"]]):
        start = time.perf_counter()
        recognizer = Recognizer(cfg, method).build(
            products, progress=lambda done, total: print(f"  [{method}] {done}/{total}", flush=True))
        recognizer.save()
        print(f"indexed {len(recognizer.skus)} products with {method} in {time.perf_counter() - start:.1f} s "
              f"({recognizer.index.memory_bytes() / 1e6:.1f} MB) -> {recognizer.index_dir}")


def cmd_add_sku(cfg, args):
    """F6: make one product recognisable from a single reference image - no retraining."""
    from .recognizer import Recognizer

    start = time.perf_counter()
    image = Path(args.image) if args.image else _products(cfg).get(args.sku)
    if image is None or not Path(image).exists():
        raise SystemExit(f"reference image not found for {args.sku}; pass --image PATH")
    methods = args.method or _built_methods(cfg)
    if not methods:
        raise SystemExit("no gallery index found; run `python -m shelfaudit index` first")
    for method in methods:
        recognizer = Recognizer(cfg, method).load()
        recognizer.add_sku(args.sku, image)
        recognizer.save()
        print(f"  [{method}] {args.sku} indexed; gallery now holds {len(recognizer.skus)} products")
    print(f"add-sku finished in {time.perf_counter() - start:.2f} s (including model loading)")


def cmd_enroll(cfg, args):
    """REMEMBER: index every photo in a folder at once (one photo per product; the file name is the product id)."""
    from .enroll import enrol, product_ids
    from .recognizer import Recognizer

    start = time.perf_counter()
    folder = Path(args.folder)
    if not folder.is_dir():
        raise SystemExit(f"not a folder: {folder}")
    items = product_ids(sorted(p for p in folder.iterdir() if p.is_file()), args.prefix)
    if not items:
        raise SystemExit(f"no product photos (.jpg .jpeg .png .bmp .webp) in {folder}")
    print(f"gallery index: {path_of(cfg, 'index_dir')}  (for a demo, use a copy: scripts/windows/demo.ps1 "
          "or --set paths.index_dir=...)")
    for method in args.method or [cfg["recognition"]["method"]]:
        recognizer = Recognizer(cfg, method).load()
        results = enrol(recognizer, items, log=print)
        recognizer.save()
        added = sum("error" not in r for r in results)
        print(f"  [{method}] {added} of {len(items)} photos remembered; gallery now holds {len(recognizer.skus)} products")
    print(f"enroll finished in {time.perf_counter() - start:.1f} s (including model loading) - no retraining")


def cmd_history(cfg, args):
    """REVIEW: the dated audit history (every demo and `audit` run), with totals per day."""
    from .history import LOG_NAME, load, summarise

    history_dir = path_of(cfg, "history_dir")
    rows = load(history_dir)
    if not rows:
        print(f"no audits logged yet in {history_dir}")
        return
    s = summarise(rows)
    print(f"{s['audits']} audits of {s['photos']} photo(s), {s['first']} .. {s['last']}; "
          f"mean compliance {s['mean_compliance_pct']} %")
    for day, d in s["per_day"].items():
        print(f"  {day}: {d['audits']} audit(s), mean compliance {d['mean_compliance_pct']} %, "
              f"{d['issues']} flagged slot(s)")
    print("latest audits:")
    for r in rows[-int(args.last):]:
        print(f"  {r['timestamp']}  {r['photo'][:28]:28s} compliance {float(r['compliance_pct']):5.1f} %  "
              f"correct {r['correct']}, misplaced {r['misplaced']}, missing {r['missing']}, unknown {r['unknown']}"
              f"  -> {r['folder']}")
    print(f"log: {history_dir / LOG_NAME}")


def cmd_remove_sku(cfg, args):
    """Remove products from the gallery index (they become 'unknown' to the system)."""
    from .recognizer import Recognizer

    methods = args.method or _built_methods(cfg)
    for method in methods:
        recognizer = Recognizer(cfg, method).load()
        for sku in args.sku:
            removed = recognizer.remove_sku(sku)
            print(f"  [{method}] {sku}: {'removed' if removed else 'was not in the gallery'}")
        recognizer.save()
        print(f"  [{method}] gallery now holds {len(recognizer.skus)} products")


def cmd_list_skus(cfg, args):
    """List the SKU ids currently in the gallery index (optionally filtered)."""
    from .recognizer import Recognizer

    recognizer = Recognizer(cfg, args.method[0] if args.method else None).load()
    skus = [s for s in recognizer.skus if not args.contains or args.contains.lower() in s.lower()]
    print("\n".join(skus))
    print(f"# {len(skus)} of {len(recognizer.skus)} products", file=sys.stderr)


def _resolve_image_and_planogram(cfg, args):
    """Accept either a GP-180 image id (s2_10) or explicit --image / --planogram paths."""
    from . import data
    from .features import load_rgb

    record = None
    if args.image_id:
        record = data.load_record(path_of(cfg, "prepared_dir"), args.image_id)
        image_path = path_of(cfg, "grocery_root") / record["image"]
    else:
        image_path = Path(args.image)
    planogram = data.load_planogram(args.planogram) if args.planogram else (record or {}).get("planogram")
    if planogram is None:
        raise SystemExit("no planogram: pass --planogram FILE (or an image id that has one)")
    return load_rgb(image_path), planogram, record, image_path


def cmd_audit(cfg, args):
    """F4 + F7: audit one shelf photo against a planogram; writes annotated image, JSON and CSV."""
    from .pipeline import ShelfAuditor
    from .report import save_report

    image, planogram, record, image_path = _resolve_image_and_planogram(cfg, args)
    auditor = ShelfAuditor(cfg)
    boxes = [o["box"] for o in record["objects"]] if (args.gt_boxes and record) else None
    report = auditor.audit(image, planogram, boxes=boxes)
    report["image"] = str(image_path)
    stem = args.image_id or image_path.stem
    paths = save_report(report, image, args.out, stem)
    s = report["summary"]
    print(f"compliance {s['compliance_pct']:.1f} %  |  slots {s['slots']}: correct {s['correct']}, misplaced "
          f"{s['misplaced']}, missing {s['missing']}, unknown {s['unknown']}  |  extra detections {s['extra']}")
    for slot in report["slots"]:
        if slot["status"] != "correct":
            print(f"  row {slot['row']} slot {slot['position']}: expected {slot['expected']} -> {slot['status'].upper()}"
                  + (f" (found {slot['observed']})" if slot["observed"] else ""))
    print(f"time: {report['timing']['total_ms']:.0f} ms   outputs: {paths['image']}, {paths['json']}, {paths['csv']}")
    if not args.no_history:                                   # REVIEW: keep a dated copy in the audit history
        from .history import record as record_history

        row = record_history(path_of(cfg, "history_dir"), report, image, stem,
                             Path(args.planogram).name if args.planogram else f"{stem} reference planogram",
                             report["timing"]["total_ms"] / 1000)
        print(f"logged in the audit history: {row['folder']}")


def cmd_inject(cfg, args):
    """F5: write a violation-injected copy of a planogram together with the list of edits."""
    from . import data
    from .violations import inject_violations

    if args.image_id:
        planogram = data.load_record(path_of(cfg, "prepared_dir"), args.image_id)["planogram"]
    else:
        planogram = data.load_planogram(args.planogram)
    seed = args.seed if args.seed is not None else f"{cfg['seed']}:{args.image_id or Path(args.planogram).stem}"
    edited, truth = inject_violations(planogram, seed, cfg["violations"]["rate_range"], cfg["violations"]["kinds"],
                                      sorted(_products(cfg)) if args.gallery_catalogue else None)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(edited, f, indent=1)
    with open(out.with_suffix(".truth.json"), "w", encoding="utf-8") as f:
        json.dump(truth, f, indent=1)
    changed = [t for t in truth["slots"] if t["kind"] != "unchanged"]
    print(f"injected {truth['violations']} violated slot(s) (rate {truth['rate']:.0%}, seed {seed!r}) -> {out}")
    for t in changed:
        print(f"  {t['kind']}: row {t['row']} slot {t['position']} now expects {edited['rows'][t['row']][t['position']]}")
    for t in truth["removed"]:
        print(f"  remove: row {t['row']} lost its slot {t['origin']} ({t['sku']})")


def cmd_prepare_sku110k(cfg, args):
    """Download SKU-110K (about 12 GB) and convert its annotations to YOLO labels."""
    from .train import prepare_sku110k

    for split, info in prepare_sku110k(cfg, test_only=args.test_only).items():
        print(f"SKU-110K {split}: {info['images']} images, {info['boxes']} boxes")


def cmd_train(cfg, args):
    """F1: fine-tune the product detector on SKU-110K within the configured GPU-time budget."""
    from .train import train_detector

    record = train_detector(cfg, force=args.force)
    print(f"detector trained for {record['train_hours']:.2f} h in total -> {record['weights']}")


def cmd_tune(cfg, args):
    """Choose every threshold on the VALIDATION split and write configs/tuned.yaml (C4)."""
    from .evaluate import run_tune, tuning_is_current

    if not args.force and tuning_is_current(cfg):
        print("validation tuning is already done for these detector weights - skipped (use --force to redo)")
        return
    run_tune(cfg, skip_local=args.skip_local, methods=args.methods.split(",") if args.methods else None)
    print("validation tuning finished -> configs/tuned.yaml, results/tuning_validation.json")


def cmd_evaluate(cfg, args):
    """Reproduce every reported number on the TEST split -> results/*.json and results/summary.md."""
    from .evaluate import run_evaluate, tuning_is_current

    if not tuning_is_current(cfg) and not args.allow_untuned:
        raise SystemExit("validation tuning is missing or was made for other detector weights.\n"
                         "Run `python -m shelfaudit tune` (or `adopt`) first; test numbers must use settings "
                         "chosen on validation for THESE weights (C4). --allow-untuned overrides this.")
    rows = run_evaluate(cfg, args.stages.split(","), skip_local=args.skip_local,
                        methods=args.methods.split(",") if args.methods else None, skip_done=args.skip_done)
    print()
    for key, row in rows.items():
        print(f"{key}  {row['status']:12s} {row['measured']}")


def cmd_check_weights(cfg, args):
    """Verify that the detector weights are the trained SKU-110K model (never the pretrained file)."""
    from .train import inspect_checkpoint

    info = inspect_checkpoint(cfg, args.weights)
    for name, ok in info["checks"].items():
        print(f"  [{'OK' if ok else 'FAIL'}] {name}")
    print(f"weights: {info['path']} ({info['size_mb']} MB, sha256 {info['sha256'][:16]}...)")
    print(f"trained on: {info['train_data']} | epochs: {info['epochs_trained']} | hours: "
          f"{info['training_hours_from_history']} | VALIDATION mAP@0.5: {info['validation_map50']}")
    if not info["verified"]:
        raise SystemExit("NOT the trained SKU-110K detector - do not use these weights")
    print("verified: this is the trained SKU-110K detector")


def cmd_adopt(cfg, args):
    """Re-use indexes, caches and (verified) validation tuning from another folder, e.g. a Drive download."""
    from .adopt import adopt

    report = adopt(cfg, args.source, tuning=not args.no_tuning)
    print("adoption report appended to results/adoption.json")
    if args.no_tuning:
        return
    status = report["tuning"]["status"]
    print("tuning: " + status + ("" if status == "adopted" else "  ->  run `python -m shelfaudit tune`"))


def cmd_pack(cfg, args):
    """Bundle results, tuned settings, the main gallery index and the checkpoint record into one zip."""
    import zipfile

    from .config import REPO_ROOT

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    results, main = path_of(cfg, "results_dir"), cfg["recognition"]["method"]
    sources = [(results, "results"), (path_of(cfg, "index_dir") / main, f"artifacts/index/{main}")]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        tuned = Path(cfg["_config_path"]).with_name("tuned.yaml")
        if tuned.exists():
            z.write(tuned, "configs/tuned.yaml")
        for base, arc in sources:
            for f in sorted(base.rglob("*")) if base.exists() else []:
                if f.is_file():
                    z.write(f, f"{arc}/{f.relative_to(base).as_posix()}")
        if args.with_weights and path_of(cfg, "detector_weights").exists():
            z.write(path_of(cfg, "detector_weights"), "artifacts/detector/sku110k_yolo11s.pt")
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB)")


def cmd_demo(cfg, args):
    """C11: launch the live demo (Gradio)."""
    from .app import launch

    launch(cfg)


# --------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="shelfaudit", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="config file (default: configs/default.yaml)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. --set detector.infer.conf=0.3 (repeatable)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="convert GP-180 annotations/planograms (run once after download)")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("splits", help="verify (default) or create (--make) the fixed split lists")
    p.add_argument("--make", action="store_true", help="create the lists (done once, before any tuning)")
    p.add_argument("--force", action="store_true", help="overwrite existing lists")
    p.add_argument("--sku110k-root", default=None, help="SKU-110K folder, to draw the test subset")
    p.set_defaults(func=cmd_splits)

    method_help = "recognition method (repeatable); default: the main method / every built index"
    p = sub.add_parser("index", help="build the gallery index from the reference images")
    p.add_argument("--method", action="append", help=method_help)
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("add-sku", help="F6: index one reference image so the product becomes recognisable")
    p.add_argument("sku", help="SKU id, e.g. Food/Tea/44")
    p.add_argument("--image", help="reference image (default: the dataset image of that SKU)")
    p.add_argument("--method", action="append", help=method_help)
    p.set_defaults(func=cmd_add_sku)

    p = sub.add_parser("enroll", help="REMEMBER many products at once: one photo per product, file name = product id")
    p.add_argument("folder", help="folder with one photo per product, e.g. parle_g.jpg, lux_soap.png")
    p.add_argument("--prefix", default="My/", help="prefix of the new product ids (default: My/)")
    p.add_argument("--method", action="append", help="recognition method (repeatable); default: the main method")
    p.set_defaults(func=cmd_enroll)

    p = sub.add_parser("remove-sku", help="remove products from the gallery index")
    p.add_argument("sku", nargs="+", help="one or more SKU ids")
    p.add_argument("--method", action="append", help=method_help)
    p.set_defaults(func=cmd_remove_sku)

    p = sub.add_parser("list-skus", help="list the SKU ids in the gallery index")
    p.add_argument("--contains", help="only ids containing this text")
    p.add_argument("--method", action="append", help=method_help)
    p.set_defaults(func=cmd_list_skus)

    p = sub.add_parser("audit", help="audit a shelf image against a planogram (annotated image + JSON + CSV)")
    p.add_argument("image_id", nargs="?", help="GP-180 image id such as s2_10 (uses its image and planogram)")
    p.add_argument("--image", help="path of any shelf photo")
    p.add_argument("--planogram", help="planogram JSON file (overrides the dataset planogram)")
    p.add_argument("--out", default="outputs", help="output folder")
    p.add_argument("--gt-boxes", action="store_true", help="use the annotated boxes instead of the detector")
    p.add_argument("--no-history", action="store_true", help="do not log this audit in the audit history")
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("history", help="REVIEW the dated audit history (demo and `audit` runs), totals per day")
    p.add_argument("--last", type=int, default=15, help="how many of the latest audits to list (default 15)")
    p.set_defaults(func=cmd_history)

    p = sub.add_parser("inject", help="F5: create a violation-injected planogram with known answers")
    p.add_argument("image_id", nargs="?", help="GP-180 image id whose planogram is edited")
    p.add_argument("--planogram", help="planogram JSON file to edit instead")
    p.add_argument("--out", required=True, help="output planogram file (.json); a .truth.json is written next to it")
    p.add_argument("--seed", default=None, help="seed of this injection (default: derived from the config seed)")
    p.add_argument("--gallery-catalogue", action="store_true",
                   help="allow inserted products from the whole gallery when the planogram has too few SKUs")
    p.set_defaults(func=cmd_inject)

    p = sub.add_parser("prepare-sku110k", help="download + convert SKU-110K (needed for training and A1 only)")
    p.add_argument("--test-only", action="store_true",
                   help="keep only the fixed 600-image test subset (enough for A1; the archive is still streamed)")
    p.set_defaults(func=cmd_prepare_sku110k)

    p = sub.add_parser("train", help="F1: fine-tune the detector on SKU-110K (GPU, <= 2 h)")
    p.add_argument("--force", action="store_true", help="train even if trained weights already exist")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("check-weights", help="verify the detector file is the trained SKU-110K model")
    p.add_argument("--weights", default=None, help="file to check (default: paths.detector_weights)")
    p.set_defaults(func=cmd_check_weights)

    p = sub.add_parser("adopt", help="re-use indexes, caches and verified tuning from another folder (Drive copy)")
    p.add_argument("--from", dest="source", required=True, help="folder that contains artifacts/, results/, tuned.yaml")
    p.add_argument("--no-tuning", action="store_true", help="adopt indexes and caches only")
    p.set_defaults(func=cmd_adopt)

    p = sub.add_parser("pack", help="zip results + tuned settings + main gallery index for submission")
    p.add_argument("--out", default="outputs/local_outputs.zip")
    p.add_argument("--with-weights", action="store_true", help="also include the detector weights (19 MB)")
    p.set_defaults(func=cmd_pack)

    p = sub.add_parser("tune", help="choose thresholds on the validation split -> configs/tuned.yaml")
    p.add_argument("--skip-local", action="store_true", help="skip the slow ORB baseline")
    p.add_argument("--methods", help="comma list of recognition methods (default: all)")
    p.add_argument("--force", action="store_true", help="redo tuning even if it is current")
    p.set_defaults(func=cmd_tune)

    p = sub.add_parser("evaluate", help="reproduce every reported number on the test split")
    p.add_argument("--stages", default="all",
                   help="comma list of: recognition, detector, compliance, failures, examples, latency, figures "
                        "(default: all)")
    p.add_argument("--allow-untuned", action="store_true", help="evaluate even if tuning is not current")
    p.add_argument("--skip-done", action="store_true",
                   help="skip stages whose result file already exists (resume after a disconnect)")
    p.add_argument("--skip-local", action="store_true", help="skip the slow ORB baseline")
    p.add_argument("--methods", help="comma list of recognition methods (default: all)")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("demo", help="C11: launch the live demo in the browser")
    p.set_defaults(func=cmd_demo)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    args.func(cfg, args)
