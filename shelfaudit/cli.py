"""Command line interface:  python -m shelfaudit <command> [options]

Run ``python -m shelfaudit --help`` for the list of commands.
"""
from __future__ import annotations

import argparse
import json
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
    for name, digest in hashes.items():
        print(f"  {digest}  {name}")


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
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    args.func(cfg, args)
