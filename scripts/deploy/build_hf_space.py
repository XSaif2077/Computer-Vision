"""Assemble - and on request publish - the Hugging Face Space of the public online demo.

    python scripts/deploy/build_hf_space.py                          # build into <CSE437_CV>/hf_space
    python scripts/deploy/build_hf_space.py --publish OWNER/NAME     # build, then upload to that Space

The Space holds `deploy/hf_space/*` (entry point, Space card, requirements), the `shelfaudit` package,
`configs/default.yaml` + `configs/tuned.yaml`, the trained detector and the main gallery index (embeddings and
colour descriptors only).  It never holds a dataset image (C14): the build stops if an image, video, document or
archive file would be included.  The gallery must be the full evaluated index (3,286 products), not a demo copy.

Publishing needs a Hugging Face WRITE token that the owner stored once with `hf auth login` (or
``python -c "from huggingface_hub import login; login()"``); this script never asks for, stores or prints a token.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from shelfaudit.config import load_config, path_of  # noqa: E402

CV = Path(os.environ.get("CSE437_CV", "D:/CV"))
MARKER = ".shelfaudit_space"           # marks a folder made by this script; only such a folder is ever replaced
FORBIDDEN = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff", ".mp4", ".avi", ".mov", ".mkv",
             ".pdf", ".doc", ".docx", ".ppt", ".pptx", ".zip", ".7z", ".tar", ".gz"}
FULL_GALLERY = 3286
SPACE_FILES = ("app.py", "README.md", "requirements.txt", "packages.txt")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_identity() -> str:
    """Commit of the repository the Space is built from (and whether there are uncommitted changes)."""
    try:
        run = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True,  # noqa: E731
                                        check=True).stdout.strip()
        return run("rev-parse", "--short", "HEAD") + (" + uncommitted changes" if run("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown commit"


def build(out: Path, github_url: str | None) -> list[Path]:
    cfg = load_config()
    method = cfg["recognition"]["method"]
    index_name = cfg["recognition"]["methods"][method].get("index", method)
    index = path_of(cfg, "index_dir") / index_name
    weights = path_of(cfg, "detector_weights")
    for needed in (weights, index / "index.npz", index / "meta.json"):
        if not needed.exists():
            sys.exit(f"missing {needed} - check paths.detector_weights and paths.index_dir (configs/local.yaml)")
    meta = json.loads((index / "meta.json").read_text(encoding="utf-8"))
    if meta.get("products") != FULL_GALLERY:
        sys.exit(f"{index} holds {meta.get('products')} products, not the full evaluated gallery of {FULL_GALLERY}")

    if out.exists():
        if any(out.iterdir()) and not (out / MARKER).exists():
            sys.exit(f"{out} is not empty and was not made by this script - choose another --out")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / MARKER).write_text("made by scripts/deploy/build_hf_space.py - replaced by every build\n", encoding="utf-8")

    for name in SPACE_FILES:
        shutil.copy2(REPO / "deploy" / "hf_space" / name, out / name)
    readme = (out / "README.md").read_text(encoding="utf-8")
    links = f"Source code, report and documentation: <{github_url}>" if github_url else ""
    (out / "README.md").write_text(readme.replace("PROJECT_LINKS", links), encoding="utf-8", newline="\n")
    shutil.copytree(REPO / "shelfaudit", out / "shelfaudit", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (out / "configs").mkdir()
    for name in ("default.yaml", "tuned.yaml"):
        shutil.copy2(REPO / "configs" / name, out / "configs" / name)
    (out / "assets" / "index" / index_name).mkdir(parents=True)
    shutil.copy2(weights, out / "assets" / "sku110k_yolo11s.pt")
    for name in ("index.npz", "meta.json"):
        shutil.copy2(index / name, out / "assets" / "index" / index_name / name)

    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != MARKER)
    bad = [p.relative_to(out).as_posix() for p in files if p.suffix.lower() in FORBIDDEN]
    if bad:
        shutil.rmtree(out)
        sys.exit("refusing to build - these files must not be published (C14): " + ", ".join(bad))
    lines = [f"# Hugging Face Space built from repository commit {git_identity()}",
             f"# gallery: {meta['products']} products, recognition method `{method}`; no dataset images", ""]
    lines += [f"{sha256(p)}  {p.stat().st_size:>11}  {p.relative_to(out).as_posix()}" for p in files]
    (out / "MANIFEST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return files + [out / "MANIFEST.txt"]


def publish(out: Path, repo_id: str) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    try:
        user = api.whoami()["name"]
    except Exception as error:                               # no token stored, or an invalid one
        sys.exit(f"not signed in to Hugging Face ({type(error).__name__}) - store a WRITE token first (see the top "
                 "of this script), then run it again")
    repo_id = repo_id if "/" in repo_id else f"{user}/{repo_id}"
    api.create_repo(repo_id, repo_type="space", space_sdk="gradio", private=False, exist_ok=True)
    api.upload_folder(folder_path=str(out), repo_id=repo_id, repo_type="space", ignore_patterns=[MARKER],
                      commit_message=f"Deploy the shelf-audit demo (repository {git_identity()})")
    return f"https://huggingface.co/spaces/{repo_id}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=CV / "hf_space", help="build folder (default: %(default)s)")
    parser.add_argument("--github-url", default=None, help="code repository shown on the Space page")
    parser.add_argument("--publish", metavar="OWNER/NAME", default=None,
                        help="upload the built folder to this public Space (needs a stored Hugging Face token)")
    args = parser.parse_args()
    files = build(args.out.resolve(), args.github_url)
    total = sum(p.stat().st_size for p in files)
    print(f"built {args.out.resolve()}: {len(files)} files, {total / 1e6:.1f} MB, no dataset images")
    if args.publish:
        print(f"published: {publish(args.out.resolve(), args.publish)}")


if __name__ == "__main__":
    main()
