"""Build the two final archives (audit, 2026-11-15).

* D:/CV/final_submission_outputs.zip  - shareable with the course staff: code (+ .git history), configs, splits,
  docs, results_v2 metrics/tables/charts, trained weights, main gallery index (embeddings, no images),
  audit documents, logs.  NO dataset images or crops/copies of them.
* D:/CV/final_private_evidence.zip    - dataset-DERIVED images needed as evidence (failure crops, annotated
  examples, SKU-110K prediction mosaics, viva outputs).  Academic use only; never publish.
Writes MANIFEST.txt into each archive.  Run with -I.
"""
import hashlib
import os
import time
import zipfile
from pathlib import Path

CV = Path(os.environ.get("CSE437_CV", r"D:\CV"))           # project folder (was E:\CV until 2026-11-24)
REPO = CV / "cse437-p5-shelf-audit"
WORK = CV / "work"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
SKIP_DIRS = {"__pycache__", ".pytest_cache", "data", "runs", "outputs", "artifacts"}


def dataset_derived(p: Path) -> bool:
    """Images that show dataset photos (as opposed to charts we drew), incl. the full report that embeds them."""
    s = p.as_posix()
    if "/figures_private/" in s or p.name in ("CSE437_P5_IEEE_Report.docx", "CSE437_P5_IEEE_Report.pdf"):
        return True
    if p.suffix.lower() in (".mp4", ".webm"):                    # the demo video shows dataset shelf photos
        return True
    if p.suffix.lower() not in IMAGE_EXT:
        return False
    return any(k in s for k in ("/examples/", "/failures/", "/viva/")) or (
        "/sku110k_test/" in s and p.name.startswith("val_batch"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build(out: Path, entries, title):
    manifest = [f"{title}", f"built {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for src, arc in entries:
            z.write(src, arc)
            manifest.append(f"{arc}  {src.stat().st_size}  sha256 {sha(src)[:16]}")
        z.writestr("MANIFEST.txt", "\n".join(manifest) + "\n")
    print(out, f"{out.stat().st_size / 1e6:.1f} MB", len(entries), "files")


public, private = [], []
# code repository (incl. .git history, excluding generated data)
for f in sorted(REPO.rglob("*")):
    rel = f.relative_to(REPO)
    if f.is_file() and not (set(rel.parts) & SKIP_DIRS) and rel.parts[0] != "venv" and \
            not (rel.parts[0] == "configs" and rel.name == "local.yaml"):
        public.append((f, f"code/{rel.as_posix()}"))
public.append((REPO / "configs" / "local.yaml", "code/configs/local.yaml.used_on_this_pc"))
# results v2 (official) + v1 summary for comparison
for f in sorted((WORK / "results_v2").rglob("*")):
    if f.is_file():
        (private if dataset_derived(f) else public).append((f, f"results_v2/{f.relative_to(WORK / 'results_v2').as_posix()}"))
for name in ("summary.md", "summary.json", "compliance.json", "detector.json", "run_identity.json"):
    public.append((WORK / "results" / name, f"results_v1_before_audit_fixes/{name}"))
# audit documents, scripts, reproduction, viva text outputs
for f in sorted((WORK / "audit").rglob("*")):
    if f.is_file():
        (private if dataset_derived(f) else public).append((f, f"audit/{f.relative_to(WORK / 'audit').as_posix()}"))
for f in (WORK / "LOCAL_RUN_REPORT.md", WORK / "tuned.yaml"):
    public.append((f, f.name))
for f in sorted((WORK / "logs").glob("*")):
    if f.is_file():
        public.append((f, f"logs/{f.name}"))
# IEEE report: public = text + charts + public docx/pdf (Fig. 6 omitted); private = full docx/pdf + failure montage
REP = WORK / "report"
for f in (REP / "CSE437_P5_IEEE_Report.md", REP / "CSE437_P5_IEEE_Report.tex",
          REP / "public" / "CSE437_P5_IEEE_Report_public.tex",
          REP / "public" / "CSE437_P5_IEEE_Report_public.docx", REP / "public" / "CSE437_P5_IEEE_Report_public.pdf"):
    public.append((f, f"report/{f.name}"))
for f in sorted((REP / "figures").glob("*.png")):
    public.append((f, f"report/figures/{f.name}"))
for f in sorted((REP / "build").glob("*")):
    if f.is_file() and f.suffix in (".py", ".ps1", ".json"):
        public.append((f, f"report/build/{f.name}"))
for f in (REP / "CSE437_P5_IEEE_Report.docx", REP / "CSE437_P5_IEEE_Report.pdf"):
    private.append((f, f"report_full/{f.name}"))
for f in sorted((REP / "figures_private").glob("*.png")):
    private.append((f, f"report_full/figures_private/{f.name}"))
# backup demo video (recorded 2026-12-07; shows dataset shelf photos -> private)
for f in sorted((WORK / "demo_video").glob("*.mp4")) if (WORK / "demo_video").exists() else []:
    private.append((f, f"demo_video/{f.name}"))
# C3 training record (reconstructed from the checkpoint)
for f in sorted((WORK / "runs" / "detector").glob("*")):
    if f.is_file():
        public.append((f, f"training_record/{f.name}"))
# trained detector + main gallery index (embeddings only)
public.append((CV / "sku110k_yolo11s.pt", "artifacts/detector/sku110k_yolo11s.pt"))
for f in sorted((WORK / "artifacts" / "index" / "fusion").glob("*")):
    public.append((f, f"artifacts/index/fusion/{f.name}"))

public = [(s, a) for s, a in public if "__pycache__" not in s.parts and s.suffix != ".pyc"
          and not a.startswith("audit/viva/index/")]                       # duplicate of artifacts/index (viva copy)
assert not any(dataset_derived(src) for src, _ in public)
build(CV / "final_submission_outputs.zip", public,
      "CSE437 P5 final outputs (no dataset images). Official results: results_v2/. Audit: audit/FINAL_COMPLIANCE_MATRIX.md")
build(CV / "final_private_evidence.zip", private,
      "CSE437 P5 PRIVATE evidence: images derived from Grocery Products / GP-180 / SKU-110K "
      "(academic research use only - do NOT publish or commit)")
