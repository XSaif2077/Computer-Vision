"""Report figures.
* figures/architecture.png      - system pipeline diagram (no dataset content)
* figures/training_curves.png   - copy of <CSE437_CV>/work/runs/detector/training_curves_from_checkpoint.png
* figures/*.png from results_v2 - charts only (no dataset content)
* figures_private/failure_cases.png - 12 GENUINE failure images from results_v2/failures (dataset-derived:
  academic use only; kept out of the public archive)
"""
import os
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image

W = Path(os.environ.get("CSE437_CV", r"D:\CV")) / "work"   # project folder (was E:\CV until 2026-11-24)
REP = Path(os.environ.get("CSE437_REPORT_DIR", W / "report"))
FIG, PRIV = REP / "figures", REP / "figures_private"
FIG.mkdir(parents=True, exist_ok=True); PRIV.mkdir(parents=True, exist_ok=True)
R2 = W / "results_v2"
INK, INK2, SURF, S1, S2, S3 = "#0b0b0b", "#52514e", "#fcfcfb", "#2a78d6", "#eb6834", "#1baf7a"

for name in ("recognition_methods.png", "open_set_curves.png", "compliance_confusion.png"):
    shutil.copy2(R2 / "figures" / name, FIG / name)
shutil.copy2(W / "runs" / "detector" / "training_curves_from_checkpoint.png", FIG / "training_curves.png")

# ---------------------------------------------------------------- architecture diagram
fig, ax = plt.subplots(figsize=(7.0, 2.05), dpi=220, facecolor=SURF)
ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis("off")
stages = [("Shelf photo\n+ planogram JSON", INK2), ("F1 detector\nYOLO11s (1 class)\nmultiscale 320+640", S1),
          ("Crops", INK2), ("F2 retrieval\nDINOv2 + CLIP\n+ colour, k-NN", S1), ("F3 open set\nmargin rule\nthreshold (val)", S1),
          ("F4 rows (chain)\n+ Needleman-\nWunsch alignment", S1), ("F7 report\nimage, JSON, CSV\ncompliance %", S3)]
w, gap, y = 12.9, 1.45, 13
for i, (text, colour) in enumerate(stages):
    x = 0.6 + i * (w + gap)
    ax.add_patch(FancyBboxPatch((x, y), w, 13, boxstyle="round,pad=0.3,rounding_size=1.2", fc="white", ec=colour, lw=1.4))
    ax.text(x + w / 2, y + 6.5, text, ha="center", va="center", fontsize=4.9, color=INK)
    if i < len(stages) - 1:
        ax.annotate("", (x + w + gap - 0.2, y + 6.5), (x + w + 0.3, y + 6.5),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1))
ax.add_patch(FancyBboxPatch((40, 1.2), 32, 7.6, boxstyle="round,pad=0.3,rounding_size=1.2", fc="white", ec=S2, lw=1.4))
ax.text(56, 5, "Gallery index: 1 studio image / product\n(+4 synthetic views); F6 add-sku = 1 row", ha="center",
        va="center", fontsize=5.0, color=INK)
ax.annotate("", (51.5, 12.6), (51.5, 9.2), arrowprops=dict(arrowstyle="-|>", color=S2, lw=1))
ax.add_patch(FancyBboxPatch((75, 1.2), 24, 7.6, boxstyle="round,pad=0.3,rounding_size=1.2", fc="white", ec=S2, lw=1.4))
ax.text(87, 5, "F5 seeded violation injection\n(edits planogram, 10-20 %)", ha="center", va="center", fontsize=5.0, color=INK)
ax.annotate("", (80, 12.6), (80, 9.2), arrowprops=dict(arrowstyle="-|>", color=S2, lw=1))
fig.savefig(FIG / "architecture.png", facecolor=SURF, bbox_inches="tight", pad_inches=0.02)
plt.close(fig)

# ---------------------------------------------------------------- failure montage (private)
F = R2 / "failures"
rows = [
    ("Recognition - near-identical variant (99 test crops). Fix: OCR of package text or SIFT/RANSAC re-ranking of top candidates",
     ["recognition_s2_17_4.jpg", "recognition_s2_17_1.jpg"]),
    ("Recognition - large appearance gap (29). Fix: more realistic synthetic views (reflections, curvature, occlusion)",
     ["recognition_s2_136_2.jpg", "recognition_s2_8_8.jpg"]),
    ("Open set - unknown accepted as a sibling (80 of 134 unknown crops). Fix: geometric verification / sibling-aware calibration",
     ["openset_s2_129_0.jpg", "openset_s2_3_15.jpg"]),
    ("Open set - known product rejected (23). Fix: per-product thresholds learned from synthetic views",
     ["openset_s2_3_1.jpg", "openset_s5_55_1.jpg"]),
    ("Detection - localisation (13), cut by border (5), missed (1). Fix: tiled / smaller-scale inference; ignore border facings",
     ["detection_s5_37_171_1641.jpg", "detection_s1_14_2643_1282.jpg", "detection_s3_252_2229_0.jpg",
      "detection_s2_136_1325_2912.jpg"]),
]
fig = plt.figure(figsize=(7.0, 9.3), dpi=200, facecolor="white")
gs = fig.add_gridspec(len(rows), 4, hspace=0.32, wspace=0.04)
for r, (title, files) in enumerate(rows):
    spans = [(0, 2), (2, 4)] if len(files) == 2 else [(c, c + 1) for c in range(4)]
    for (a, b), name in zip(spans, files):
        ax = fig.add_subplot(gs[r, a:b]); ax.imshow(Image.open(F / name)); ax.axis("off")
    fig.text(0.5, gs[r, 0].get_position(fig).y1 + 0.006, f"({chr(97 + r)}) {title}", ha="center", va="bottom",
             fontsize=6.4, color=INK, weight="bold")
fig.savefig(PRIV / "failure_cases.png", bbox_inches="tight", pad_inches=0.03)
plt.close(fig)
print("figures:", sorted(p.name for p in FIG.iterdir()), "| private:", sorted(p.name for p in PRIV.iterdir()))

