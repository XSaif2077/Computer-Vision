"""Re-plot the detector training curves from the per-epoch history stored INSIDE the checkpoint
(training_history_from_checkpoint.csv, extracted from E:/CV/sku110k_yolo11s.pt -> train_results).
These are not the original Colab plots (those were not downloaded); the numbers are the original ones.
  E:\\CV\\venv\\Scripts\\python.exe -I E:\\CV\\work\\runs\\detector\\plot_training_curves.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
rows = list(csv.DictReader(open(HERE / "training_history_from_checkpoint.csv", encoding="utf-8")))
ep = [int(float(r["epoch"])) for r in rows]
col = lambda k: [float(r[k]) for r in rows]

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"            # reference palette slots 1-3, fixed order
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 8.5, "axes.titleweight": "bold"})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.9), dpi=200, facecolor=SURF)


def panel(ax, series, title, ylabel):
    ax.set_facecolor(SURF)
    for name, values, colour in series:
        ax.plot(ep, values, color=colour, lw=2, marker="o", ms=3.5, label=name)
        ax.annotate(f"{name} {values[-1]:.3f}", (ep[-1], values[-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7, color=INK)
    ax.set_title(title, color=INK, loc="left")
    ax.set_xlabel("epoch"); ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(0.5, ep[-1] + 5.5); ax.set_xticks([1, 5, 9, 13, 17])
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=len(series))


panel(a, [("box", col("train/box_loss"), S1), ("cls", col("train/cls_loss"), S2), ("dfl", col("train/dfl_loss"), S3)],
      "(a) Training losses (SKU-110K train)", "loss")
panel(b, [("mAP@0.5", col("metrics/mAP50(B)"), S1), ("mAP@0.5:0.95", col("metrics/mAP50-95(B)"), S2)],
      "(b) Validation (SKU-110K val split)", "metric")
fig.tight_layout()
fig.savefig(HERE / "training_curves_from_checkpoint.png", facecolor=SURF)
print("saved", HERE / "training_curves_from_checkpoint.png")
