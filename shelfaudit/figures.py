"""Report figures, drawn from ``results/*.json`` and ``results/recognition_details/`` (no model runs).

``python -m shelfaudit evaluate --stages figures`` rebuilds them at any time.  Output:
``results/figures/*.png`` (300 dpi, white background, one y-axis per chart).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import path_of

# validated categorical palette, used in this fixed order (never cycled); text in ink colours
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "legend.frameon": False,
        "lines.linewidth": 2.0,
    })
    return plt


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _save(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path.name


def open_set_curves(rec: dict, main: str, out: Path) -> str | None:
    plt = _plt()
    methods = [m for m in ("orb", "resnet50", "dinov2", "clip", main) if m in rec and rec[m].get("open_set_curve")]
    if not methods:
        return None
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for colour, method in zip(SERIES, methods):
        pts = rec[method]["open_set_curve"]
        ax.plot([p["drop_pp"] for p in pts], [p["rejected_pct"] for p in pts], color=colour, label=method,
                linewidth=2.4 if method == main else 1.6)
        o = rec[method]["open_set"]
        ax.plot([o["known_top1_drop_pp"]], [o["unknown_rejected_pct"]], "o", color=colour, markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.axvline(5, color=INK_2, linewidth=0.8, linestyle="--")
    ax.axhline(70, color=INK_2, linewidth=0.8, linestyle="--")
    ax.text(5.3, 3, "A4: drop <= 5 pp", color=INK_2, fontsize=7)
    ax.text(0.3, 72, "A4: >= 70 % rejected", color=INK_2, fontsize=7)
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 100)
    ax.set_xlabel("known-product top-1 drop (percentage points)")
    ax.set_ylabel("unknown crops rejected (%)")
    ax.set_title("Open-set trade-off, test split (dot = validation threshold)", fontsize=8, color=INK, loc="left")
    ax.legend(fontsize=7, loc="lower right")
    return _save(fig, out / "open_set_curves.png")


def open_set_histogram(details: Path, threshold: float, main: str, out: Path) -> str | None:
    if not details.exists():
        return None
    plt = _plt()
    d = np.load(details)
    conf, unknown = d["heldout_conf"], d["heldout_is_unknown"]
    finite = np.isfinite(conf)
    if not finite.any():
        return None
    bins = np.linspace(np.min(conf[finite]), np.max(conf[finite]), 40)
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.hist(conf[finite & ~unknown], bins=bins, color=SERIES[0], alpha=0.75, label="known products", rwidth=0.9)
    ax.hist(conf[finite & unknown], bins=bins, color=SERIES[1], alpha=0.75, label="unknown (held-out) products",
            rwidth=0.9)
    ax.axvline(threshold, color=INK, linewidth=1.0, linestyle="--")
    ax.text(threshold, ax.get_ylim()[1] * 0.92, " threshold", color=INK, fontsize=7)
    ax.set_xlabel(f"open-set confidence ({main})")
    ax.set_ylabel("test crops")
    ax.legend(fontsize=7)
    return _save(fig, out / "open_set_histogram.png")


def recognition_methods(rec: dict, latency: dict | None, out: Path) -> str | None:
    plt = _plt()
    methods = list(rec)
    if not methods:
        return None
    x = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(max(4.2, 0.6 * len(methods) + 1.5), 3.0))
    width = 0.38
    ax.bar(x - width / 2 - 0.01, [rec[m]["top1_pct"] for m in methods], width, color=SERIES[0], label="top-1")
    ax.bar(x + width / 2 + 0.01, [rec[m]["top5_pct"] for m in methods], width, color=SERIES[2], label="top-5")
    ax.axhline(65, color=SERIES[0], linewidth=0.8, linestyle="--")
    ax.axhline(85, color=SERIES[2], linewidth=0.8, linestyle="--")
    ax.set_xticks(x, methods, rotation=30, ha="right", fontsize=7)
    ax.set_ylim(0, 100)
    ax.set_ylabel("accuracy, test crops (%)")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
    return _save(fig, out / "recognition_methods.png")


def detector_modes(det: dict | None, tuning: dict | None, out: Path) -> str | None:
    plt = _plt()
    sku = (det or {}).get("sku110k_mode_ablation") or {}
    gp = ((tuning or {}).get("detector_mode") or {}).get("validation") or {}
    labels = [k for k in sku if k in gp] or list(sku) or list(gp)
    if not labels:
        return None
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    width = 0.38
    if sku:
        ax.bar(x - width / 2 - 0.01, [100 * sku.get(k, {}).get("ap50", 0) for k in labels], width, color=SERIES[0],
               label="SKU-110K test AP@0.5 (x100)")
    if gp:
        ax.bar(x + width / 2 + 0.01, [gp.get(k, {}).get("recall_pct", 0) for k in labels], width, color=SERIES[1],
               label="GP-180 validation recall (%)")
    ax.set_xticks(x, labels, rotation=25, ha="right", fontsize=7)
    ax.set_ylim(0, 100)
    ax.set_ylabel("score")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=2)
    ax.set_title("Detector inference modes: dense shelves vs. close-ups", fontsize=8, loc="left")
    return _save(fig, out / "detector_modes.png")


def compliance_confusion(comp: dict | None, out: Path) -> str | None:
    if not comp:
        return None
    variant = comp.get("full_pipeline") or comp.get("oracle_boxes")
    confusion = variant.get("confusion") if variant else None
    if not confusion:
        return None
    plt = _plt()
    kinds = ["unchanged", "swap", "insert", "remove"]
    reported = ["correct", "misplaced", "missing", "unknown", "extra", "not reported"]
    matrix = np.zeros((len(kinds), len(reported)))
    for key, count in confusion.items():
        kind, status = key.split(" -> ")
        if kind in kinds and status in reported:
            matrix[kinds.index(kind), reported.index(status)] += count
    share = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    for i in range(len(kinds)):
        for j in range(len(reported)):
            if matrix[i, j]:
                ax.text(j, i, f"{int(matrix[i, j])}", ha="center", va="center", fontsize=7,
                        color="white" if share[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(reported)), reported, fontsize=7, rotation=20)
    ax.set_yticks(range(len(kinds)), kinds, fontsize=7)
    ax.set_xlabel("reported status")
    ax.set_ylabel("injected edit")
    return _save(fig, out / "compliance_confusion.png")


def latency_breakdown(lat: dict | None, out: Path) -> str | None:
    if not lat:
        return None
    devices = [d for d in ("gpu", "cpu") if f"pipeline_{d}" in lat]
    if not devices:
        return None
    plt = _plt()
    parts = ["detect_ms", "recognise_ms", "align_ms"]
    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    for d_index, device in enumerate(devices):
        left = 0.0
        for colour, part in zip(SERIES, parts):
            value = lat[f"pipeline_{device}"]["breakdown_mean_ms"][part] / 1000
            ax.barh(d_index, value, left=left, color=colour, edgecolor=SURFACE, linewidth=1.0,
                    label=part.replace("_ms", "") if d_index == 0 else None)
            left += value
        ax.text(left, d_index, f"  mean {lat[f'pipeline_{device}']['mean_ms'] / 1000:.2f} s, "
                               f"p95 {lat[f'pipeline_{device}']['p95_ms'] / 1000:.2f} s", va="center", fontsize=7)
    ax.set_yticks(range(len(devices)), [lat["hardware"].get("gpu", "GPU") if d == "gpu" else "CPU" for d in devices],
                  fontsize=7)
    ax.set_xlabel("seconds per shelf image")
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.35))
    return _save(fig, out / "latency_breakdown.png")


def category_confusion(details: Path, out: Path) -> str | None:
    if not details.exists():
        return None
    d = np.load(details)
    if "top5" not in d:
        return None
    plt = _plt()
    truth = [s.rsplit("/", 1)[0].replace("Food/", "") for s in d["labels"]]
    predicted = [s.rsplit("/", 1)[0].replace("Food/", "") for s in d["top5"][:, 0]]
    categories = sorted(set(truth))
    index = {c: i for i, c in enumerate(categories)}
    matrix = np.zeros((len(categories), len(categories) + 1))
    for t, p in zip(truth, predicted):
        matrix[index[t], index.get(p, len(categories))] += 1
    share = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(categories) + 1), categories + ["other"], rotation=90, fontsize=6)
    ax.set_yticks(range(len(categories)), categories, fontsize=6)
    ax.set_xlabel("category of the top-1 product")
    ax.set_ylabel("true category")
    return _save(fig, out / "recognition_category_confusion.png")


def make_all(cfg: dict) -> list[str]:
    results = path_of(cfg, "results_dir")
    out = results / "figures"
    main = cfg["recognition"]["method"]
    rec = _load(results / "recognition.json") or {}
    made = [
        open_set_curves(rec, main, out) if rec else None,
        open_set_histogram(results / "recognition_details" / f"{main}_gp180_test.npz",
                           rec.get(main, {}).get("open_set", {}).get("threshold", 0.0), main, out) if rec else None,
        recognition_methods(rec, _load(results / "latency.json"), out) if rec else None,
        detector_modes(_load(results / "detector.json"), _load(results / "tuning_validation.json"), out),
        compliance_confusion(_load(results / "compliance.json"), out),
        latency_breakdown(_load(results / "latency.json"), out),
        category_confusion(results / "recognition_details" / f"{main}_gp180_test.npz", out),
    ]
    return [m for m in made if m]
