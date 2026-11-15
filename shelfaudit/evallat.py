"""Latency measurements (A6, C9): mean and 95th percentile over >= 100 runs after warm-up, model loading excluded."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch

from . import data
from .config import path_of
from .features import crop_box, load_rgb
from .metrics import latency_stats
from .splits import load_split


def hardware() -> dict:
    """Exact hardware the numbers were measured on (C3: "report exact hardware")."""
    import os
    import platform

    info = {"cpu": platform.processor() or platform.machine(), "cpu_cores": os.cpu_count(),
            "torch": torch.__version__, "python": platform.python_version()}
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            names = [line.split(":", 1)[1].strip() for line in f if line.startswith("model name")]
        if names:
            info["cpu"] = names[0]
    except OSError:
        pass
    if platform.system() == "Windows":
        try:
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            info["cpu"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1)
    return info


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()          # wait for the GPU so the timer measures finished work


def on_device(cfg: dict, device: str) -> dict:
    """Copy of the config that forces detector and recognizer onto one device (``cpu`` or ``0``)."""
    other = copy.deepcopy(cfg)
    other["detector"]["infer"]["device"] = device
    other["recognition"]["device"] = "cuda" if device == "0" else "cpu"
    if device == "cpu":                                   # the CPU run uses its own (smaller) number of runs
        other["eval"]["latency_runs"] = int(cfg["eval"].get("latency_runs_cpu", cfg["eval"]["latency_runs"]))
    return other


def pipeline_latency(cfg: dict, split: str = "gp180_test") -> dict:
    """Full audit (detect + recognise + rows + alignment) per shelf image, images cycled from ``split``."""
    from .pipeline import ShelfAuditor

    auditor = ShelfAuditor(cfg)
    samples = []
    for image_id in load_split(cfg, split)[:25]:
        record = data.load_record(path_of(cfg, "prepared_dir"), image_id)
        samples.append((load_rgb(path_of(cfg, "grocery_root") / record["image"]), record["planogram"]))
    runs, warmup = int(cfg["eval"]["latency_runs"]), int(cfg["eval"]["latency_warmup"])
    times, parts = [], {"detect_ms": [], "recognise_ms": [], "align_ms": []}
    for i in range(warmup + runs):
        image, planogram = samples[i % len(samples)]
        _sync()
        start = time.perf_counter()
        report = auditor.audit(image, planogram)
        _sync()
        if i >= warmup:
            times.append(1000 * (time.perf_counter() - start))
            for key in parts:
                parts[key].append(report["timing"][key])
    return {**latency_stats(times), "breakdown_mean_ms": {k: round(float(np.mean(v)), 1) for k, v in parts.items()},
            "detections_per_image": round(float(np.mean([len(auditor.observe(s[0])["observations"])
                                                         for s in samples[:5]])), 1)}


def crop_latency(cfg: dict, methods: list[str], split: str = "gp180_test") -> dict:
    """Recognition time of ONE crop (batch size 1) against the full gallery, per method."""
    from .evalrec import ready_recognizer

    record = data.load_record(path_of(cfg, "prepared_dir"), load_split(cfg, split)[0])
    image = load_rgb(path_of(cfg, "grocery_root") / record["image"])
    crops = [crop_box(image, o["box"]) for o in record["objects"]]
    runs, warmup = int(cfg["eval"]["latency_runs"]), int(cfg["eval"]["latency_warmup"])
    results = {}
    for method in methods:
        recognizer = ready_recognizer(cfg, method)
        n_runs = runs                       # C9: >= 100 timed runs for every method, the slow ORB baseline included
        times = []
        for i in range(warmup + n_runs):
            crop = crops[i % len(crops)]
            _sync()
            start = time.perf_counter()
            recognizer.analyse([crop])                      # ranking scores + open-set confidence
            _sync()
            if i >= warmup:
                times.append(1000 * (time.perf_counter() - start))
        results[method] = latency_stats(times)
    return results


def add_sku_latency(cfg: dict, repeats: int = 20) -> dict:
    """A6: time to index a new SKU from one reference image (model already loaded)."""
    from .evalrec import gallery_products, ready_recognizer

    recognizer = ready_recognizer(cfg, cfg["recognition"]["method"])
    products = gallery_products(cfg)
    skus = sorted(products)[:: max(1, len(products) // repeats)][:repeats]
    recognizer.add_sku(skus[0], products[skus[0]])                        # warm-up
    times = []
    for sku in skus:
        recognizer.remove_sku(sku)
        _sync()
        times.append(1000 * recognizer.add_sku(sku, products[sku]))       # the index is left exactly as it was
    return latency_stats(times)
