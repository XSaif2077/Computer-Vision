"""``tune`` and ``evaluate``: the two commands that produce every number of the report (C10).

* ``python -m shelfaudit tune``      looks ONLY at the validation split and writes ``configs/tuned.yaml``.
* ``python -m shelfaudit evaluate``  looks at the test split once and writes ``results/*.json`` and
  ``results/summary.md`` (the acceptance table A1-A6).

Stages that need the trained detector are skipped with a clear message when its weights are
missing, so the recognition part can be evaluated on a laptop without a GPU.
"""
from __future__ import annotations

import copy
import itertools
import json
import time

import torch

from . import evalcomp, evaldet, evalfail, evallat, evalrec
from .config import path_of, save_tuned
from .splits import verify_splits

F2_METHODS = ["orb", "resnet50", "dinov2", "clip", "fusion"]                     # (a) / (b) / (c) of requirement F2
ABLATION_METHODS = ["dinov2", "dinov2_colour", "dinov2_clip", "fusion_no_margin", "fusion_noaug", "fusion"]
TARGETS = {"A1": "SKU-110K test mAP@0.5 >= 0.80", "A2": "GP-180 test recall@IoU0.5 >= 85 %",
           "A3": "top-1 >= 65 % and top-5 >= 85 % (ground-truth crops)",
           "A4": ">= 70 % unknown rejected, known top-1 drop <= 5 pp",
           "A5": ">= 80 % injected violations detected, <= 10 % false alarms",
           "A6": "<= 5 s per image (T4), new SKU <= 30 s"}


def log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)


def has_detector(cfg: dict) -> bool:
    return path_of(cfg, "detector_weights").exists()


def _methods(cfg: dict, names: list[str], include_local: bool) -> list[str]:
    return [m for m in names if include_local or cfg["recognition"]["methods"][m]["type"] != "local"]


# =========================================================================== tune (validation only)
def _method_list(cfg: dict, methods: list[str] | None, skip_local: bool) -> list[str]:
    """Methods to process: the requested ones (default: all of F2 + ablations), main method always included."""
    names = list(methods) if methods else list(dict.fromkeys(F2_METHODS + ABLATION_METHODS))
    if cfg["recognition"]["method"] not in names:
        names.append(cfg["recognition"]["method"])
    return _methods(cfg, names, not skip_local)


def run_tune(cfg: dict, skip_local: bool = False, methods: list[str] | None = None) -> dict:
    verify_splits(cfg)
    results_dir = path_of(cfg, "results_dir")
    summary = {}

    # ---- 1) open-set threshold of every recognition method
    log("tuning open-set thresholds on the validation split ...")
    recognition = evalrec.tune_recognition(cfg, _method_list(cfg, methods, skip_local), log)
    save_tuned(cfg, {"recognition": {"open_set": {"thresholds": recognition["thresholds"]}}}, "open-set thresholds")
    summary["recognition"] = recognition

    # ---- 2) detector inference mode: best validation recall on GP-180
    from .pipeline import ShelfAuditor

    auditor = ShelfAuditor(cfg, evalrec.ready_recognizer(cfg, cfg["recognition"]["method"], log))
    detections = None
    conf_grid = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    if has_detector(cfg):
        from .detector import ProductDetector

        log("choosing the detector inference mode on GP-180 validation images ...")
        mode_results, best = {}, None
        for label, overrides in evaldet.INFERENCE_VARIANTS.items():
            detector = ProductDetector(evaldet.variant(cfg, **overrides))
            found = evaldet.gp180_detections(cfg, "gp180_val", detector, conf=min(conf_grid))
            recall = evaldet.gp180_recall(cfg, "gp180_val", found, conf=0.25)
            mode_results[label] = {k: recall[k] for k in ("recall_pct", "detections_per_image")}
            log(f"  {label}: recall {recall['recall_pct']:.1f} %, {recall['detections_per_image']} boxes/image")
            if best is None or recall["recall_pct"] > best[0]:      # highest validation recall wins
                best = (recall["recall_pct"], label, overrides, found)
        save_tuned(cfg, {"detector": {"infer": dict(best[2])}}, f"detector mode = {best[1]}")
        summary["detector_mode"] = {"chosen": best[1], "validation": mode_results}
        detections = best[3]
        auditor = ShelfAuditor(cfg, auditor.recognizer)
    else:
        log("detector weights missing -> compliance settings are tuned with ground-truth boxes only")

    # ---- 3) confidence threshold + planogram verification rule: injected violations on validation
    log("tuning the compliance settings with injected violations (validation) ...")
    observed_all = evalcomp.observe_split(cfg, auditor, "gp180_val", "detector" if detections else "gt", detections)
    catalogue = auditor.recognizer.skus
    trials, best = [], None
    for conf in (conf_grid if detections else [None]):
        observed = observed_all if conf is None else {
            image_id: evalcomp.keep_confident(cfg, obs, conf) for image_id, obs in observed_all.items()}
        for margin, top_k in itertools.product([0.05, 0.10, 0.15, 0.20, 0.30, 0.50], [1, 2, 3, 5]):
            cfg["compliance"].update(verify_margin=margin, verify_top_k=top_k)
            m = evalcomp.compliance_metrics(cfg, auditor, observed, "gp180_val", catalogue)
            trial = {"conf": conf, "verify_margin": margin, "verify_top_k": top_k,
                     "detected_pct": m["violations_detected_pct"], "false_alarm_pct": m["false_alarm_pct"]}
            trials.append(trial)
            # objective: most violations detected while false alarms stay <= 8 % (target is 10 %)
            feasible = trial["false_alarm_pct"] <= 8.0
            key = (feasible, trial["detected_pct"] if feasible else -trial["false_alarm_pct"], -trial["false_alarm_pct"])
            if best is None or key > best[0]:
                best = (key, trial)
    chosen = best[1]
    updates = {"compliance": {"verify_margin": chosen["verify_margin"], "verify_top_k": chosen["verify_top_k"]}}
    if chosen["conf"] is not None:
        updates["detector"] = {"infer": {"conf": chosen["conf"]}}
    save_tuned(cfg, updates, "compliance settings")
    summary["compliance"] = {"chosen": chosen, "trials": trials, "boxes": "detector" if detections else "ground truth"}
    log(f"  chosen: {chosen}")

    evalrec.save_json(summary, results_dir / "tuning_validation.json")
    return summary


# =========================================================================== evaluate (test split)
def run_evaluate(cfg: dict, stages: list[str], skip_local: bool = False, methods: list[str] | None = None) -> dict:
    verify_splits(cfg)
    results_dir = path_of(cfg, "results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.is_available()
    device_name = evallat.hardware().get("gpu", "CPU")

    def stage(name: str) -> bool:
        return "all" in stages or name in stages

    if stage("recognition"):
        log("== recognition on ground-truth test crops (A3, A4, F2) ==")
        evalrec.save_json(evalrec.evaluate_recognition(cfg, _method_list(cfg, methods, skip_local), "gp180_test", log),
                          results_dir / "recognition.json")

    from .pipeline import ShelfAuditor

    detections = None
    if stage("detector") or stage("compliance") or stage("failures"):
        if has_detector(cfg):
            from .detector import ProductDetector

            detections = evaldet.gp180_detections(cfg, "gp180_test", ProductDetector(cfg),
                                                  conf=float(cfg["detector"]["infer"]["conf"]))
        else:
            log("!! detector weights missing: A1, A2, A6 and the full-pipeline A5 are skipped")

    if stage("detector") and detections is not None:
        log("== detector (A1, A2, inference-mode ablation) ==")
        out = {"gp180_test": evaldet.gp180_recall(cfg, "gp180_test", detections, float(cfg["detector"]["infer"]["conf"])),
               "infer_settings": cfg["detector"]["infer"]}
        if (path_of(cfg, "sku110k_root") / "labels").is_dir():
            out["sku110k_test"] = evaldet.sku110k_official_map(cfg)
            log(f"  SKU-110K test subset: mAP@0.5 {out['sku110k_test']['map50']:.4f}")
            out["sku110k_mode_ablation"] = evaldet.sku110k_mode_ablation(cfg, int(cfg["eval"]["ablation_images"]), log)
        else:
            log("  SKU-110K not found -> A1 skipped")
        log(f"  GP-180 test recall {out['gp180_test']['recall_pct']:.1f} %")
        evalrec.save_json(out, results_dir / "detector.json")

    if stage("compliance"):
        log("== planogram compliance with injected violations (A5) ==")
        recognizer = evalrec.ready_recognizer(cfg, cfg["recognition"]["method"], log)
        auditor = ShelfAuditor(cfg, recognizer)
        out = {}
        observed_gt = evalcomp.observe_split(cfg, auditor, "gp180_test", "gt")
        out["oracle_boxes"] = evalcomp.compliance_metrics(cfg, auditor, observed_gt, "gp180_test", recognizer.skus)
        variants = {"oracle_boxes": observed_gt}
        if detections is not None:
            observed = evalcomp.observe_split(cfg, auditor, "gp180_test", "detector", detections)
            out["full_pipeline"] = evalcomp.compliance_metrics(cfg, auditor, observed, "gp180_test", recognizer.skus)
            variants["full_pipeline"] = observed
        main = "full_pipeline" if detections is not None else "oracle_boxes"
        # ablations on the same observations: matching rule and row-grouping method
        top1_cfg = copy.deepcopy(cfg)
        top1_cfg["compliance"]["match_rule"] = "top1"
        out["ablation_top1_rule"] = evalcomp.compliance_metrics(
            top1_cfg, ShelfAuditor(top1_cfg, recognizer), variants[main], "gp180_test", recognizer.skus)
        naive_cfg = copy.deepcopy(cfg)
        naive_cfg["rows"]["method"] = "ycluster"
        naive_auditor = ShelfAuditor(naive_cfg, recognizer)
        regrouped = {i: evalcomp.keep_confident(naive_cfg, o, -1.0) for i, o in variants[main].items()}
        out["ablation_ycluster_rows"] = evalcomp.compliance_metrics(naive_cfg, naive_auditor, regrouped, "gp180_test",
                                                                    recognizer.skus)
        for name, m in out.items():
            log(f"  {name}: detected {m['violations_detected_pct']:.1f} %, false alarms {m['false_alarm_pct']:.1f} %, "
                f"baseline compliance {m['baseline']['compliance_pct']:.1f} %")
        evalrec.save_json(out, results_dir / "compliance.json")

    if stage("latency"):
        log("== latency (A6, C9) ==")
        out = {"hardware": evallat.hardware(), "runs": int(cfg["eval"]["latency_runs"])}
        latency_methods = [m for m in _method_list(cfg, methods, skip_local) if m in F2_METHODS + [cfg["recognition"]["method"]]]
        for label, device in ([("gpu", "0")] if gpu else []) + [("cpu", "cpu")]:
            device_cfg = evallat.on_device(cfg, device)
            out[f"crop_{label}"] = evallat.crop_latency(device_cfg, latency_methods)
            if has_detector(cfg):
                out[f"pipeline_{label}"] = evallat.pipeline_latency(device_cfg)
                log(f"  pipeline on {label}: mean {out[f'pipeline_{label}']['mean_ms']:.0f} ms, "
                    f"p95 {out[f'pipeline_{label}']['p95_ms']:.0f} ms")
            out[f"add_sku_{label}"] = evallat.add_sku_latency(device_cfg)
        evalrec.save_json(out, results_dir / "latency.json")

    if stage("failures"):
        log("== failure cases (C7) ==")
        out_dir = results_dir / "failures"
        cases = evalfail.recognition_failures(cfg, cfg["recognition"]["method"], "gp180_test", out_dir,
                                              int(cfg["eval"]["failure_cases"]))
        if detections is not None:
            cases += evalfail.detection_failures(cfg, "gp180_test", detections, float(cfg["detector"]["infer"]["conf"]),
                                                 out_dir, int(cfg["eval"]["failure_cases"]))
        evalfail.save_cases(cases, out_dir)
        log(f"  exported {len(cases)} cases to {out_dir}")

    summary = write_summary(cfg, device_name)
    return summary


# =========================================================================== summary table
def _load(path):
    return json.loads(path.read_text()) if path.exists() else None


def write_summary(cfg: dict, device_name: str = "") -> dict:
    """Collect ``results/*.json`` into the acceptance table ``results/summary.md`` / ``summary.json``."""
    results_dir = path_of(cfg, "results_dir")
    rec, det = _load(results_dir / "recognition.json"), _load(results_dir / "detector.json")
    comp, lat = _load(results_dir / "compliance.json"), _load(results_dir / "latency.json")
    training = _load(results_dir / "detector_training.json")
    main = cfg["recognition"]["method"]
    rows = {}

    def put(key, measured, passed):
        rows[key] = {"target": TARGETS[key], "measured": measured,
                     "status": "not measured" if passed is None else ("PASS" if passed else "MISS")}

    if det and "sku110k_test" in det:
        s = det["sku110k_test"]
        put("A1", f"mAP@0.5 = {s['map50']:.3f} on {s['images']} test images (imgsz {s['imgsz']})", s["map50"] >= 0.80)
    else:
        put("A1", "-", None)
    if det:
        g = det["gp180_test"]
        put("A2", f"recall = {g['recall_pct']:.1f} % ({g['matched']}/{g['ground_truth']} products, conf {g['conf']})",
            g["recall_pct"] >= 85.0)
    else:
        put("A2", "-", None)
    if rec and main in rec:
        r = rec[main]
        put("A3", f"top-1 = {r['top1_pct']:.1f} %, top-5 = {r['top5_pct']:.1f} % ({r['crops']} crops, "
                  f"{r['gallery_products']}-product gallery)", r["top1_pct"] >= 65.0 and r["top5_pct"] >= 85.0)
        o = r["open_set"]
        put("A4", f"{o['unknown_rejected_pct']:.1f} % of {o['unknown_crops']} unknown crops rejected; known top-1 "
                  f"{o['known_top1_before_pct']:.1f} % -> {o['known_top1_after_pct']:.1f} % (-{o['known_top1_drop_pp']:.1f} pp)",
            o["unknown_rejected_pct"] >= 70.0 and o["known_top1_drop_pp"] <= 5.0)
    else:
        put("A3", "-", None)
        put("A4", "-", None)
    if comp and "full_pipeline" in comp:
        c = comp["full_pipeline"]
        put("A5", f"{c['violations_detected_pct']:.1f} % of {c['violations_injected']} injected violations detected; "
                  f"false alarms {c['false_alarm_pct']:.1f} % of {c['unchanged_slots']} unchanged slots",
            c["violations_detected_pct"] >= 80.0 and c["false_alarm_pct"] <= 10.0)
    elif comp:
        c = comp["oracle_boxes"]
        put("A5", f"(ground-truth boxes only) {c['violations_detected_pct']:.1f} % detected, "
                  f"false alarms {c['false_alarm_pct']:.1f} %", None)
    else:
        put("A5", "-", None)
    if lat and "pipeline_gpu" in lat:
        p, a = lat["pipeline_gpu"], lat["add_sku_gpu"]
        put("A6", f"{lat['hardware'].get('gpu', 'GPU')}: mean {p['mean_ms'] / 1000:.2f} s, p95 {p['p95_ms'] / 1000:.2f} s "
                  f"per image ({p['runs']} runs); CPU mean {lat.get('pipeline_cpu', {}).get('mean_ms', 0) / 1000:.2f} s; "
                  f"new SKU {a['mean_ms'] / 1000:.2f} s", p["p95_ms"] <= 5000 and a["p95_ms"] <= 30000)
    else:
        put("A6", "-", None)

    lines = ["# Acceptance summary (test split)", "",
             f"Main recognition method: `{main}`. Generated by `python -m shelfaudit evaluate`.", "",
             "| | Target | Measured | Status |", "|---|---|---|---|"]
    lines += [f"| {k} | {v['target']} | {v['measured']} | {v['status']} |" for k, v in rows.items()]
    if training:
        lines += ["", f"Detector training: {training['train_hours']:.2f} GPU-hours "
                      f"({training.get('epochs_completed', '?')} epochs) on "
                      f"{training['sessions'][-1]['device'] if training['sessions'] else '?'}."]
    if rec:
        lines += ["", "## Recognition methods (ground-truth test crops)", "",
                  "| Method | Top-1 % | Top-5 % | Unknown rejected % | Known top-1 drop (pp) | Index MB |",
                  "|---|---|---|---|---|---|"]
        lines += [f"| {m} | {r['top1_pct']:.1f} | {r['top5_pct']:.1f} | {r['open_set']['unknown_rejected_pct']:.1f} | "
                  f"{r['open_set']['known_top1_drop_pp']:.1f} | {r['index_memory_mb']:.1f} |" for m, r in rec.items()]
    (results_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    evalrec.save_json(rows, results_dir / "summary.json")
    return rows
