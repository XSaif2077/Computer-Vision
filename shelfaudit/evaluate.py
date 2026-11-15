"""``tune`` and ``evaluate``: the two commands that produce every number of the report (C10).

* ``python -m shelfaudit tune``      looks ONLY at the validation split and writes ``configs/tuned.yaml``.
* ``python -m shelfaudit evaluate``  looks at the test split and writes ``results/*.json``,
  ``results/summary.md`` (acceptance table A1-A6), figures, examples and failure cases.

Stages that need the trained detector are skipped with a clear message when its weights are
missing, so the recognition part can be evaluated on a laptop without a GPU.
"""
from __future__ import annotations

import copy
import itertools
import json
import time
from pathlib import Path

import torch

from . import evalcomp, evaldet, evalfail, evallat, evalrec
from .config import path_of, save_tuned
from .splits import verify_data, verify_splits

F2_METHODS = ["orb", "resnet50", "dinov2", "clip", "fusion"]                     # (a) / (b) / (c) of requirement F2
ABLATION_METHODS = ["dinov2", "dinov2_colour", "dinov2_clip", "fusion_no_margin", "fusion_noaug", "fusion"]
STAGES = ["recognition", "detector", "compliance", "failures", "examples", "latency", "figures"]
STAGE_OUTPUT = {"recognition": "recognition.json", "detector": "detector.json", "compliance": "compliance.json",
                "failures": "failures/failures.md", "examples": "examples/index.json", "latency": "latency.json"}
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


def _method_list(cfg: dict, methods: list[str] | None, skip_local: bool) -> list[str]:
    """Methods to process: the requested ones (default: all of F2 + ablations), main method always included."""
    names = list(methods) if methods else list(dict.fromkeys(F2_METHODS + ABLATION_METHODS))
    if cfg["recognition"]["method"] not in names:
        names.append(cfg["recognition"]["method"])
    return _methods(cfg, names, not skip_local)


# =========================================================================== tune (validation only)
def run_tune(cfg: dict, skip_local: bool = False, methods: list[str] | None = None) -> dict:
    verify_splits(cfg)
    verify_data(cfg)
    results_dir = path_of(cfg, "results_dir")
    summary = {}

    # ---- 1) open-set threshold of every method; open-set rule of the main method
    log("tuning open-set thresholds and the open-set rule on the validation split ...")
    recognition = evalrec.tune_recognition(cfg, _method_list(cfg, methods, skip_local), log)
    updates = {"recognition": {"open_set": {"thresholds": recognition["thresholds"]}}}
    selection = recognition.get("open_set_selection")
    if selection:
        chosen = selection["variants"]["chosen"]
        updates["recognition"]["methods"] = {cfg["recognition"]["method"]: {"open_set": {
            "weights": chosen["weights"], "rule": chosen["rule"], "margin_weight": chosen["margin_weight"],
            "anchor": chosen.get("anchor", "ranking")}}}
        updates["recognition"]["open_set"]["variants"] = selection["variants"]
    save_tuned(cfg, updates, "open-set thresholds and rule")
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

    if has_detector(cfg):
        from .prepare import sha256_of_file

        summary["detector_sha256"] = sha256_of_file(path_of(cfg, "detector_weights"))
    evalrec.save_json(summary, results_dir / "tuning_validation.json")
    return summary


def tuning_is_current(cfg: dict) -> bool:
    """True if validation tuning was already done here for the CURRENT detector weights."""
    from pathlib import Path

    record = path_of(cfg, "results_dir") / "tuning_validation.json"
    if not record.exists() or not Path(cfg["_config_path"]).with_name("tuned.yaml").exists():
        return False
    recorded = json.loads(record.read_text()).get("detector_sha256")
    if not has_detector(cfg):
        return recorded is None
    from .prepare import sha256_of_file

    return recorded == sha256_of_file(path_of(cfg, "detector_weights"))


# =========================================================================== evaluate (test split)
def run_identity(cfg: dict) -> dict:
    """What the test results depend on: the detector weights and the validation-tuned settings."""
    from pathlib import Path

    from .prepare import sha256_of_file

    tuned = Path(cfg["_config_path"]).with_name("tuned.yaml")
    return {"detector_sha256": sha256_of_file(path_of(cfg, "detector_weights")) if has_detector(cfg) else None,
            "tuned_sha256": sha256_of_file(tuned) if tuned.exists() else None}


def _check_run_identity(cfg: dict, results_dir, skip_done: bool) -> None:
    """Never mix stages computed with different weights / tuning in one results folder."""
    file = results_dir / "run_identity.json"
    now = run_identity(cfg)
    if file.exists():
        before = json.loads(file.read_text())
        if before != now and skip_done:
            raise SystemExit(f"{results_dir} holds results of a DIFFERENT detector or tuning ({file.name}).\n"
                             "Use a new results folder (--set paths.results_dir=...) or run without --skip-done.")
    file.write_text(json.dumps(now, indent=1))

def run_evaluate(cfg: dict, stages: list[str], skip_local: bool = False, methods: list[str] | None = None,
                 skip_done: bool = False) -> dict:
    verify_splits(cfg)
    verify_data(cfg)
    results_dir = path_of(cfg, "results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.is_available()
    _check_run_identity(cfg, results_dir, skip_done)

    def stage(name: str) -> bool:
        wanted = "all" in stages or name in stages
        done = name in STAGE_OUTPUT and (results_dir / STAGE_OUTPUT[name]).exists()
        if done and name == "latency":                  # the latency file is written after each device
            done = "add_sku_cpu" in (json.loads((results_dir / STAGE_OUTPUT[name]).read_text()) or {})
        if wanted and skip_done and done:
            log(f"== {name}: already done ({STAGE_OUTPUT[name]} exists) - skipped ==")
            return False
        return wanted

    if stage("recognition"):
        log("== recognition on ground-truth test crops (A3, A4, F2) ==")
        evalrec.save_json(evalrec.evaluate_recognition(cfg, _method_list(cfg, methods, skip_local), "gp180_test", log,
                                                       details_dir=results_dir / "recognition_details"),
                          results_dir / "recognition.json")

    from .pipeline import ShelfAuditor

    want_detector, want_compliance = stage("detector"), stage("compliance")
    want_failures, want_examples = stage("failures"), stage("examples")
    detections = None
    if want_detector or want_compliance or want_failures or want_examples:
        if has_detector(cfg):
            from .detector import ProductDetector

            log("running the detector on the GP-180 test images ...")
            detections = evaldet.gp180_detections(cfg, "gp180_test", ProductDetector(cfg), conf=0.001)
        else:
            log("!! detector weights missing: A1, A2, A6 and the full-pipeline A5 are skipped")
    conf = float(cfg["detector"]["infer"]["conf"])
    operating = None if detections is None else {
        i: (b[s >= conf], s[s >= conf]) for i, (b, s) in detections.items()}          # boxes the audit uses

    if want_detector and detections is not None:
        log("== detector (A1, A2, inference-mode ablation) ==")
        out = {"gp180_test": evaldet.gp180_recall(cfg, "gp180_test", detections, conf),
               "gp180_test_max_recall": {k: v for k, v in evaldet.gp180_recall(cfg, "gp180_test", detections, 0.001).items()
                                         if k != "per_image"},
               "infer_settings": cfg["detector"]["infer"]}
        if (path_of(cfg, "sku110k_root") / "labels").is_dir():
            out["sku110k_test"] = evaldet.sku110k_official_map(cfg)
            log(f"  SKU-110K test subset: mAP@0.5 {out['sku110k_test']['map50']:.4f}")
            out["sku110k_mode_ablation"] = evaldet.sku110k_mode_ablation(cfg, int(cfg["eval"]["ablation_images"]), log)
        else:
            log("  SKU-110K not found -> A1 skipped")
        log(f"  GP-180 test recall {out['gp180_test']['recall_pct']:.1f} % at conf {conf} "
            f"({out['gp180_test_max_recall']['recall_pct']:.1f} % at conf 0.001)")
        evalrec.save_json(out, results_dir / "detector.json")

    recognizer = None
    if want_compliance or want_failures or want_examples:
        recognizer = evalrec.ready_recognizer(cfg, cfg["recognition"]["method"], log)

    if want_compliance:
        log("== planogram compliance with injected violations (A5) ==")
        auditor = ShelfAuditor(cfg, recognizer)
        out = {}
        observed_gt = evalcomp.observe_split(cfg, auditor, "gp180_test", "gt")
        out["oracle_boxes"] = evalcomp.compliance_metrics(cfg, auditor, observed_gt, "gp180_test", recognizer.skus)
        variants = {"oracle_boxes": observed_gt}
        if operating is not None:
            observed = evalcomp.observe_split(cfg, auditor, "gp180_test", "detector", operating)
            out["full_pipeline"] = evalcomp.compliance_metrics(cfg, auditor, observed, "gp180_test", recognizer.skus)
            variants["full_pipeline"] = observed
        main = "full_pipeline" if operating is not None else "oracle_boxes"
        # ablations on the same observations: matching rule and row-grouping method
        top1_cfg = copy.deepcopy(cfg)
        top1_cfg["compliance"]["match_rule"] = "top1"
        out["ablation_top1_rule"] = evalcomp.compliance_metrics(
            top1_cfg, ShelfAuditor(top1_cfg, recognizer), variants[main], "gp180_test", recognizer.skus)
        naive_cfg = copy.deepcopy(cfg)
        naive_cfg["rows"]["method"] = "ycluster"
        regrouped = {i: evalcomp.keep_confident(naive_cfg, o, -1.0) for i, o in variants[main].items()}
        out["ablation_ycluster_rows"] = evalcomp.compliance_metrics(naive_cfg, ShelfAuditor(naive_cfg, recognizer),
                                                                    regrouped, "gp180_test", recognizer.skus)
        for name, m in out.items():
            log(f"  {name}: detected {m['violations_detected_pct']:.1f} %, false alarms {m['false_alarm_pct']:.1f} %, "
                f"baseline compliance {m['baseline']['compliance_pct']:.1f} %")
        evalrec.save_json(out, results_dir / "compliance.json")

    if want_failures:
        log("== failure cases grouped by cause (C7) ==")
        out_dir = results_dir / "failures"
        per_cause = int(cfg["eval"]["failure_cases_per_cause"])
        main_method = cfg["recognition"]["method"]
        groups = {"recognition": evalfail.recognition_failures(cfg, main_method, "gp180_test", out_dir, per_cause),
                  "open set": evalfail.open_set_failures(cfg, main_method, "gp180_test", out_dir, per_cause)}
        if operating is not None:
            groups["detection"] = evalfail.detection_failures(cfg, "gp180_test", operating, conf, out_dir, per_cause)
        compliance = json.loads((results_dir / "compliance.json").read_text()) if (results_dir / "compliance.json").exists() else {}
        evalfail.write_summary(out_dir, groups, compliance.get("full_pipeline") or compliance.get("oracle_boxes"))
        log(f"  exported {sum(len(g[0]) for g in groups.values())} cases to {out_dir}")

    if want_examples:
        log("== qualitative examples (F7) ==")
        from .examples import export_examples

        written = export_examples(cfg, ShelfAuditor(cfg, recognizer), "gp180_test", results_dir / "examples", operating)
        evalrec.save_json({"files": written}, results_dir / "examples" / "index.json")
        log(f"  wrote {len(written)} example images")

    if stage("latency"):
        log("== latency (A6, C9) ==")
        out = {"hardware": evallat.hardware(), "runs": int(cfg["eval"]["latency_runs"]),
               "runs_cpu": int(cfg["eval"].get("latency_runs_cpu", cfg["eval"]["latency_runs"]))}
        latency_methods = [m for m in _method_list(cfg, methods, skip_local) if m in F2_METHODS]
        for label, device in ([("gpu", "0")] if gpu else []) + [("cpu", "cpu")]:
            device_cfg = evallat.on_device(cfg, device)
            out[f"crop_{label}"] = evallat.crop_latency(device_cfg, latency_methods)
            if has_detector(cfg):
                out[f"pipeline_{label}"] = evallat.pipeline_latency(device_cfg)
                log(f"  pipeline on {label}: mean {out[f'pipeline_{label}']['mean_ms']:.0f} ms, "
                    f"p95 {out[f'pipeline_{label}']['p95_ms']:.0f} ms")
            out[f"add_sku_{label}"] = evallat.add_sku_latency(device_cfg)
            evalrec.save_json(out, results_dir / "latency.json")       # saved after each device (resumable)
        evalrec.save_json(out, results_dir / "latency.json")

    if stage("figures"):
        from .figures import make_all

        log(f"== figures: {', '.join(make_all(cfg))} ==")

    return write_summary(cfg)


# =========================================================================== summary table
def _load(path):
    return json.loads(path.read_text()) if path.exists() else None


def write_summary(cfg: dict) -> dict:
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
        put("A2", f"recall = {g['recall_pct']:.1f} % ({g['matched']}/{g['ground_truth']} products, conf {g['conf']}); "
                  f"{det['gp180_test_max_recall']['recall_pct']:.1f} % at conf 0.001", g["recall_pct"] >= 85.0)
    else:
        put("A2", "-", None)
    if rec and main in rec:
        r = rec[main]
        put("A3", f"top-1 = {r['top1_pct']:.1f} %, top-5 = {r['top5_pct']:.1f} % ({r['crops']} crops, "
                  f"{r['gallery_products']}-product gallery)", r["top1_pct"] >= 65.0 and r["top5_pct"] >= 85.0)
        o = r["open_set"]
        put("A4", f"{o['unknown_rejected_pct']:.1f} % of {o['unknown_crops']} unknown crops rejected; known top-1 "
                  f"{o['known_top1_before_pct']:.1f} % -> {o['known_top1_after_pct']:.1f} % (-{o['known_top1_drop_pp']:.1f} pp); "
                  f"rule {r['open_set_settings']['rule']}",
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
    if lat and ("pipeline_gpu" in lat or "pipeline_cpu" in lat):
        device = "gpu" if "pipeline_gpu" in lat else "cpu"
        p, a = lat[f"pipeline_{device}"], lat[f"add_sku_{device}"]
        gpu_name = lat["hardware"].get("gpu", "")
        cpu = lat.get("pipeline_cpu") if device == "gpu" else None
        text = (f"{gpu_name or lat['hardware'].get('cpu', 'CPU')}: mean {p['mean_ms'] / 1000:.2f} s, p95 "
                f"{p['p95_ms'] / 1000:.2f} s per image ({p['runs']} runs)"
                + (f"; CPU mean {cpu['mean_ms'] / 1000:.2f} s, p95 {cpu['p95_ms'] / 1000:.2f} s ({cpu['runs']} runs)" if cpu else "")
                + f"; new SKU {a['mean_ms'] / 1000:.2f} s (p95 {a['p95_ms'] / 1000:.2f} s)")
        if "T4" in gpu_name:
            put("A6", text, p["p95_ms"] <= 5000 and a["p95_ms"] <= 30000)
        else:                                       # the target is defined on a Colab T4: do not claim it
            put("A6", text + " - measured on this machine, NOT on a T4", None)
            rows["A6"]["status"] = "not measured on T4"
    else:
        put("A6", "-", None)

    lines = ["# Acceptance summary (test split)", "",
             f"Main recognition method: `{main}`. Generated by `python -m shelfaudit evaluate`.", "",
             "| | Target | Measured | Status |", "|---|---|---|---|"]
    lines += [f"| {k} | {v['target']} | {v['measured']} | {v['status']} |" for k, v in rows.items()]
    if training:
        sessions = training.get("sessions") or [{}]
        hours, fitness = training.get("train_hours"), training.get("best_fitness")
        lines += ["", f"Detector training: {hours if hours is None else round(hours, 2)} GPU-hours in "
                      f"{len(sessions)} session(s) on {sessions[-1].get('device', '?')}; validation fitness of the "
                      f"kept weights {fitness if fitness is None else round(fitness, 4)}"
                      + (" (record rebuilt from the checkpoint)." if training.get("reconstructed_from_checkpoint") else ".")]
    checkpoint = _load(results_dir / "detector_checkpoint.json")
    if checkpoint and checkpoint.get("verified") and checkpoint.get("validation_map50") is not None:
        lines += [f"Detector checkpoint `{Path(checkpoint['path']).name}` (sha256 {checkpoint['sha256'][:12]}...): "
                  f"VALIDATION mAP@0.5 {checkpoint['validation_map50']:.3f} after {checkpoint['epochs_trained']} "
                  "epochs. A1 above is measured on the fixed TEST subset."]
    if rec:
        def crop_ms(method, device):                      # F2: latency per crop (mean / p95 over the timed runs)
            c = ((lat or {}).get(f"crop_{device}") or {}).get(method)
            return f"{c['mean_ms']:.0f} / {c['p95_ms']:.0f} ({c['runs']})" if c else "-"

        gpu_label = ((lat or {}).get("hardware") or {}).get("gpu") or "GPU"
        lines += ["", "## Recognition methods (ground-truth test crops)", "",
                  f"Latency per crop: mean / p95 ms (timed runs), one crop against the whole gallery; GPU = {gpu_label}.", "",
                  "| Method | Top-1 % | Top-5 % | Unknown rejected % | Known top-1 drop (pp) | AUC | Index MB | "
                  "Crop ms GPU | Crop ms CPU |",
                  "|---|---|---|---|---|---|---|---|---|"]
        lines += [f"| {m} | {r['top1_pct']:.1f} | {r['top5_pct']:.1f} | {r['open_set']['unknown_rejected_pct']:.1f} | "
                  f"{r['open_set']['known_top1_drop_pp']:.1f} | {r['open_set']['auc'] if r['open_set']['auc'] is not None else '-'} | "
                  f"{r['index_memory_mb']:.1f} | {crop_ms(m, 'gpu')} | {crop_ms(m, 'cpu')} |" for m, r in rec.items()]
        ablation = (rec.get(main) or {}).get("open_set_rule_ablation")
        if ablation:
            lines += ["", "## Open-set rule ablation (each rule and threshold chosen on validation)", "",
                      "| Variant | Rule | Unknown rejected % | Known top-1 drop (pp) | AUC |", "|---|---|---|---|---|"]
            lines += [f"| {label} | `{v['name']}` | {v['heldout']['unknown_rejected_pct']:.1f} | "
                      f"{v['heldout']['known_top1_drop_pp']:.1f} | {v['heldout']['auc']} |" for label, v in ablation.items()]
    (results_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    evalrec.save_json(rows, results_dir / "summary.json")
    return rows
