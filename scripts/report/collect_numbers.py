"""Collect every number the report uses from results_v2 + audit files into numbers.json (single source)."""
import csv
import json
import os
from pathlib import Path

W = Path(os.environ.get("CSE437_CV", r"D:\CV")) / "work"   # project folder (was E:\CV until 2026-11-24)
R = W / "results_v2"
A = W / "audit" / "reproduction"
D = W / "runs" / "detector"
j = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))

rec, det, comp, lat = j(R / "recognition.json"), j(R / "detector.json"), j(R / "compliance.json"), j(R / "latency.json")
tun, chk = j(R / "tuning_validation.json"), j(R / "detector_checkpoint.json")
fail = j(R / "failures" / "failures.json")
hist = list(csv.DictReader(open(D / "training_history_from_checkpoint.csv", encoding="utf-8")))
out = {
    "recognition": {m: {"top1": r["top1_pct"], "top5": r["top5_pct"], "crops": r["crops"], "gallery": r["gallery_products"],
                        "rej": r["open_set"]["unknown_rejected_pct"], "drop": r["open_set"]["known_top1_drop_pp"],
                        "auc": r["open_set"]["auc"], "before": r["open_set"]["known_top1_before_pct"],
                        "after": r["open_set"]["known_top1_after_pct"], "unknown": r["open_set"]["unknown_crops"],
                        "known": r["open_set"]["known_crops"], "thr": r["open_set"]["threshold"],
                        "mb": r["index_memory_mb"], "build_s": r.get("index_build_seconds")} for m, r in rec.items()},
    "rule_ablation": {k: {"name": v["name"], **{x: v["heldout"][x] for x in ("unknown_rejected_pct", "known_top1_drop_pp", "auc")}}
                      for k, v in rec["fusion"]["open_set_rule_ablation"].items()},
    "a1": det["sku110k_test"], "a2": det["gp180_test"] | {"per_image": None}, "a2_max": det["gp180_test_max_recall"],
    "modes_sku": det["sku110k_mode_ablation"], "modes_gp_val": tun["detector_mode"]["validation"],
    "compliance": {k: {x: v[x] for x in ("violations_injected", "violations_detected_pct", "unchanged_slots", "false_alarm_pct",
                                         "exact_type_pct", "mean_violation_rate_pct")} | {"by_kind": v["by_kind"],
                                         "baseline_compliance": v["baseline"]["compliance_pct"]} for k, v in comp.items()},
    "compliance_tuned": tun["compliance"]["chosen"],
    "latency": {"hardware": lat["hardware"],
                **{k: {x: lat[k][x] for x in ("runs", "mean_ms", "p50_ms", "p95_ms")} | ({"breakdown": lat[k].get("breakdown_mean_ms")} if "pipeline" in k else {})
                   for k in ("pipeline_gpu", "pipeline_cpu", "add_sku_gpu", "add_sku_cpu")},
                "crop_gpu": {m: {x: v[x] for x in ("runs", "mean_ms", "p95_ms")} for m, v in lat["crop_gpu"].items()},
                "crop_cpu": {m: {x: v[x] for x in ("runs", "mean_ms", "p95_ms")} for m, v in lat["crop_cpu"].items()}},
    "add_sku_100": j(A / "add_sku_latency_100runs.json"),
    "repro": {"a1": j(A / "A1.json"), "a34": j(A / "A3_A4.json")["A4"]["diagnostic_only_best_rejection_at_5pp_on_test"]},
    "checkpoint": {k: chk[k] for k in ("sha256", "epochs_trained", "training_hours_from_history", "validation_map50", "validation_map50_95")},
    "train_last": hist[-1],
    "failures_counts": {f"{g['kind']}|{g['cause']}": g.get("count") for g in fail.get("groups", [])} if isinstance(fail, dict) else None,
    "val_tuning": {m: {"top1": v["top1"], "thr": tun["recognition"]["thresholds"][m]} for m, v in tun["recognition"]["details"].items()},
}
Path(__file__).with_name("numbers.json").write_text(json.dumps(out, indent=1, default=str))
print(json.dumps({k: out[k] for k in ("a1", "rule_ablation", "modes_sku", "modes_gp_val", "compliance_tuned", "failures_counts")}, indent=1, default=str))
print({m: (v["mb"], v["build_s"]) for m, v in out["recognition"].items()})
print(out["compliance"]["full_pipeline"])
