"""Single source of the IEEE report content. Every number comes from numbers.json (results_v2 + audit).
Inline markup: **bold**, *italic*, `code`.  Block types: h1, h2, p, bullets, table, fig, eq.
"""
import json
from pathlib import Path

N = json.loads(Path(__file__).with_name("numbers.json").read_text())        # written by collect_numbers.py
rec, comp, lat = N["recognition"], N["compliance"], N["latency"]
a1, a2 = N["a1"], N["a2"]
fp = comp["full_pipeline"]
pg, pc = lat["pipeline_gpu"], lat["pipeline_cpu"]
ag, ac = lat["add_sku_gpu"], lat["add_sku_cpu"]
ra = N["rule_ablation"]
f1 = lambda x: f"{x:.1f}"
f3 = lambda x: f"{x:.3f}"
s = lambda ms: f"{ms / 1000:.2f}"
fus = rec["fusion"]
rep_a1 = N["repro"]["a1"]["readable_images"]

TITLE = "Retail Shelf Planogram Compliance with Open-Set SKU Recognition"
AUTHORS = [("Saif Ahmed Digonto", "Department of Computer Science and Engineering",
            "Daffodil International University, Dhaka, Bangladesh")]          # single-author project

ABSTRACT = (
    "Supermarkets audit shelves against planograms, while catalogues change every week. We present a shelf-audit "
    "system that detects every product facing with a class-agnostic YOLO11s detector fine-tuned on SKU-110K "
    "(17 epochs, 1.705 GPU-hours), identifies each facing by retrieval against a gallery holding one studio image per "
    "product (DINOv2 and CLIP embeddings plus a classical colour check, with k-nearest-neighbour search), rejects "
    "products that are not in the gallery with a validation-tuned margin threshold, and aligns detected shelf rows with "
    "the planogram by Needleman-Wunsch sequence alignment. New products are added with one indexing command and no "
    "retraining. On fixed test splits chosen before any tuning, the detector reaches mAP@0.5 = "
    f"{a1['map50']:.3f} on {a1['images']} readable SKU-110K test images and {f1(a2['recall_pct'])} % proposal recall on "
    f"50 GP-180 test images; retrieval reaches {f1(fus['top1'])} % top-1 and {f1(fus['top5'])} % top-5 accuracy on "
    f"{fus['crops']} ground-truth crops; and the full pipeline detects {f1(fp['violations_detected_pct'])} % of "
    f"{fp['violations_injected']} injected planogram violations with {f1(fp['false_alarm_pct'])} % false alarms. Open-set "
    f"rejection misses its target: {f1(fus['rej'])} % of unknown-product crops are rejected (target 70 %) at a "
    f"{f1(fus['drop'])} percentage-point loss of known-product accuracy. A full audit takes {s(pg['p95_ms'])} s (p95) "
    f"on an RTX 3050 Laptop GPU and {s(pc['p95_ms'])} s on a laptop CPU; latency on the reference Colab T4 GPU was not measured.")
KEYWORDS = ("planogram compliance, retail product recognition, open-set recognition, image retrieval, DINOv2, CLIP, "
            "dense object detection, sequence alignment")

BODY = [
# ------------------------------------------------------------------------------------------- I
("h1", "Introduction"),
("p", "Supermarket chains and FMCG distributors pay for shelf space and check that it is used as agreed: a *planogram* "
      "fixes which product stands where, and store audits look for misplaced, missing and out-of-stock items. Manual "
      "audits are slow and error-prone, so automatic auditing from a single shelf photograph is attractive. Two "
      "properties make it hard. First, shelves are dense: dozens of similar packages stand side by side and are often cut "
      "by the image border. Second, catalogues change weekly, so a classifier with one output per product would have to "
      "be retrained constantly, and products that are not (yet) in the catalogue must be recognised as *unknown* rather "
      "than forced into the most similar class."),
("p", "Given a shelf image and its planogram, our system (i) detects every product facing, (ii) identifies each facing "
      "using a gallery that contains **one studio image per product**, or labels it unknown, and (iii) reports per-slot "
      "compliance. It satisfies the seven functional requirements of the course brief (F1-F7) with one trained network "
      "only, a class-agnostic detector; recognition is pure retrieval with frozen backbones, and adding a product is one "
      "command. We report all six acceptance criteria (A1-A6) on fixed test splits, including the two that we did not "
      "meet or could not measure, and we document every deviation of the available data from the brief."),
("p", "**Contributions.** (1) A complete, reproducible pipeline (detector, retrieval, open-set decision, row grouping, "
      "two-level sequence alignment, seeded violation injection, annotated reports, CLI, and a Gradio demo organised as "
      "recognize, remember and review, with one-photo enrolment and a dated audit history). (2) A comparison "
      "of a classical local-feature baseline, a CNN and two ViT embeddings on the same test crops, with accuracy, latency "
      "per crop and index memory. (3) Controlled ablations of the recognition cues, the open-set rule, the detector "
      "inference mode and the compliance components. (4) An honest analysis of the open-set gap, and an independent "
      "re-computation of every acceptance number."),
("fig", "architecture.png", "System overview. Blue: requirements F1-F4; orange: gallery index (F6) and violation "
        "injection used for evaluation (F5); green: outputs (F7). Only the detector is trained.", 7.0, True, False),
# ------------------------------------------------------------------------------------------- II
("h1", "Related Work"),
("p", "**Grocery recognition datasets.** GroZi-120 [1] first contrasted *in vitro* studio images with *in situ* shelf "
      "images. The Grocery Products dataset [2] extended this to 8,350 studio images in 80 classes (3,235 in the Food "
      "category, often called GroZi-3.2k) and 680 shelf photographs, and framed recognition as per-exemplar multi-label "
      "classification. SKU-110K [3] provides 11,743 densely packed shelf images with a single class and showed that "
      "standard detectors fail on dense scenes without adaptation."),
("p", "**Planogram compliance.** Tonioni and Di Stefano [4] treat product recognition on shelves as sub-graph "
      "isomorphism between the detections and a graph-encoded planogram and release box and planogram annotations for 70 "
      "Grocery Products shelf images (known as GP-180). Their later deep pipeline [5] combines a class-agnostic "
      "detector with embedding-based retrieval learned from one studio image per product, which is the design we follow; "
      "Laitala's reference implementation [6] re-implements these ideas and publishes corrected planograms."),
("p", "**Local features and embeddings.** SIFT [7] with Lowe's ratio test and RANSAC [8] verification remains a strong "
      "instance-level matcher; ORB [9] is a fast binary alternative. CNN features (ResNet [10]) and modern ViT features "
      "learned without labels (DINOv2 [11]) or from image-text pairs (CLIP [12]) transfer well to retrieval. For detection "
      "we use the YOLO family [13], in its YOLO11 implementation [14]."),
("p", "**Open-set recognition and alignment.** Scheirer et al. [15] formalised open-set recognition, where a classifier "
      "must reject inputs from unseen classes; thresholding a similarity or its margin over the runner-up is the simplest "
      "practical form. Comparing a detected row with a planogram row is a sequence-alignment problem, solved exactly by "
      "Needleman-Wunsch dynamic programming [16]."),
# ------------------------------------------------------------------------------------------- III
("h1", "Datasets, Provenance and Protocol"),
("h2", "Sources and licences"),
("p", "All data are public. We recorded the source, version, local file date and licence of each dataset (README, "
      "*Dataset provenance*). Grocery Products was obtained from the Google-Drive archive named in the brief "
      "(`Grocery_products.7z`, 1,745,513,262 bytes, SHA-256 `45f035f5...29e6`; no version is stated by the source; its "
      "README restricts use to academic research). SKU-110K is the official `SKU110K_fixed` release ([3]; academic, "
      "non-commercial use). No licence is stated for the GP-180 annotations or the planogram fixes; we treat them like "
      "Grocery Products. Dataset images are never committed to the repository."),
("h2", "Grocery Products gallery (3,286 studio images)"),
("p", "The archive's official list `TrainingFiles.txt` names **3,235** Food studio images; all of them are present. "
      "The Food folders contain **51** further studio images that are not in that list (file dates 2016-2017, after the "
      "2014 list), plus 2,144 uncropped duplicates in `original(s)` sub-folders, which we exclude. The 51 extra images "
      "are not optional: **27 of the 182 products annotated in GP-180** (104 of 939 instances; 70 of the 658 test crops) "
      "exist only among them. Restricting the gallery to 3,235 images would leave those crops without any reference, so "
      "the gallery holds 3,286 products, **one studio image each**. An audit script confirmed that every gallery image "
      "comes from `Training/Food` and none from the shelf photographs in `Testing/`, and synthetic views are derived only "
      "from each product's own studio image."),
("h2", "GP-180 annotations (74, 72 valid)"),
("p", "The official GP-180 download (`PlanogramDataset.zip` on a University of Bologna server, linked from [4]) "
      "refused connections on 2026-11-14 and 2026-11-15, and no copy existed elsewhere. We therefore used the box files "
      "(`bb/*.csv`) and planogram graphs (`planos/*.json`) **bundled inside the Grocery Products archive**. These come in "
      "four batches (123 files); we use the 74 files of the final batch (2016-05-17), which hold 939 instances of 182 "
      "products. The two planograms identified as faulty by Laitala's gist [6] (`s2_9`, `s4_46`) are replaced by the "
      "pinned, hash-checked fixed versions. A consistency check excludes `s2_26` (planogram with 2 slots for 11 boxes) and "
      "`s2_29` (no planogram), leaving **72 valid images**. The paper [4] reports 70 images with 872 instances of 181 "
      "products but lists no image identifiers, so we cannot confirm which 70 images it used; this is a limitation of the "
      "workaround."),
("h2", "Fixed splits and evaluation protocol"),
("p", "With seed 437 the 72 valid GP-180 images were split into **20 validation / 50 test** images, as the brief "
      "specifies, plus 2 spare images that are never used. 20 % of the gallery products (657 of 3,286) were drawn as "
      "*unknown* for the open-set protocol. For A1 we drew a seeded subset of 600 images from the **official SKU-110K test "
      "split** (2,936 images; the official split has 8,219 train / 588 val / 2,936 test images). All seven lists and "
      "their SHA-256 hashes were in the first git commit (2026-11-14), before any tuning, and never changed. Every "
      "threshold and hyper-parameter (open-set thresholds and rule, detector inference mode and confidence, compliance "
      "matching margin) was chosen on the 20 validation images only; test images were used once, for the reported "
      "numbers. For transparency: our development log records that early smoke-test numbers on the test split were "
      "seen before the set of candidate open-set rules was extended; no threshold was ever set on test data."),
# ------------------------------------------------------------------------------------------- IV
("h1", "Method"),
("h2", "F1: class-agnostic detector"),
("p", "We fine-tuned COCO-pretrained YOLO11s [14] on the SKU-110K train split with a single class (`single_cls`), "
      "960-pixel inputs, batch 8, seed 437, the AdamW optimiser chosen automatically by the library (lr 0.002) and a "
      "1.7-hour time budget. Training ran for **17 epochs in 1.705 GPU-hours** in one session, reaching validation "
      "mAP@0.5 = 0.937 (mAP@0.5:0.95 = 0.593) on the 588 official validation images (Fig. 2). These values are read from "
      "the checkpoint; the original Colab console log was not kept, and the training GPU (a Tesla T4) is documented by the "
      "author's own records only, because the checkpoint does not store it. GP-180 shelf photos are close-ups in which products "
      "are three to four times larger than in SKU-110K, so inference supports single-scale, multi-scale (merged input "
      "sizes) and tiled (2x2 overlapping tiles plus the full image) modes; boxes are merged with non-maximum suppression "
      "and a containment test. Multi-scale 320+640 px was chosen on validation (Table IV)."),
("fig", "training_curves.png", "Detector training curves, re-plotted from the per-epoch history stored in the checkpoint "
        "(17 epochs, 1.705 h).", 3.45, False, False),
("h2", "F2: retrieval without retraining"),
("p", "Every method scores a crop against all gallery products and ranks them (k-nearest neighbours). **ORB** [9] "
      "(500 keypoints, Hamming distance) uses Lowe's ratio test (0.75) and RANSAC [8] homography verification of the 20 "
      "best candidates; a candidate with at least 8 inliers ranks above all unverified ones. **ResNet-50** [10] (ImageNet) "
      "uses the pooled 2048-d feature. **DINOv2** ViT-S/14 [11] and **CLIP** ViT-B/32 [12] use the image embedding. All "
      "backbones are frozen, and crops are padded to a square. Our main method, **fusion**, sums the cosine similarities "
      "of DINOv2 and CLIP and adds two classical colour cues that separate flavour variants of one brand: an 8x8 CIE-Lab "
      "layout (weight 1.0) and a white-balanced hue-saturation histogram (weight 0.5). Each product row is the mean "
      "embedding of the studio image and four synthetic views (perspective, colour jitter, glare and blur, the "
      "augmentations allowed by the brief)."),
("h2", "F3: open-set decision"),
("p", "A crop is accepted as known when its confidence reaches a threshold. With *a* the score of the best-ranked "
      "product and *o* the best score of any other product, the margin rule is"),
("eq", "c = a + m (a - o)", r"c = a + m\,(a - o)"),
("p", "with m = 1. On validation we compared cue weightings and three rule families (margin, top-1/top-2 ratio, "
      "class-wise z-normalisation), using a leave-product-out protocol in which every validation crop is scored once with "
      "and once without its own product (235 simulated unknowns instead of 37). The chosen rule uses the two embeddings "
      "only; the threshold (1.4149) is the highest that costs at most 3 percentage points (pp) of known top-1 accuracy on "
      "validation, a safety margin below the 5 pp allowed by A4. The optional geometric re-ranking of the brief is not "
      "integrated; colour verification plays that role for colour variants."),
("h2", "F4: rows, alignment and slot status"),
("p", "Detections are grouped into rows by left-to-right chaining: a box joins the row whose most recent box has a "
      "vertical-centre offset of at most 0.5 times the smaller box height, which follows slanted rows. Rows are ordered top "
      "to bottom and boxes left to right. Each planogram row is aligned with each observed row by Needleman-Wunsch "
      "(+1 for agreement, -1 mismatch, -2 gap), and a second alignment over rows tolerates missing or extra rows. A "
      "detection *agrees* with a slot if the expected product is among its 5 best matches and within 0.20 of the best score "
      "(chosen on validation). Slots become **correct**, **misplaced**, **unknown** (rejected by F3) or **missing**; "
      "unaligned detections are reported as *extra*; compliance is the share of correct slots."),
("h2", "F5-F7: injection, add-a-SKU and outputs"),
("p", "Because GP-180 photos match their planograms, we edit the planogram, never the image: a seeded generator swaps "
      "two different neighbours, inserts a product or removes a slot, at most once per row (so the expected answer is "
      "unique), until 10-20 % of the slots are violated. During our audit we found that rounding let 46 of 250 test "
      "injections fall outside 10-20 %; the slot count is now clamped to the range, and validation tuning and test "
      "evaluation were re-run (all reported numbers are from that run). Adding a product (`add-sku`) embeds its one "
      "studio image and inserts a gallery row. Each audit writes an annotated image (green correct, red misplaced, magenta "
      "missing, blue extra or unknown) and JSON and CSV reports. A CLI and a Gradio demo expose the pipeline "
      "(Section VII)."),
# ------------------------------------------------------------------------------------------- V
("h1", "Results"),
("p", f"All numbers are on the **test** splits and were produced by one evaluation command; an independent script with "
      f"separately written metric code reproduced A2-A5 exactly and A1 to within 0.5 pp. Table I summarises the "
      f"acceptance criteria."),
("table", "Acceptance criteria on the test splits",
 ["", "Target", "Measured", "Status"],
 [["A1", "SKU-110K test mAP@0.5 >= 0.80 (>= 500 images)", f"{a1['map50']:.3f} on {a1['images']} readable images", "PASS"],
  ["A2", "GP-180 recall >= 85 % at IoU 0.5", f"{f1(a2['recall_pct'])} % ({a2['matched']}/{a2['ground_truth']})", "PASS"],
  ["A3", "top-1 >= 65 %, top-5 >= 85 %", f"{f1(fus['top1'])} % / {f1(fus['top5'])} %", "PASS"],
  ["A4", ">= 70 % unknown rejected, drop <= 5 pp", f"{f1(fus['rej'])} % rejected, -{f1(fus['drop'])} pp", "MISS"],
  ["A5", ">= 80 % detected, <= 10 % false alarms", f"{f1(fp['violations_detected_pct'])} % / {f1(fp['false_alarm_pct'])} %", "PASS"],
  ["A6", "<= 5 s/image on T4; CPU; new SKU <= 30 s", f"RTX 3050: {s(pg['p95_ms'])} s p95; CPU {s(pc['p95_ms'])} s; SKU {s(ag['mean_ms'])} s", "not measured on T4"]],
 [0.10, 0.36, 0.34, 0.20], "tab:acceptance"),
("h2", "A1 and A2: detection"),
("p", f"The fixed A1 subset lists 600 official test images; one of them (`test_274.jpg`) is a truncated JPEG that the "
      f"Ultralytics validator skips, so **A1 was scored on {a1['images']} images** ({rep_a1['gt_boxes']:,} boxes). The "
      f"validator reports mAP@0.5 = **{a1['map50']:.4f}** (mAP@0.5:0.95 {a1['map50_95']:.4f}, precision {a1['precision']:.3f}, "
      f"recall {a1['recall']:.3f}) at 960 px. Our independent re-computation with COCO-style greedy matching and ground "
      f"truth read directly from the official CSV gives {rep_a1['ap50_all_point']:.4f} (all-point interpolation) and "
      f"{rep_a1['ap50_101_point']:.4f} (101-point) on the same {rep_a1['images']} images; the small gap comes from the "
      f"libraries' matching and interpolation rules, and both exceed the 0.80 target. The validator also re-saved "
      f"{a1['jpegs_restored_by_validator']} test JPEGs with a missing end marker in our local copy; this does not affect "
      f"the metric. On the 50 GP-180 test images the detector covers {a2['matched']} of {a2['ground_truth']} annotated "
      f"products at IoU 0.5 ({f1(a2['recall_pct'])} %, confidence 0.15 from validation; {f1(N['a2_max']['recall_pct'])} % "
      f"at confidence 0.001)."),
("h2", "A3 and F2: recognition methods"),
("p", "Table II compares the methods on the same 658 ground-truth test crops with the full 3,286-product gallery. "
      "The fusion method meets A3 (80.5 % top-1, 97.0 % top-5). The classical ORB baseline is a strong second on top-1 "
      "(74.2 %), better than DINOv2 alone, but it needs about 5.4 s per crop because every crop is matched against every "
      "gallery image, while the embedding methods need 11-21 ms on the GPU. The three embedding methods share one index "
      "(DINOv2 + CLIP + colour descriptors), so their memory is the same 14.8 MB. A SIFT variant is implemented but was "
      "not evaluated, so it has no result."),
("table", "Recognition methods on 658 GP-180 test crops (latency: one crop vs. the whole gallery, mean / p95 over 100 runs)",
 ["Method", "Top-1 %", "Top-5 %", "GPU ms", "CPU ms", "Index MB"],
 [[m_label, f1(rec[m]["top1"]), f1(rec[m]["top5"]),
   f"{lat['crop_gpu'][m]['mean_ms']:.0f} / {lat['crop_gpu'][m]['p95_ms']:.0f}",
   f"{lat['crop_cpu'][m]['mean_ms']:.0f} / {lat['crop_cpu'][m]['p95_ms']:.0f}",
   f1(rec[m]["mb"]) + (" (s)" if m in ("dinov2", "clip", "fusion") else "")]
  for m, m_label in [("orb", "ORB + ratio + RANSAC"), ("resnet50", "ResNet-50"), ("clip", "CLIP ViT-B/32"),
                     ("dinov2", "DINOv2 ViT-S/14"), ("fusion", "Fusion (main)")]]
 + [["SIFT + ratio + RANSAC (not evaluated)", "-", "-", "-", "-", "-"]],
 [0.32, 0.11, 0.11, 0.16, 0.16, 0.14], "tab:methods"),
("p", "(s) = shared index of DINOv2, CLIP and colour descriptors. GPU = NVIDIA GeForce RTX 3050 Laptop GPU; "
      "CPU = Intel Core i5-11400H. DINOv2 + CLIP without colour (79.2 / 96.5 %) appears in Table III."),
("fig", "recognition_methods.png", "Top-1 and top-5 accuracy of all methods and ablations on the test crops (dashed: "
        "A3 targets).", 3.45, False, False),
("h2", "C6: controlled ablations"),
("p", "Unlike Table II, which compares different methods, Table III removes or adds **one component** of the main "
      "method at a time, with the same index, the same test crops and an open-set threshold chosen on validation for each "
      "variant. Adding CLIP to DINOv2 gives +6.0 pp top-1; the colour cues give a further +1.3 pp top-1 but, with a "
      "plain best-score threshold, *lower* unknown rejection (34.3 to 23.9 %); the margin rule chosen on validation "
      "leaves accuracy unchanged and raises rejection to 40.3 %. Removing the "
      "synthetic gallery views **improves** top-1 by 3.1 pp (it was also better on validation, 88.5 vs 83.4 %), at the "
      "cost of lower top-5 and rejection; the main method was fixed before tuning, and we did not switch it after "
      "seeing test results."),
("table", "Recognition ablations (test crops; rejection and drop under the held-out open-set protocol)",
 ["Variant", "Top-1", "Top-5", "Rej. %", "Drop pp"],
 [[lab, f1(rec[m]["top1"]), f1(rec[m]["top5"]), f1(rec[m]["rej"]), f1(rec[m]["drop"])] for m, lab in
  [("dinov2", "DINOv2, plain threshold"), ("dinov2_colour", "DINOv2 + colour + margin"),
   ("dinov2_clip", "DINOv2 + CLIP, plain threshold"), ("fusion_no_margin", "DINOv2 + CLIP + colour, plain"),
   ("fusion", "+ margin rule = Fusion (main)"), ("fusion_noaug", "Fusion without synthetic views")]],
 [0.40, 0.14, 0.14, 0.16, 0.16], "tab:ablation"),
("p", "Detector inference mode is a second controlled ablation (Table IV): on SKU-110K (100 test images, our AP "
      "implementation) a single 960-px pass is best, while on GP-180 validation the close-up products need small inputs, "
      "and merging 320 and 640 px gives the highest recall. Table VI lists the compliance ablations."),
("table", "Detector inference modes",
 ["Mode", "SKU-110K AP50", "GP-180 val recall %"],
 [[m, f"{N['modes_sku'][m]['ap50']:.3f}", f1(N['modes_gp_val'][m]['recall_pct'])] for m in N["modes_sku"]],
 [0.46, 0.27, 0.27], "tab:modes"),
("h2", "A4: open-set rejection (target missed)"),
("p", f"With the 657 held-out products removed (2,629 remain), {fus['unknown']} test crops show unknown products and "
      f"{fus['known']} show known ones. The validation threshold rejects **{f1(fus['rej'])} %** of the unknown crops while "
      f"known top-1 accuracy falls from {f1(fus['before'])} % to {f1(fus['after'])} % (**-{f1(fus['drop'])} pp**): the "
      f"accuracy condition holds, the 70 % rejection target is **missed**. The trade-off curve (Fig. 4) shows why the "
      f"miss is not a tuning artefact: even a threshold chosen on the test set itself would reject only "
      f"{N['repro']['a34']:.1f} % at a 5 pp drop. The failure analysis explains the cause: 80 of the 134 unknown crops are "
      f"accepted as a *sibling* variant (same brand and layout, different flavour) whose gallery image is almost as similar "
      f"as the true product would be. Table V shows that other confidence rules, each chosen on validation, do not close "
      f"the gap."),
("fig", "open_set_curves.png", "Unknown rejection vs. known top-1 drop on the test split; dots mark the "
        "validation-chosen thresholds. No method reaches the A4 region (>= 70 % at <= 5 pp).", 3.45, False, False),
("table", "Open-set rule ablation for the main method (each rule and threshold chosen on validation)",
 ["Rule (cues)", "Rej. %", "Drop pp", "AUC"],
 [[lab, f1(ra[k]["unknown_rejected_pct"]), f1(ra[k]["known_top1_drop_pp"]), f3(ra[k]["auc"])] for k, lab in
  [("default", "margin (all ranking cues)"), ("best_ratio", "top-1/top-2 ratio (+hue)"),
   ("best_znorm", "z-norm margin (DINOv2+CLIP)"), ("chosen", "margin (DINOv2+CLIP), chosen")]],
 [0.50, 0.16, 0.17, 0.17], "tab:rules"),
("h2", "A5: compliance with injected violations"),
("p", f"Each of the 50 test planograms was edited five times with different seeds ({fp['violations_injected']} violations, "
      f"mean rate {f1(fp['mean_violation_rate_pct'])} %, all between 10 and 20 %). The full pipeline detects "
      f"**{f1(fp['violations_detected_pct'])} %** of them with **{f1(fp['false_alarm_pct'])} %** false alarms on "
      f"{fp['unchanged_slots']:,} unchanged slots, meeting A5. Inserted products are found best "
      f"({f1(fp['by_kind']['insert']['detected_pct'])} %), then removals ({f1(fp['by_kind']['remove']['detected_pct'])} %); "
      f"swaps are the weak case ({f1(fp['by_kind']['swap']['detected_pct'])} %) because the planogram-aware matching "
      f"accepts a swapped look-alike neighbour (Fig. 5). On the unmodified planograms the audit reports "
      f"{f1(fp['baseline_compliance'])} % compliance."),
("table", "Compliance ablations (test, 5 injections per image)",
 ["Variant", "Detected %", "False alarms %"],
 [[lab, f1(comp[k]["violations_detected_pct"]), f1(comp[k]["false_alarm_pct"])] for k, lab in
  [("full_pipeline", "Full pipeline (main)"), ("oracle_boxes", "Ground-truth boxes"),
   ("ablation_top1_rule", "Top-1 match rule (no verify)"), ("ablation_ycluster_rows", "Naive y-cluster rows")]],
 [0.54, 0.23, 0.23], "tab:compliance"),
("fig", "compliance_confusion.png", "Injected edit vs. reported status (test, full pipeline).", 3.45, False, False),
("h2", "A6 and C9: latency"),
("p", f"Latency was measured with 10 warm-up runs followed by 100 timed full audits (detection, recognition, row grouping "
      f"and alignment) on 25 test images, with images decoded and models loaded before timing and GPU synchronisation "
      f"around every run. On an **NVIDIA GeForce RTX 3050 Laptop GPU** a shelf image takes {s(pg['mean_ms'])} s on average "
      f"and **{s(pg['p95_ms'])} s at the 95th percentile** (detection {pg['breakdown']['detect_ms']:.0f} ms, recognition "
      f"{pg['breakdown']['recognise_ms']:.0f} ms, alignment {pg['breakdown']['align_ms']:.0f} ms); on the **Intel Core "
      f"i5-11400H CPU** it takes {s(pc['mean_ms'])} s (p95 **{s(pc['p95_ms'])} s**). Indexing a new product takes "
      f"{s(ag['mean_ms'])} s on the GPU and {s(ac['mean_ms'])} s on the CPU (20 timed additions; a 100-run check gives "
      f"{s(N['add_sku_100']['add_sku_gpu']['mean_ms'])} s and {s(N['add_sku_100']['add_sku_cpu']['mean_ms'])} s), and about "
      f"6 s from the command line including model loading. **The A6 target is defined on a Colab T4 GPU, on which latency "
      f"was not measured**; the RTX 3050 figures are not T4 figures, so A6 is reported as not measured."),
# ------------------------------------------------------------------------------------------- VI
("h1", "Failure Analysis"),
("p", "The evaluation exports failure cases grouped by cause (Fig. 6 shows 12 of the 25 exported images). Each group "
      "has one proposed fix: (a) *near-identical variants* (99 test crops) need the package text (OCR) or SIFT/RANSAC "
      "re-ranking of the top candidates; (b) a *large appearance gap* between studio and shelf (29) needs more realistic "
      "synthetic views (reflections, curved packages, occlusion); (c) *unknown products accepted as a sibling* (80) need "
      "geometric verification or sibling-aware calibration before acceptance; (d) *known products rejected* (23) need "
      "per-product thresholds learned from synthetic views; (e) detection errors - poor localisation (13), facings cut by "
      "the border (5) and one complete miss - need tiled or smaller-scale inference and a rule to ignore border facings."),
("fig", "failure_cases.png", "Genuine failure cases from the GP-180 test split, grouped by cause (shelf crop, "
        "prediction, true product). Images are derived from the Grocery Products dataset (academic use only).",
 4.4, True, True,
 "Fig. {n} is omitted from this public copy: it shows genuine failure-case crops derived from the Grocery Products / "
 "GP-180 images (academic use only). The full report with this figure is provided privately; the images are in "
 "results_v2/failures/."),
# ------------------------------------------------------------------------------------------- VII
("h1", "Demo Application: Recognize, Remember, Review"),
("p", "The demo (C11) wraps the pipeline in three steps that mirror an automatic attendance system, which recognises "
      "registered people in a new group photo. **Recognize** (*Audit* tab): a shelf photo is picked from the dataset, "
      "uploaded or taken with the camera; the planogram is edited by hand as JSON or drafted from what the system sees "
      "in the photo; seeded violations can be injected; the audit returns the annotated image, a per-slot table and JSON "
      "and CSV files (Fig. 7). **Remember** (*Gallery* tab): products are added from one photo each, one or several at a "
      "time (the file name becomes the product id), or removed, without retraining. **Review** (*History* tab): every "
      "audit is logged with its date and time, photo and planogram names and per-status counts, with totals per day; "
      "past audits can be re-opened and the log exported as CSV (Fig. 8). A slider changes the unknown-product threshold "
      "for the current session only; it starts at the validated value (1.4149), which all reported results use. The demo "
      "works on a copy of the gallery index, so products added or removed during a demonstration never change the "
      "evaluated index."),
("p", "Figs. 7 and 8 come from a rehearsal of the brief's live viva change on the held-out test image s2_11, run on a "
      "CPU-only machine. The reference planogram gives 100 % compliance (11 of 11 slots). Removing `Food/Tea/44` and "
      "`Food/Tea/45` from the gallery drops compliance to 27.3 %: the eight affected facings are matched to a look-alike "
      "product and reported as misplaced rather than unknown (Section V-D). Adding both back with the indexing command "
      "restores 100 %. A hand edit that makes one slot expect a different product (`Food/Coffee/12`) is flagged exactly "
      "(90.9 %); in a separate run, an edit to the look-alike `Food/Tea/45` was not flagged (Section V-E)."),
("fig", "app_audit_handedit.png", "Recognize step of the demo: audit of the held-out test image s2_11 against a "
        "hand-edited planogram in which row 1, slot 1 expects Food/Coffee/12. The edited slot is marked WRONG (red) and "
        "listed as misplaced; all other slots are correct (compliance 90.9 %). Shelf image from the Grocery Products "
        "dataset (academic use only).", 5.8, True, True,
 "Fig. {n} is omitted from this public copy because it shows a Grocery Products shelf photograph (academic use only); "
 "it is included in the full report."),
("fig", "app_history.png", "Review step of the demo: the dated audit history of the viva-change rehearsal (reference "
        "planogram, two products removed, the products added back, hand-edited planogram), newest first.",
 5.8, True, False),
# ------------------------------------------------------------------------------------------- VIII
("h1", "Ethics, Limitations and Conclusion"),
("p", "**Ethics and licences.** The datasets are licensed for academic, non-commercial use; we do not redistribute "
      "images, and figures derived from them appear only in this report. Shelf photographs can capture shoppers or staff; "
      "a deployed system should blur people and should not be used to monitor workers. Automatic audits that miss "
      "violations or raise false alarms can shift blame to store staff, so the per-slot evidence (annotated image, scores) "
      "is reported with every decision. AI coding assistants were used extensively; what was delegated to them, what "
      "failed and what was checked is summarised in Appendix A and listed in full in the repository's AI-usage log."),
("p", "**Limitations.** (1) The official GP-180 archive was unavailable; our 74 (72 valid) bundled annotations may "
      "differ from the 70 images of [4]. (2) The gallery has 3,286 rather than 3,235 images, for the reason given in "
      "Section III. (3) Open-set rejection misses A4 by a wide margin. (4) T4 latency was not measured. (5) The validation "
      "split has only 20 images, all results come from one seed and no confidence intervals are given. (6) Swaps of "
      "look-alike neighbours are often missed. (7) The original Colab training log was not kept; the training record is "
      "reconstructed from the checkpoint, and the training GPU rests on the author's records."),
("p", "**Conclusion.** A single class-agnostic detector, frozen DINOv2 and CLIP embeddings with a classical colour check, "
      "and two-level sequence alignment meet the detection, recognition and compliance targets on fixed test splits, and "
      "new products are added in well under a second without retraining. Rejecting unknown look-alike products remains "
      "the open problem: margin-based thresholds reach about 40 % rejection, and closing the gap will require evidence "
      "beyond global appearance, such as package text or geometric verification."),
("p", "**Reproducibility.** Code, configuration, split lists, pinned requirements and the audit trail are in the "
      "project repository; `python -m shelfaudit train`, `evaluate` and `demo` are the three entry points, and the "
      "evaluation command re-creates the test-split results of Sections V and VI (latency depends on the machine it runs on)."),
("p", "**Author contribution.** This project was carried out by a single student. The author selected the project, "
      "set the working rules for the AI coding assistants (for example, never tuning on test data and never reporting "
      "local latency as T4 latency), ran the detector training on Google Colab, provided the computer used for tuning, "
      "evaluation and the demo, and decided what to submit. The AI assistants wrote most of the code and the first "
      "drafts of the documents (Appendix A)."),
("appendix", "AI-Usage Summary"),
("p", "**Tools.** Claude (Anthropic) in claude.ai chat sessions with remote access to the author's computer, and Claude "
      "Code sessions on that computer. At the start, the author also supplied project roadmaps generated with ChatGPT "
      "and Gemini."),
("p", "**Delegated to the AI assistants.** The data protocol and fixed splits; the `shelfaudit` package (detector "
      "wrapper, retrieval methods, open-set rules, row grouping, alignment, violation injection, reports, enrolment, "
      "audit history, CLI and Gradio demo) and its unit tests; the Colab notebook and the Windows scripts; validation "
      "tuning and test evaluation on the author's computer; the independent metric re-computation, the dataset "
      "provenance and requirement audits; the figures, this report, the README, the viva guide and the AI-usage log."),
("p", "**What failed and was corrected.** Plain cosine thresholds rejected only about 20 % of unknown crops, which "
      "led to the colour cues and the validation-chosen rule families; a checkpoint check rejected the real "
      "single-class checkpoint because the library names its class `item`; the local-feature index loader re-read its "
      "arrays and ran out of memory with the full gallery; rounding let 46 of 250 injected test planograms fall outside "
      "the 10-20 % rate, after which validation tuning and test evaluation were re-run; the A1 record first counted "
      "600 instead of the 599 readable images; the ORB latency was first timed over 20 instead of 100 runs; and a first "
      "report draft swapped two tables and invented the title of a cited repository."),
("p", "**What was checked, and by whom.** The checks behind this report (unit tests, split hashes, dataset counts, "
      "independent re-computation of A1-A6, the viva-change rehearsal) were run by the AI assistants, and their scripts "
      "and outputs are in the repository (`docs/audit/`). The author has not re-run these checks himself."),
]

REFERENCES = [
    "M. Merler, C. Galleguillos, and S. Belongie, \"Recognizing groceries in situ using in vitro training data,\" in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 2007.",
    "M. George and C. Floerkemeier, \"Recognizing products: A per-exemplar multi-label image classification approach,\" in *Proc. European Conf. Computer Vision (ECCV)*, 2014.",
    "E. Goldman, R. Herzig, A. Eisenschtat, J. Goldberger, and T. Hassner, \"Precise detection in densely packed scenes,\" in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2019, pp. 5227-5236.",
    "A. Tonioni and L. Di Stefano, \"Product recognition in store shelves as a sub-graph isomorphism problem,\" in *Proc. Int. Conf. Image Analysis and Processing (ICIAP)*, 2017. arXiv:1707.08378.",
    "A. Tonioni, E. Serra, and L. Di Stefano, \"A deep learning pipeline for product recognition on store shelves,\" in *Proc. IEEE Int. Conf. Image Processing, Applications and Systems (IPAS)*, 2018. arXiv:1810.01733.",
    "J. Laitala, \"cvpce,\" GitHub repository, and \"Fixed planogram files for Tonioni's planogram dataset,\" GitHub gist, 2021. https://github.com/laitalaj/cvpce",
    "D. G. Lowe, \"Distinctive image features from scale-invariant keypoints,\" *Int. J. Computer Vision*, vol. 60, no. 2, pp. 91-110, 2004.",
    "M. A. Fischler and R. C. Bolles, \"Random sample consensus: A paradigm for model fitting with applications to image analysis and automated cartography,\" *Commun. ACM*, vol. 24, no. 6, pp. 381-395, 1981.",
    "E. Rublee, V. Rabaud, K. Konolige, and G. Bradski, \"ORB: An efficient alternative to SIFT or SURF,\" in *Proc. IEEE Int. Conf. Computer Vision (ICCV)*, 2011, pp. 2564-2571.",
    "K. He, X. Zhang, S. Ren, and J. Sun, \"Deep residual learning for image recognition,\" in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 2016, pp. 770-778.",
    "M. Oquab et al., \"DINOv2: Learning robust visual features without supervision,\" *Trans. Machine Learning Research*, 2024. arXiv:2304.07193.",
    "A. Radford et al., \"Learning transferable visual models from natural language supervision,\" in *Proc. Int. Conf. Machine Learning (ICML)*, 2021, pp. 8748-8763.",
    "J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, \"You only look once: Unified, real-time object detection,\" in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 2016, pp. 779-788.",
    "G. Jocher and J. Qiu, \"Ultralytics YOLO11,\" software, version 11.0.0, 2024. https://github.com/ultralytics/ultralytics",
    "W. J. Scheirer, A. de Rezende Rocha, A. Sapkota, and T. E. Boult, \"Toward open set recognition,\" *IEEE Trans. Pattern Analysis and Machine Intelligence*, vol. 35, no. 7, pp. 1757-1772, 2013.",
    "S. B. Needleman and C. D. Wunsch, \"A general method applicable to the search for similarities in the amino acid sequence of two proteins,\" *J. Molecular Biology*, vol. 48, no. 3, pp. 443-453, 1970.",
]
