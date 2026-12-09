# Remaining gaps — what cannot honestly be marked PASS, and what would close it

Last update 2026-12-09 (code pushed to GitHub; before that 2026-12-07, final deliverables). The project folder is `D:\CV` (it was `E:\CV` until 2026-11-24).
"Author" = Saif Ahmed Digonto; this is a single-student project.

| # | Requirement | Gap | What would close it | Who |
|---|---|---|---|---|
| 1 | **A4** open-set rejection | MISS: 40.3 % of 134 unknown crops rejected (target ≥ 70 %); known top-1 drop 4.4 pp (≤ 5 pp met). Even an oracle threshold chosen on test reaches only 44.8 %, so the gap is in the method, not the tuning. | Reported honestly with gap analysis (report V-D, VI). A real fix needs new evidence (package text / OCR, geometric verification) chosen and validated on the validation split, then one new test run. | — |
| 2 | **A6** T4 latency | Not measured on a Colab T4. Measured: RTX 3050 Laptop mean 0.38 s / p95 0.54 s per image; CPU i5-11400H mean 1.96 s / p95 3.11 s; new SKU 0.13 s (GPU) / 0.49 s (CPU). | Run `python -m shelfaudit evaluate --stages latency --set paths.results_dir=<new folder>` on a Colab T4 and report it beside the RTX 3050 numbers. | Author (needs Colab) |
| 3 | **C1** team | Single-student project; the brief asks for teams of 2–3 students. | Instructor's decision. | Author |
| 4 | **C13** second half | The log and the report appendix are complete. "Every member must be able to explain any line of the code" can only be shown at the viva; the author has not re-run any check himself (AI log 5.4). | Read `docs/VIVA_CHEATSHEET_BN.md` and `docs/VIVA_GUIDE.md`; open the demo once with `START_DEMO.bat`. | Author |
| 5 | **C10** git | Full history, committed by Claude Code (master prompt in `docs/HANDOFF.md`). **Pushed on 2026-12-09** to the public repository https://github.com/XSaif2077/Computer-Vision (the author's choice). C10 stays PARTIAL for the other points in the compliance matrix (hard-coded protocol constants, #17). | Nothing more for git. | — |
| 6 | **C2** provenance | Two sources state no version; the Grocery Products download date is the file-save date only. | Nothing more is knowable. | — |
| 7 | **C3** training GPU | 1.705 GPU-hours verified from the checkpoint; the Tesla T4 rests on the author's record (the checkpoint does not store the GPU, and the original Colab log was not kept). | Add the original Colab/Drive files if they still exist. | Author (optional) |
| 8 | **GP-180 = 70 images (brief)** | 74 annotation files used (72 valid → 20/50/2). The official `PlanogramDataset.zip` is unreachable, so the paper's 70 ids cannot be confirmed. | Explained in the report (III-C) and `DATASET_PROVENANCE_AUDIT.md` §2. | — |
| 9 | **Gallery = 3,235 (brief)** | 3,286 used: 51 archive images are not in `TrainingFiles.txt`, but 27 annotated products exist only among them. | Explained in the report (III-B). | — |
| 10 | **C4** strictness | Splits were committed before tuning (verified). Early smoke-test **test** numbers were seen during development, before the open-set rule families were added. | Disclosed in the report (III-D). | — |
| 11 | Swap detection | A5 by kind: inserts 93.4 %, removals 85.3 %, **swaps only 60.5 %**; a hand edit to a look-alike product is not flagged (report VII). | Error-analysis point; would need the same new evidence as #1. | — |
| 12 | **F3** geometric re-ranking | Optional in the brief; not integrated (colour re-ranking is). | Future work. | — |
| 13 | **F2** SIFT | Implemented but not evaluated (ORB is the classical baseline). | Optional: `python -m shelfaudit evaluate --stages recognition --methods sift --set paths.results_dir=<new>` (CPU, about 1 h). | Optional |
| 14 | **F7** cosmetics | Labels of neighbouring boxes can overlap or be cut off in annotated images. | Optional layout fix in `report.py`. | Optional |
| 15 | **C14** derived images | `failures/`, `examples/`, `sku110k_test/` and two report figures contain dataset images. | Kept out of the public archive; only in `D:\CV\final_private_evidence.zip` and the full report. | — |
| 16 | SKU-110K local copies | The Ultralytics validator re-saved 37 test JPEGs in place; `test_274.jpg` is truncated and skipped (A1 on 599 images). | Nothing needed for A1 (≥ 500); stated in the report. | — |
| 17 | `run_local.ps1` | Its *report* and *pack* helper steps always use `D:\CV\work\results` (v1), not `paths.results_dir`. | Use the Python commands directly for v2 (as done). | Optional |

Closed on 2026-12-07: **C12** (report final: single author, contribution statement, demo section, AI appendix,
compiled IEEEtran PDF of 8 pages) and the author-list inconsistency.
