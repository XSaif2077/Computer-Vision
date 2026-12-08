# Corrections log — CSE437 Project 5

Every change made by the AI assistant on this PC, with the reason, backup location and test result. Nothing
was deleted. The detector checkpoint was never modified: SHA-256 `082de873d0f27d4594b256d62d7ea5d22fbeb740a586b067c9a1230cb2e6583d`
before and after; a copy is in `E:\CV\_backup\sku110k_yolo11s.pt`.

**Not committed to git:** git is not installed on this PC (the `.git` folder was read with a Python script).
The team must review these changes and commit them (see `REMAINING_GAPS.md`).

## A. Local execution session (earlier on 2026-11-15)

Backups: `E:\CV\_backup\code_fixes_20261115_184015\` (`CHANGES.txt` inside).

| # | File | Change | Reason | Effect on results | Test |
|---|---|---|---|---|---|
| 1 | `shelfaudit/train.py` (`inspect_checkpoint`) | The "single class" check also accepts `{0: 'item'}`, but only when `train_args.single_cls` is true. | Ultralytics renames the only class to `item` with `single_cls=True`; the real trained checkpoint was rejected. | none (validation only) | `check-weights`: all 4 checks OK |
| 2 | `shelfaudit/local_features.py` (`LocalIndex.load`) | Read the `points` / `descriptors` arrays once instead of once per product. | `NpzFile[key]` re-reads the whole array on each access → ~3,286 copies → `ArrayMemoryError` with the full gallery. | none (same data) | index loads in 0.12 s / 53 MB; 21 tests passed |
| – | `configs/local.yaml` | `local_workers` 4 → 2 → back to 4. | Misdiagnosis while finding #2; restored. | none | — |

## B. Audit session (2026-11-15, 22:00 onwards)

Backups: `E:\CV\_backup\audit_fixes_20261115_220256\` (`*.orig` = file before editing; `tuned.yaml.v1`,
`work_tuned.yaml.v1` = v1 tuning). v1 results stay untouched in `E:\CV\work\results` and
`E:\CV\local_outputs_v1.zip`; v2 results are in `E:\CV\work\results_v2`.

| # | File | Change | Reason (requirement) | Effect | Test |
|---|---|---|---|---|---|
| 3 | `shelfaudit/violations.py` | The number of violated slots is clamped to ⌈0.10·T⌉…⌊0.20·T⌋ (T = planogram slots) whenever that range holds an integer. | **F5** asks for a 10–20 % rate. v1 rounded `rate·T`, so 46/250 test injections were outside (7.1 %…25 %). | 250/250 test injections now within 10.0–20.0 % (mean 15.25 %). A5 test: 82.53 → **82.14 %** detected, 8.25 → **8.18 %** false alarms (still PASS). Validation re-tuning chose the same settings; `tuned.yaml` is byte-identical (SHA-256 `c32f3be5…`). | new `test_injection_rate_stays_in_range` (2,000 random planograms); updated assertion in `test_injection_is_seeded_and_consistent`; **22 passed** |
| 4 | `tests/test_core.py` | See #3. | — | — | 22 passed |
| 5 | `shelfaudit/evaldet.py` (`sku110k_official_map`) | Reads the validator's label cache and records the images actually scored (`images`), `images_in_subset`, `ignored_unreadable` and `jpegs_restored_by_validator`. | **A1 / C8** honesty: the validator skipped the truncated `test_274.jpg`, but v1 reported 600 images. | A1 value unchanged (0.9368); now "599 test images". | v2 `detector.json` |
| 6 | `shelfaudit/evallat.py` (`crop_latency`) | ORB per-crop latency is timed over the same ≥ 100 runs as every other method (was `max(20, runs // 5)` = 20). | **C9**: ≥ 100 runs after warm-up. | ORB crop latency now 100 runs per device (≈ 20 min extra). | v2 `latency.json` |
| 7 | `shelfaudit/evaluate.py` (`write_summary`) | The recognition table gets "Crop ms GPU / CPU" columns (mean / p95, runs) and names the GPU. | **F2**: "report accuracy, latency per crop and index memory for each". | reporting only | rendered on a scratch copy of v1, then v2 |
| 8 | `configs/local.yaml` | `results_dir` → `E:/CV/work/results_v2`. | Never overwrite v1 results; `evaluate` refuses to mix runs. | all v2 outputs in a new folder | — |
| 9 | `README.md` | New "Dataset provenance (C2)" table: URLs, versions, archive SHA-256, dates, original vs used counts, exclusions, licences. | **C2**: README had no URLs, versions or dates. | docs | — |
| 10 | `docs/VIVA_GUIDE.md` §13 | The live change uses held-out **test** image `s2_11` (was validation image `s2_10`) on a **copy** of the gallery index. | **C11** "held-out samples"; `add-sku`/`remove-sku` save the evaluated index. | docs | rehearsed, see `METRIC_REPRODUCTION.md` |
| 11 | `docs/AI_USAGE_LOG.md` | Rows 16–20 in "What went wrong" (local run + audit findings). Section 5 left for the team. | **C13** | docs | — |
| 12 | `docs/HANDOFF.md` | State updated to v2 (see that file). | project convention | docs | — |

## C. Things deliberately NOT changed

* **GP-180 image set and splits** (74 → 72 valid → 20/50/2). The paper's 70 cannot be identified without the
  official zip, and the splits were committed before tuning. Changing them now would be post-hoc.
* **Gallery of 3,286 images.** 27 annotated GP-180 products exist only among the 51 images missing from
  `TrainingFiles.txt` (see `DATASET_PROVENANCE_AUDIT.md`).
* **Main recognition method** (`fusion` with synthetic views), although `fusion_noaug` has better top-1 on
  validation and test. The method was fixed before tuning; switching after seeing test numbers is not allowed (C4).
* **Open-set rule / thresholds.** A4 stays a MISS (40.3 %). An oracle test threshold would reach only 44.8 %.
* **The 37 SKU-110K test JPEGs re-saved by the Ultralytics validator.** They cannot be restored without
  re-downloading 12 GB; the effect on A1 is negligible (independent AP 0.9325 on 599 images vs 0.9326 on all 600).
* **The checkpoint and detector training.** Valid; not retrained.

## D. Final deliverables (2026-12-07)

Backup of every original: `D:\CV\_backup\final_deliverables_20261207\` (old repository files, old report folder,
old audit documents, old archives). No evaluation code, threshold, split or result changed; `results_v2` is untouched.

| # | File | Change | Reason (requirement) | Effect | Test |
|---|---|---|---|---|---|
| 13 | `scripts/report/report_content.py` | Single author (Saif Ahmed Digonto); author-contribution paragraph replaces the placeholder; "team's records" -> "author's records"; new Section VII (demo: recognize, remember, review) with Figs. 7-8; Appendix A (AI-usage summary); `numbers.json` read next to the script. | **C1/C12/C13**: author list was inconsistent between copies, a placeholder was left, the demo of 2026-11-25 was not described, C13 asks for an appendix. | report text only; every number still from `numbers.json` | built and compiled: full 8 pages, public 7 |
| 14 | `scripts/report/build_report.py` | Report folder from `CSE437_REPORT_DIR`; appendix block; per-figure public note; public `.tex`; figure widths as a share of the text width; table column widths that include the padding (no overfull boxes) and grid widths for LibreOffice / Google Docs. | **C12** layout; **C10** no written-in paths. | formatting only | pdflatex: 0 errors, 0 overfull boxes |
| 15 | `scripts/report/collect_numbers.py`, `make_figures.py`, `render_pdf.ps1`, `scripts/audit/*.py`, `viva_rehearsal.ps1`, `docs/training_record/plot_training_curves.py` | Folder from `CSE437_CV` (default `D:\CV`) instead of a written-in `E:\CV`; `render_pdf.ps1` no longer writes to a user-specific temp folder and keeps the LaTeX PDF. | **C10** no hard-coded paths; the project moved to `D:\CV`. | helper scripts only | `py_compile` OK |
| 16 | `scripts/audit/build_archives.py` | Packs the public `.tex`, all private report figures and the demo video (private). | **C14** keep dataset-derived files out of the public archive. | archives | integrity check of both archives |
| 17 | `shelfaudit/app.py`, `configs/default.yaml` | `demo.inbrowser` (default false): when true the browser opens when the demo is ready. | Demo without typing commands. | demo only | 25 unit tests pass; demo started with it |
| 18 | `scripts/windows/START_DEMO.bat` (new; copy in `D:\CV`) | Double-click launcher: copies the gallery like `demo.ps1`, starts the demo on the copy and opens the browser. | **C11** reliable demo for the viva. | demo only | Windows test in the Claude Code master prompt |
| 19 | `docs/AI_USAGE_LOG.md`, `README.md`, `docs/HANDOFF.md`, `docs/VIVA_GUIDE.md`, `docs/RECOGNIZE_REMEMBER_REVIEW.md`, `docs/LOCAL_WINDOWS.md`, `docs/audit/FINAL_COMPLIANCE_MATRIX.md`, `docs/audit/REMAINING_GAPS.md`, `docs/VIVA_CHEATSHEET_BN.md` (new) | Single-student project; AI log section 5 completed honestly; report and launcher documented; `D:\CV` paths; Bengali viva notes. | **C1/C10/C11/C13** | docs | - |
| 20 | `scripts/report/report_content.py` | Reproducibility paragraph: "the evaluation command regenerates every number in this report" -> "re-creates the test-split results of Sections V and VI (latency depends on the machine it runs on)". | **C13** honesty: the demo-session percentages (Section VII), the dataset counts and the training time are not produced by `evaluate`, and latency is re-measured on each machine. | report text only | rebuilt: full 8 pages, public 7 |
