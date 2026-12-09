# AI-usage log (requirement C13)

Coding agents and LLMs are permitted by the brief (C1). This log records honestly what was delegated,
what failed, and what was verified or changed. This is a **single-student project** (author: Saif Ahmed
Digonto). Sections 3-5 were written by the AI assistant from the available records (files, logs, git history,
chat sessions) and state only what those records show; last update 2026-12-07.

Paths: the project folder was `E:\CV` until 2026-11-24 and is `D:\CV` since then (storage fault). Older
entries keep the path that was used at the time; every `E:\CV\...` path below is now `D:\CV\...`.

## 1. Tools used

| Tool | Used for | Kept? |
|---|---|---|
| ChatGPT (one prompt) | A first roadmap of the project, supplied by the author | Not used for code. Its roadmap was read by the coding agent only. |
| Gemini (one prompt) | A second roadmap | Not used for code. |
| Claude (Anthropic, claude.ai chat sessions with access to the project folder and a cloud sandbox; 2026-11-12 to 2026-11-15 and 2026-12-07) | Reading the brief, inspecting the dataset, writing all code in this repository, running the CPU experiments, drafting the documentation; on 2026-12-07 finalising the report, this log and the submission archives | Yes - see below |
| Claude Code (Anthropic, Claude desktop app, with shell access to the author's Windows PC; 2026-11-15 and 2026-11-25) | Local setup (Python 3.12, venv, CUDA torch), running tests / checkpoint check / data checks / SKU-110K test subset / validation tuning / test evaluation / demo, fixing the bugs found, the teacher-spec audit (`E:\CV\work\audit`), the reconstructed training record, the draft IEEE report, the local git commit | Yes - see sections 3 and 5 |

## 2. What was delegated to the coding agent

* Reading the brief and turning F1-F7, A1-A6 and C1-C14 into a work plan.
* Inspecting the downloaded Grocery Products archive and working out the file formats
  (`bb/*.csv` corner-point boxes, `planos/*.json` neighbour graphs with Italian keys).
* Design and implementation of every module in `shelfaudit/`, the unit tests, the Colab notebook,
  the Gradio demo and the documentation.
* Running the CPU-only experiments (recognition, open-set, compliance with ground-truth boxes).
* Drafting the report from the measured result files.

## 3. What went wrong or had to be corrected (kept on purpose)

| # | Problem | How it was noticed | What was done |
|---|---|---|---|
| 1 | The official GP-180 download (University of Bologna server) could not be reached. | Connection refused from two machines. | The annotations shipped inside the Grocery Products archive (`bb/`, `planos/`) were used instead. The brief says 70 images; the archive holds 74 annotation files of the final batch, 72 with a consistent planogram. We use 20 val / 50 test and keep 2 spare. |
| 2 | 104 of 939 GP-180 instances reference studio images that are not in the official 3,235-image list (`TrainingFiles.txt`). | Cross-check of labels against the list. | The gallery is every Food reference image in the archive outside the `original(s)` folders (3,286 images). |
| 3 | The first idea for open-set rejection (one cosine threshold on DINOv2 similarity) rejected only about 20 % of unknown products on validation. | Validation experiment. | Looked at the failures: unknown products were matched to flavour variants in other colours. Added classical colour verification, CLIP and a margin-based confidence (validation only). |
| 4 | Squashing crops to a square lost 7 points of top-1 against padding. | Validation experiment. | Crops are padded to a square. |
| 5 | The first violation generator allowed several edits per shelf row; a removal next to an insertion is then indistinguishable from "everything shifted by one", so the expected answer was not unique. | A unit test with a perfect observer failed in 2 of 300 random planograms. | At most one edit per row; 2,000 random planograms now pass. |
| 6 | Gap penalty 1 in the sequence alignment reported a swapped pair as "one missing + one extra". | Hand-worked example while designing the unit tests. | Gap penalty 2, mismatch penalty 1. |
| 7 | The built-in image cache of the detector library stores full-resolution arrays (about 200 GB for SKU-110K). | Reading the library source before the first GPU run. | Training images are shrunk once to 1280 px while downloading. |
| 8 | CLIP was first loaded with the wrong activation variant (a library warning about QuickGELU). | Warning in the log. | Use the `ViT-B-32-quickgelu` definition that matches the OpenAI weights. |
| 9 | A two-point test of our AP function expected 1.0 and 0.5. | Unit test failed (0.995 and 0.625). | The function follows the 101-point interpolated convention of the detector library, so the test was corrected, not the function. |
| 10 | The open-set estimate on validation (37 unknown crops) was far too optimistic: 68 % rejection on validation, 38 % in a first test run of an ablation variant. | First end-to-end smoke test. | No parameter was changed after seeing the test number. A leave-product-out simulation on validation (235 simulated unknowns) was added as a more reliable check; it agrees with the test result. Reported as a missed target with gap analysis. |
| 11 | Detector recall on GP-180 was 47 % with the default 640 px input. | Validation run with the stand-in detector. | GP-180 photos are close-ups; products are 3-4 times larger than in SKU-110K. Smaller inference sizes were added (95 % at 320 px) and the size is chosen on validation. |
| 12 | Pre-flight audit before the GPU run found blockers: (a) a failed shell command in the notebook did not stop "Run all"; (b) torch.hub's GitHub API check is often rate-limited on Colab; (c) an interrupted SKU-110K download would have been mistaken for a complete one; (d) a short continuation session after a disconnect could overwrite a better `best.pt`; (e) several report artifacts (open-set curves, examples, failure causes, raw latency logs, detector PR plots on the test subset) were not generated. | Code review of every notebook cell and evaluation path; smoke test of `tune` + `evaluate` with all methods on a small protocol. | Fail-fast command runner; pinned DINOv2 commit with a git-clone fallback; download-complete marker; `completed` flag + fitness comparison between sessions; new figure/example/failure exporters; `--skip-done` resume. |
| 13 | A4: the default open-set rule rejects only about 35 % of unknown products in a leave-product-out check on validation. | Validation experiment. | Added alternative rules (other cue weights, top-1/top-2 ratio, z-norm class-wise calibration) chosen on validation only, default kept as fallback; about 43 % on validation - still far below 70 %. |
| 14 | In the smoke test (21 validation crops) the rule chosen on validation over-fitted (24 pp drop on test). | Smoke test. | Real validation has 235 known + 235 simulated unknown crops and the budget is 3 pp (2 pp safety margin); the test report shows default and chosen rule side by side. |
| 15 | Moving from Colab to the Windows PC after training: the trained weights could be confused with the pretrained file, an accidental `train` could start a new training run, tuning or results made with other weights (second Drive account) could be mixed in, and a local GPU timing could be read as a T4 number. | Review of the recovery plan (2026-11-15). | `check-weights` (class list, training data, validation metrics, SHA-256); `train` refuses without a record unless `--force`; `adopt` re-uses indexes/caches and accepts tuning only after re-measuring its validation recall with the local weights; `evaluate` needs current tuning and refuses to mix results (`run_identity.json`); A6 is labelled "not measured on T4" on other hardware; SKU-110K `--test-only` keeps just the 600 test images. |

| 16 | Local run (2026-11-15): `check-weights` rejected the real checkpoint because Ultralytics names the single class `item` (not `object`) when `single_cls=True`. | Step failed on the PC. | Accept `{0: 'item'}` only when the checkpoint records `single_cls=True`; the other checks are unchanged. |
| 17 | Local run: `LocalIndex.load` re-read the whole `.npz` array once per product (3,286 copies) → out of memory in the ORB workers. | `ArrayMemoryError` during `tune`. | Read each array once. Same data, same scores. |
| 18 | Audit (2026-11-15): 46 of 250 injected test planograms violated outside 10-20 % (rounding of the slot count). | Independent check script (`E:\CV\work\audit`). | Slot count clamped to ⌈0.10·T⌉…⌊0.20·T⌋; new unit test; tuning + test evaluation re-run into `results_v2` (v1 kept). |
| 19 | Audit: the Ultralytics validator skipped the truncated `test_274.jpg`, so A1 used 599 images while `detector.json` said 600; it also re-saved 37 SKU-110K test JPEGs in place. | Independent A1 re-computation. | `detector.json` now records the images actually scored and the ignored files. |
| 20 | Audit: ORB per-crop latency used 20 runs (C9 asks for ≥ 100); per-crop latency was missing from the summary table (F2); the README had no dataset URLs/dates (C2); the viva guide used a validation image. | Requirement-by-requirement audit. | 100 runs for every method; latency columns added; README provenance table; viva guide uses test image `s2_11` on a copy of the index. |
| 21 | Own-products rehearsal (2026-11-25): swapping two near-identical packages of one brand was **not** flagged, and the first slider label wrongly claimed that a higher threshold makes the whole audit stricter (it only relabels facings that do not match their slot: UNKNOWN vs MISPLACED). | Stand-in rehearsal with photos cut from other shelf images; slider tested at 0.5 / 1.41 / 2.4. | The demo guide asks for clearly different products and documents the limit; slider label, viva guide and rubric guide corrected. |
| 22 | Report check before submission (2026-12-07): the author list differed between the Word copy (1 author) and the other copies (2 authors); the placeholder "[Authors: state each author's individual contributions here before submission.]" was still in the report; the report did not describe the Recognize - Remember - Review demo added on 2026-11-25; the AI-usage summary was not attached as an appendix (C13); the `.tex` had never been compiled; the PDF was older than the Word copy. | Reading every report file side by side. | Single author (Saif Ahmed Digonto) everywhere; author-contribution paragraph; new Section VII with Figs. 7-8 from a fresh rehearsal; Appendix A (AI-usage summary); LaTeX compiled with IEEEtran 1.8b (full 8 pages, public 7); table grid widths set so LibreOffice / Google Docs render the Word tables correctly. No number changed. |
| 23 | Viva-change rehearsal (2026-12-07): a hand edit that made one slot expect the look-alike `Food/Tea/45` instead of `Food/Tea/44` was **not** flagged; an edit to a clearly different product (`Food/Coffee/12`) was flagged exactly. | Rehearsal through the demo GUI (cloud copy of the gallery). | Documented in the report (Section VII) and in the viva cheat sheet; no method change (it would have to be re-validated). |
| 24 | Helper scripts in `scripts/audit/` and `scripts/report/` had the old `E:\CV` paths written into the code. | Path check for C10. | They now read the folder from the environment variable `CSE437_CV` / `CSE437_REPORT_DIR` (default `D:\CV`). |

## 4. What the agent could NOT do

* The first (sandbox) agent had no GPU: detector training ran on Colab (Tesla T4, per the author's record). On
  2026-11-15 a second agent (Claude Code) ran tuning, test evaluation and the demo **on the author's Windows PC**
  (RTX 3050 Laptop GPU) through the project's scripts (`docs/LOCAL_WINDOWS.md`).
* No agent ran anything on a Colab **T4** after training, so no T4 inference latency exists (A6).
* An agent cannot vouch for what the author understands, nor judge the live demo on the viva day.

## 5. What was done, checked and verified (written by the AI assistant from the records; last update 2026-12-09)

This section separates four things: (5.1) work done by AI tools, (5.2) tests and checks run by AI tools,
(5.3) what the records show the author did himself, and (5.4) what the author has **not** done himself. Nothing
in 5.3 is claimed without a record.

### 5.1 Work performed by AI tools

| Date | Work | Tool | Evidence |
|---|---|---|---|
| 2026-11-14 | All code in `shelfaudit/`, tests, Colab notebook, configs, split lists + SHA-256 (first commit), docs | Claude (sandbox agent) | git history (9 commits), sections 2-3 |
| 2026-11-14/15 | Detector training on Colab (YOLO11s, 17 epochs, 1.705 h). The notebook and code were AI-written; the notebook was run in the author's Colab session. | Claude (code) + author (ran Colab) | checkpoint `E:\CV\sku110k_yolo11s.pt`; `E:\CV\work\runs\detector\TRAINING_RECORD_RECONSTRUCTED.md` |
| 2026-11-15 | Migration to the Windows PC: installed Python 3.12.10 next to 3.14, ran `setup.ps1` (torch 2.14.1+cu126), checked CUDA on the RTX 3050 | Claude Code | `E:\CV\work\logs\setup.log`, `gpu_check.log` |
| 2026-11-15 | **Fix: single-class checkpoint name.** `check-weights` expected class name `object`; Ultralytics stores `item` when `single_cls=True`. `{0: 'item'}` is now accepted only together with `single_cls=True`. | Claude Code | section 3 #16; backup `E:\CV\_backup\code_fixes_20261115_184015` |
| 2026-11-15 | **Fix: LocalIndex memory.** `LocalIndex.load` re-read the full `.npz` array for each of 3,286 products → out of memory; now each array is read once (same data, same scores). | Claude Code | section 3 #17 |
| 2026-11-15 | Streamed the 600-image SKU-110K test subset, validation tuning, test evaluation (v1), packaging | Claude Code | `E:\CV\work\logs\*.log`, `E:\CV\work\results` |
| 2026-11-15 | Teacher-spec audit: dataset provenance, git history read without git, code review, independent metric re-computation | Claude Code (+ a web-reading sub-agent for the dataset pages) | `E:\CV\work\audit\*.md` |
| 2026-11-15 | **Fix: F5 rate rounding.** 46/250 injected test planograms were outside 10-20 %; the slot count is now clamped to the range. Validation tuning and test evaluation were re-run into `results_v2` (v1 kept). | Claude Code | section 3 #18; `audit\CORRECTIONS_LOG.md` |
| 2026-11-15 | **A1 image count corrected.** The validator skipped the truncated `test_274.jpg`: A1 is on 599 images, not 600. ORB latency now 100 runs; per-crop latency in the summary; README dataset provenance; viva guide on a test image. | Claude Code | section 3 #19-20 |
| 2026-11-15 | Reconstructed C3 training record from the checkpoint (labelled as reconstruction) | Claude Code | `E:\CV\work\runs\detector\` |
| 2026-11-15 | Draft IEEE report (`E:\CV\work\report\`), this draft section, local git commit (not pushed) | Claude Code | report files, `git log` |
| 2026-11-25 | Integrity check after the storage relocation E:\CV → D:\CV: archive manifests, recorded hashes, git fsck, dataset decode, live audit; `configs/local.yaml` repointed to D: | Claude Code | backup `D:\CV\_backup\relocation_20261125_114646` |
| 2026-11-25 | Tailoring to the teacher's Recognize - Remember - Review rubric: batch enrolment (`enroll.py`, `enroll`), dated audit history (`history.py`, `history`), demo tabs Audit / Gallery / History with a session-only threshold slider, `scripts/windows/demo.ps1` (gallery copy), `docs/RECOGNIZE_REMEMBER_REVIEW.md`, 3 new unit tests | Claude Code | backup `D:\CV\_backup\tailoring_20261125_115819`; section 3 #21 |
| 2026-12-07 | **Report finalised** from the single source `scripts/report/report_content.py`: single author, author-contribution paragraph instead of the placeholder, Section VII (demo: recognize, remember, review) with two figures from a new rehearsal, Appendix A (AI-usage summary), `.tex` compiled with pdflatex + IEEEtran (`CSE437_P5_IEEE_Report.pdf`, 8 pages; public copy 7 pages); Word copies rebuilt from the same source | Claude (claude.ai session with a cloud sandbox) | `D:\CV\work\report\`; section 3 #22 |
| 2026-12-07 | This log completed for a single-student project; README, viva guide and rubric guide updated; Bengali viva cheat sheet `docs/VIVA_CHEATSHEET_BN.md`; one-click launcher `START_DEMO.bat`; helper scripts read their folder from the environment | Claude | git diff of this date (committed by Claude Code, see HANDOFF) |
| 2026-12-07 | New archives: `D:\CV\final_submission_outputs.zip` (no dataset images) and `D:\CV\final_private_evidence.zip`, plus `D:\CV\SUBMIT\` with the files to hand in; old archives backed up | Claude | `D:\CV\_backup\final_deliverables_20261207\` |
| 2026-12-09 | **Online demo:** public mode of the demo (`demo.public_mode`: no dataset photos, a private gallery copy and audit history per browser tab, deleted when the tab closes, nothing written back), Hugging Face Space files `deploy/hf_space/`, build/publish script `scripts/deploy/build_hf_space.py`, one unit test; Bengali practice sheet `D:\CV\VIVA_PRACTICE_BN.txt` for the viva change | Claude Code | backup `D:\CV\_backup\online_demo_20261209_001004`; git commit of this date |
| 2026-12-09 | **Online link from the PC:** Hugging Face refused the Space (HTTP 402, PRO needed) and Windows Defender blocked Gradio's share-link helper (`PUA:Win32/FRProxy`), so the demo got a free Cloudflare quick tunnel: key `demo.tunnel` (public mode only), launcher `START_ONLINE_DEMO.bat`, cloudflared 2026.12.0 in `D:\CV\tools\cloudflared` (downloaded with the author's consent, SHA-256 and signature checked); public mode never offers dataset photos; one unit test | Claude Code | backup `D:\CV\_backup\online_link_20261209_004943`; git commit of this date |
| 2026-12-09 | **Code on GitHub:** checked the whole git history before publishing (no dataset image, video, trained weight, full report, token or personal e-mail address); added the author's empty public repository as `origin` and pushed `main` (15 commits) after the author signed in to GitHub in person; README, HANDOFF and the audit notes point to the repository | Claude Code | https://github.com/XSaif2077/Computer-Vision; backup `D:\CV\_backup\github_link_20261209_104136` |

### 5.2 Tests and checks performed by AI tools (not by the author)

| Check | Result | Evidence |
|---|---|---|
| Unit tests `python -m pytest -q` | 21 passed (v1), **22 passed** after the F5 fix (new rate test) | `E:\CV\work\logs\run_local_v2.out` |
| Checkpoint check `check-weights` | 4/4 checks OK; SHA-256 `082de873…` unchanged before/after all runs | `results_v2\detector_checkpoint.json`, `E:\CV\_backup\sku110k_yolo11s.sha256.txt` |
| Split hashes `python -m shelfaudit splits` | all 7 lists match; also byte-identical to the first git commit (2026-11-14 15:32) | `audit\evidence_git_history.json` |
| Independent re-computation of A1-A5 with separately written metric code | A1 0.9325 (own AP, 599 images) vs Ultralytics 0.9368; A2, A3, A4, A5 identical | `audit\reproduction\*.json`, `audit\METRIC_REPRODUCTION.md` |
| Violation-injection answers re-derived (250 test injections) | 0 problems; 250/250 within 10-20 % after the fix | `audit\reproduction\F5_injection.json` |
| Viva rehearsal (remove 2 SKUs, re-add, hand-edit planogram, audit) on test image s2_11, on a copy of the index | worked, 53 s in total | `E:\CV\work\audit\viva\viva_log.txt` |
| Gradio demo opened and used in the browser (v1 and after the fixes) | audit, inject and downloads work | `audit\METRIC_REPRODUCTION.md` |
| Failure images opened and looked at (3 of 25) | genuine crops; grouping plausible | `audit\METHODOLOGY_AUDIT.md` |
| 2026-11-25 relocation check | 474/474 + 47/48 archived files byte-identical (the 1 difference is the author's own Word edit of the report); checkpoint and dataset archive hashes match; git fsck clean; 11,297 dataset images decode; live audit of s2_11 identical to 15 Nov | this session's log; `docs/RECOGNIZE_REMEMBER_REVIEW.md` |
| 2026-11-25 own-products rehearsal (stand-in photos cut from other shelf photos) | remember 4/4, day-1 audit 100 %, removed product and different-product swap flagged, near-identical swap **not** flagged; history, slider and all three demo tabs work; 25 unit tests pass | `docs/RECOGNIZE_REMEMBER_REVIEW.md` §6 |
| 2026-12-07 unit tests in the AI's Linux sandbox (Python 3.12, CPU) on the final code | 25 passed | this session |
| 2026-12-07 viva change through the demo GUI on held-out test image `s2_11` (copy of the gallery, CPU-only sandbox) | reference 100 %; `Food/Tea/44` and `Food/Tea/45` forgotten -> 27.3 % (8 facings MISPLACED as a look-alike); both re-added (about 1 s each on CPU) -> 100 %; hand edit to `Food/Coffee/12` flagged exactly -> 90.9 %; hand edit to the look-alike `Food/Tea/45` not flagged | report Figs. 7-8; `docs/VIVA_CHEATSHEET_BN.md` |
| 2026-12-07 report checks | every number traced to `results_v2` / audit files (unchanged since 2026-11-15); PDF compiled without errors or overfull boxes; 8 pages (public 7); Word copies 8 / 7 pages in LibreOffice; pages looked at one by one | `D:\CV\work\report\` |
| 2026-12-07 archive check | public zip: no `.jpg`, no dataset-derived image, no full report; private zip holds the dataset-derived evidence | `MANIFEST.txt` inside each zip |
| 2026-12-08 Windows check by Claude Code on the project PC (RTX 3050): `pytest -q`, `shelfaudit splits`, `D:\CV\START_DEMO.bat`, Word page count | 25 passed; all 7 split lists match their SHA-256; the launcher started the demo, which answered at http://127.0.0.1:7860 after 73 s with the tabs Audit / Gallery / History, and only the demo was stopped again (no fix needed); Word (read-only) counts 8 pages for `CSE437_P5_IEEE_Report.docx`, the PDFs have 8 (full) and 7 (public) pages | this Claude Code session; commit "Final deliverables: ..." |
| 2026-12-09 checks by Claude Code on the project PC: `pytest -q`; the built Space folder `D:\CV\hf_space` run locally on CPU only (GPU hidden, port 7861) and used by two API clients with test image `s2_11` (local only, never uploaded) | 26 passed; the folder holds no image file and the detector and gallery index are byte-identical to the evaluated ones; ready after 10-14 s; draft planogram 3.3 s, audit 100 % against it (1.78 s pipeline time on CPU), hand edit of one slot flagged (92.9 %); a product forgotten / remembered by one visitor was not seen by the other (3,285 vs 3,286 products); the stored gallery file was not changed; a visitor's history folder was deleted after it disconnected | this Claude Code session |
| 2026-12-09 checks by Claude Code through the public Cloudflare link, with a synthetic shelf picture only (no dataset photo sent): `pytest -q`; `D:\CV\START_ONLINE_DEMO.bat` started from the app's Terminal; two API visitors; the page in a browser | 27 passed; the window showed the public link about 1-1.5 min after the start; the page loaded in a browser and a gallery search answered through the link; draft 1.9-2.0 s and audit 3.9-4.0 s over the link (0.30 s pipeline time on the RTX 3050); a product forgotten by one visitor was not seen by the other (3,285 vs 3,286); closing the window ended the demo and the tunnel | this Claude Code session |
| 2026-12-09 checks by Claude Code before and after the GitHub push | before: the only images in the history are the 6 report charts and diagrams; no video, weight, archive, full report or embedded notebook output; a token/key scan of all 15 commits found nothing; the images inside the current and the older public `.docx` are byte-identical to those charts, and the images inside both public PDFs are those charts (sizes and pixels compared; the older PDF holds them scaled down); the commit e-mail is `saif@users.noreply.local`. After: the GitHub API shows the repository public with the same 104 files and 15 commits (head `157a7e0`) | this Claude Code session |

### 5.3 What the records show the author did

* Chose Project 5, provided the course brief, the Grocery Products archive (`E:\CV\Grocery_products.7z`, on the
  PC since 2026-11-13) and the trained checkpoint downloaded from Google Drive (on the PC since 2026-11-15 16:31).
* Set the working rules for the AI assistants in his requests (for example: never retrain the detector, never tune
  on test data, never report local GPU latency as T4 latency, back up before editing, do not claim untested work).
* Ran the Colab training session (the AI tools had no Colab access) and gave the AI assistants access to his PC.
* Asked for, and approved, the local run, the audit and the documentation in chat with the AI assistant.
* Moved the project from `E:\CV` to `D:\CV` after a storage fault (2026-11-24) and shared the teacher's new
  Recognize - Remember - Review grading announcement (2026-11-25).
* Corrected the author list of the AI-drafted report in Word (2026-11-21) and confirmed on 2026-12-07 that this
  is a single-author project; decided what is submitted.
* On 2026-12-09 asked for an online demo, signed in to Hugging Face in person, and chose a public GitHub repository
  and, after Hugging Face asked for a paid plan, the free Cloudflare link from the project PC. Created the empty
  public GitHub repository `XSaif2077/Computer-Vision` and signed in to GitHub in person for the push.

### 5.4 What the author has not done himself (as of 2026-12-07)

The author asked the AI assistant to finish the remaining work without his involvement. Therefore:

* He has **not** re-run the unit tests, the split-hash check or the metric reproduction himself; all checks in
  5.2 were run by AI tools.
* He has **not** checked each report number against `results_v2\summary.md` himself, nor looked at all 25
  failure images.
* He has **not** rehearsed the demo or the live viva change himself; they were rehearsed by AI tools (5.2).
* The training GPU (Tesla T4) rests on his own record; the original Colab console log was not kept.

If the author does any of these before the viva, a dated line can be added here. The brief requires that he can
explain any line of the submitted code at the viva (C13); `docs/VIVA_GUIDE.md` and `docs/VIVA_CHEATSHEET_BN.md`
are written for that.
