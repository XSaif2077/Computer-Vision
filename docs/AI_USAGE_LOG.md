# AI-usage log (requirement C13)

Coding agents and LLMs are permitted by the brief (C1). This log records honestly what was delegated,
what failed, and what the team verified or changed. **Team: fill in the last section before submission.**

## 1. Tools used

| Tool | Used for | Kept? |
|---|---|---|
| ChatGPT (one prompt) | A first roadmap of the project | Not used for code. Its roadmap was read by the coding agent only. |
| Gemini (one prompt) | A second roadmap | Not used for code. |
| Claude (Anthropic, agentic session with access to the project folder) | Reading the brief, inspecting the dataset, writing all code in this repository, running the CPU experiments, drafting the documentation and report | Yes - see below |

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

## 4. What the agent could NOT do

* It has no GPU. Detector training ran on Colab (T4); tuning and test evaluation were run by the team
  on their own PC (`docs/LOCAL_WINDOWS.md`). The Windows PowerShell scripts could not be executed in the
  agent's Linux sandbox; the Python commands they call were tested there.
* It cannot judge the result of the live demo on the viva machine.

## 5. What the team verified or changed (TO BE COMPLETED BY THE TEAM)

- [ ] Ran `python -m pytest -q` locally: ___ tests passed on ___ (date).
- [ ] Ran the Colab notebook end to end on a T4; `results/summary.md` matches the numbers in the report.
- [ ] Checked `splits/SHA256SUMS.txt` with `python -m shelfaudit splits`.
- [ ] Read every module with `docs/VIVA_GUIDE.md` and can explain it. Notes on what we changed:
  - ...
- [ ] Looked at the failure-case images and agree with the grouping in the report (or changed it):
  - ...
