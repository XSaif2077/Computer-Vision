# HANDOFF - where the project stands (updated by the AI assistant at every milestone)

_Last update: 2026-12-09 (Dhaka), project in D:\CV_

## State
_2026-12-09, later still: CODE ON GITHUB (Claude Code)._ The owner created the empty public repository
https://github.com/XSaif2077/Computer-Vision and signed in to GitHub in person (Git Credential Manager, in the
browser; the sign-in is now stored on this PC, so later pushes need only `git push`). Before the push the whole
history was checked: no dataset image, video, trained weight or full report (the report files are the text sources
and the public copy; every image inside the current and the older public .docx/.pdf is one of the charts in
`docs/report/figures/`), no token or key, and the commit e-mail is the placeholder `saif@users.noreply.local`.
`main` was pushed (15 commits, 104 files, head `157a7e0`); the GitHub API shows the same files and commits. This
note is the next commit, pushed the same way. Backups: `D:\CV\_backup\github_link_20261209_104136`.

_2026-12-09, later: ONLINE DEMO LIVE from the project PC (Claude Code)._ Hugging Face refused to create the Space
after the owner signed in (HTTP 402: Gradio Spaces on the free CPU need PRO; nothing was uploaded). Gradio's own share
link failed: Windows Defender blocks its helper frpc as `PUA:Win32/FRProxy` (the file is genuine, its SHA-256 equals
Gradio's checksum). The owner chose a free Cloudflare quick tunnel instead: `D:\CV\tools\cloudflared\cloudflared.exe`
(2026.12.0 from the official GitHub release, SHA-256 equal to the release notes, signed by Cloudflare, Inc.), new key
`demo.tunnel` (refused outside public mode) and `scripts/windows/START_ONLINE_DEMO.bat` (+ copy
`D:\CV\START_ONLINE_DEMO.bat`, port 7861): its window prints a `https://....trycloudflare.com` link that works while
the window is open. Public mode now never offers the dataset photos, even on this PC. Checked through the public link
with a synthetic shelf picture only (no dataset photo sent): the page works in a browser, two API visitors stayed
separate, draft 1.9 s, audit 3.9 s (0.30 s on the RTX 3050); closing the window stopped the demo and the tunnel.
27 tests pass. Backups: `D:\CV\_backup\online_link_20261209_004943`. The GitHub push waits for the owner's empty
public repository.

_2026-12-09: ONLINE DEMO prepared (Claude Code on the PC)._ The demo has a **public mode** for a Hugging Face Space
(`demo.public_mode`; no dataset photos, a private gallery copy and audit history per browser tab, deleted when the
tab closes, nothing written back to the stored gallery). New: `deploy/hf_space/` (entry point, Space card, CPU
requirements), `scripts/deploy/build_hf_space.py` (assembles `D:\CV\hf_space` from the repository, the checkpoint and
the evaluated gallery index; refuses image/video/document files; `--publish OWNER/NAME` uploads), one unit test
(26 pass). The built folder was run locally on CPU only: two API visitors stayed separate, a hand edit was flagged,
a closed visitor's history was deleted. Local mode (START_DEMO.bat) is unchanged. Bengali practice sheet for the viva
change: `D:\CV\VIVA_PRACTICE_BN.txt`. Publishing (Space + public GitHub repository) waits for the owner's sign-in.
Backups: `D:\CV\_backup\online_demo_20261209_001004`.

_2026-12-07: FINAL DELIVERABLES (claude.ai session; the author asked for everything to be finished without his
involvement)._ Single-student project confirmed: author **Saif Ahmed Digonto** only, everywhere. Report finalised
from `scripts/report/report_content.py`: author-contribution paragraph (placeholder gone), new Section VII
"Demo Application: Recognize, Remember, Review" with Figs. 7-8 (GUI rehearsal of the viva change on test image
s2_11: forget 2 products 27.3 %, re-add 100 %, hand edit to Food/Coffee/12 flagged 90.9 %), Appendix A (AI-usage
summary). PDF compiled from the `.tex` with pdflatex + IEEEtran 1.8b: full 8 pages, public 7 pages; Word copies
rebuilt (8 / 7 pages in LibreOffice). AI-usage log completed for one student (section 5 honest: the author has not
re-run checks himself). Compliance matrix / remaining gaps updated (PASS 20, PARTIAL 4, FAIL 2 = A4 + C1,
NOT MEASURED 1 = A6 on T4). New: `docs/VIVA_CHEATSHEET_BN.md` (Bengali), `scripts/windows/START_DEMO.bat` (+ copy
`D:\CV\START_DEMO.bat`), helper scripts read `CSE437_CV` / `CSE437_REPORT_DIR` instead of `E:\CV`. New archives
`D:\CV\final_submission_outputs.zip` / `final_private_evidence.zip` and the hand-in folder `D:\CV\SUBMIT\`;
old archives in `D:\CV\_backup\final_deliverables_20261207\`. 25 unit tests pass (AI's Linux sandbox).
**Verified on the Windows PC on 2026-12-08 (Claude Code):** `pytest` gave 25 passed and `shelfaudit splits`
matched all 7 SHA-256 hashes, `D:\CV\START_DEMO.bat` started the demo (it answered after 73 s with the tabs
Audit / Gallery / History) and was stopped again without needing a fix, Word counts 8 pages for
`CSE437_P5_IEEE_Report.docx` (PDFs: full 8, public 7), and these changes are committed locally (not pushed).

_2026-11-25: MOVED to `D:\CV` after a storage fault (E: is gone) and TAILORED to the teacher's new
Recognize - Remember - Review rubric._ Everything verified intact on D: (archive manifests, hashes, git fsck,
dataset decode, live audit identical to 15 Nov); `configs/local.yaml` repointed to D:. New: batch enrolment
(`enroll`), dated audit history (`history`, *History* tab), demo tabs Audit / Gallery / History with a session-only
threshold slider, `scripts/windows/demo.ps1` (works on a gallery copy), `docs/RECOGNIZE_REMEMBER_REVIEW.md`
(rubric mapping, demo with own products, rehearsal results). 25 tests pass. Not committed yet. Open: own-products
demo with real photos, author list, old `E:\CV` paths in the
audit/AI-log/LOCAL_WINDOWS documents, refresh of the submission archives.

_2026-11-15 night: TEACHER-SPEC AUDIT done (`E:\CV\work\audit\FINAL_COMPLIANCE_MATRIX.md`)._ Fixes: F5 rate now
always 10-20 %, A1 records 599 scored images (truncated test_274.jpg), ORB latency 100 runs, crop latency in
summary, README dataset provenance, viva guide on test image s2_11. Re-tuned + re-evaluated into
`E:\CV\work\results_v2` (v1 kept): A5 82.1 % / 8.2 %, all other numbers unchanged. NOT committed (no git on PC).
Still open: IEEE report (C12), AI log section 5 (C13), A4 MISS, A6 on T4, git commit + remote.

_2026-11-15 evening: LOCAL RUN COMPLETE on the Windows PC (RTX 3050 Laptop, Python 3.12.10, torch 2.14.1+cu126)._
Test results: A1 0.937 PASS, A2 97.1 % PASS, A3 80.5/97.0 % PASS, A4 40.3 % MISS, A5 82.5 %/8.2 % PASS,
A6 not measured on T4 (RTX 3050 p95 0.56 s, CPU p95 3.21 s). Details: `E:\CV\work\LOCAL_RUN_REPORT.md`,
`E:\CV\work\results\summary.md`; package `E:\CV\local_outputs.zip`. Two code fixes (backups in
`E:\CV\_backup\code_fixes_20261115_184015`): `check-weights` accepts the class name 'item' that Ultralytics uses
for single_cls training; `LocalIndex.load` reads the npz arrays once (it ran out of memory with the full gallery).

_2026-11-15 (Dhaka): moved to the Windows PC._ Colab cells 1-6 finished: the detector is TRAINED
(YOLO11s, 17 epochs, 1.706 h, VALIDATION mAP@0.5 0.937, `MyDrive/cse437_p5/sku110k_yolo11s.pt` on
Drive account 1). Colab then lost the GPU; the rest runs locally - see `docs/LOCAL_WINDOWS.md`.
21 unit tests pass; the local flow (`check-weights`, `prepare-sku110k --test-only`, `adopt`, `tune` skip,
`evaluate --skip-done`, `pack`) was tested end to end on CPU with a small protocol. NOT tested by the
assistant: the PowerShell scripts (no PowerShell in its sandbox), CUDA on the PC, the real checkpoint.

(Historical next step of 2026-11-15, done: checkpoint downloaded, Python 3.12 installed, `setup.ps1` and
`run_local.ps1` run.)

## Still to do (2026-12-09)
* The code is on GitHub (https://github.com/XSaif2077/Computer-Vision, public): after any new commit, run
  `git push` (the GitHub sign-in is stored on this PC).
* Author: practise the viva change with `D:\CV\START_DEMO.bat` and `D:\CV\VIVA_PRACTICE_BN.txt`; read
  `docs/VIVA_CHEATSHEET_BN.md`.
* Optional: A6 latency on a Colab T4; a Hugging Face Space if a PRO account is available
  (`scripts/deploy/build_hf_space.py --publish OWNER/NAME`).

## What to expect (from CPU smoke tests - NOT reportable numbers)
* A1: stand-in YOLO11n (598 images, 6 epochs) already reached mAP@0.5 0.83 -> the real run should pass.
* A2: recall on GP-180 depends on the inference size: 47 % at 640 px, 95 % at 320 px (products are
  close-ups). `tune` picks the mode on validation.
* A3: about 83 % top-1 / 96 % top-5 on test crops (variant without gallery augmentation) -> pass.
* A4: about 38 % rejection at -6 pp -> expected MISS. A leave-product-out simulation on validation
  (every crop also used as an unknown product; 235 instead of 37 samples) confirms about 35-50 %.
  Idea measured on validation only: SIFT+RANSAC inlier coverage adds about +12 pp (not integrated).
  Report this honestly as a gap (C8).
* A5: with annotated boxes about 93 % detected / 5 % false alarms (validation, margin 0.2); with the
  stand-in detector 72 % / 9 %. Depends on the real detector.
* A6: CPU about 5 s per image (recognition dominates); T4 should be well under 1 s.

## Decisions (do not change without a reason)
Seed 437; gallery 3,286 images; split 20/50/2; main method `fusion` (DINOv2 ViT-S/14 + CLIP ViT-B/32
+ colour layout 1.0 + hue 0.5, margin confidence); alignment mismatch 1 / gap 2; one injected edit per row;
crops padded to square; detector YOLO11s at 960 px, 1.7 h budget, train images stored at 1280 px.
