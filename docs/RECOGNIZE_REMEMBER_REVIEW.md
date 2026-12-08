# Recognize · Remember · Review — how this project meets the teacher's rubric

_Written 2026-11-25 for the teacher's new grading announcement. All numbers come from
`D:\CV\work\results_v2` (held-out test data); the rehearsal results in section 6 were measured on 2026-11-25._

The announcement (summary): any computer-vision project is accepted, and more complex and effective projects get
more marks. **Pass (7–8 marks):** at least one *recognizer*; extra features such as controlling the PC raise the
mark. **Full marks (13):** a system that can **recognize, remember and review/test**. The teacher's example is
attendance: photograph 50 students once, and the next day the system recognizes everyone in a class photo and
records attendance. 100 % accuracy is not expected, but better accuracy earns more marks.

## 1. Where the project stands

| Rubric level | What the teacher asks | What this project does | Where to show it |
|---|---|---|---|
| Pass (7–8) | at least one recognizer | YOLO11s product **detector** (trained on SKU-110K) + **retrieval recognizer** (pretrained DINOv2 + CLIP + colour check) over 3,286 products, with "unknown" for products it does not know | Audit tab; `python -m shelfaudit audit` |
| Extra marks | more features | planogram compliance per slot (correct / misplaced / missing / unknown), violation injection, add or forget products without retraining, annotated photo + JSON/CSV, GUI and CLI, threshold slider, dated history | all three tabs |
| Full marks (13) | **recognize + remember + review/test** | **Remember:** one photo per product, several at once, saved to disk (`enroll`, Gallery tab). **Recognize:** every product in a new shelf photo (upload or camera). **Review:** per-slot report against the expected layout, annotated photo, CSV, and a **dated history** of every audit (History tab, `history`) | `scripts\windows\demo.ps1` |
| Accuracy | as good as possible | measured on held-out test photos (section 3) | `results_v2\summary.md` |

It also follows the hint in the teacher's prompts to *use pretrained AI models*: YOLO11s (COCO-pretrained,
fine-tuned), DINOv2, CLIP and ResNet-50 are all pretrained. Only the detector was fine-tuned (1.7 GPU-hours); the
recognizer is never retrained.

## 2. The attendance analogy

| Teacher's attendance example | This project |
|---|---|
| 50 students registered from their photos | 3,286 products remembered from **one** studio photo each; more are added from your own photos (`enroll`, Gallery tab) |
| face encodings stored in a file | DINOv2 + CLIP embeddings + colour descriptors in the gallery index (`index.npz`, `meta.json`) |
| next day: a class photo | a shelf photo (dataset, upload or camera) |
| the class list / seating plan | the **planogram**: which product should stand where |
| present / absent | **correct** / **missing** |
| a face the system does not know | **unknown** product (not in the gallery) |
| a student in the wrong seat | **misplaced** product |
| attendance sheet with date | **History** tab / `audit_history.csv`: one dated row per audit + annotated photo + JSON/CSV |

## 3. Accuracy on held-out test data

| What | Result | Target in the course brief |
|---|---|---|
| Products found on 50 test shelf photos | **97.1 %** (639 of 658) | ≥ 85 % |
| Detector on 599 SKU-110K test photos | mAP@0.5 **0.937** | ≥ 0.80 |
| Products identified (658 crops, 3,286 products) | **80.5 %** first guess, **97.0 %** in the top 5 | ≥ 65 % / ≥ 85 % |
| Planogram violations detected (504 injected) | **82.1 %**, with **8.2 %** false alarms | ≥ 80 % / ≤ 10 % |
| Unknown products rejected (134 crops) | **40.3 %** at −4.4 points of known accuracy | ≥ 70 % — **missed** |
| Time per shelf photo | 0.38 s on an RTX 3050 laptop GPU, 1.96 s on the laptop CPU | (≤ 5 s on a Colab T4; not measured on a T4) |
| Remembering one product | about 0.1–0.3 s once the models are loaded | ≤ 30 s |

## 4. Demo A — the dataset (about 5 minutes)

Start the demo on a **copy** of the gallery, so nothing you add or forget changes the reported results:

```powershell
cd D:\CV\cse437-p5-shelf-audit
.\scripts\windows\demo.ps1          # open http://127.0.0.1:7860 ; add -Fresh to start from a clean copy
# or simply double-click D:\CV\START_DEMO.bat (same gallery copy; opens the browser when ready)
```

1. **Recognize** — *1 · Audit*: pick `s2_11 (test)`, click **Run audit**: 11 of 11 slots correct. Show the
   annotated photo, the per-slot table and the three downloads.
2. **Remember** — *2 · Gallery*: forget `Food/Tea/44` and `Food/Tea/45`, then audit again. The slots are
   flagged; they show up as the look-alike *Tea/46* (MISPLACED) rather than UNKNOWN, which is the open-set limit in
   section 7. Then add both back under *One product at a time* (leave the photo empty to use the dataset image)
   and audit again: back to 100 %.
3. **Review** — *1 · Audit*: **Inject violations**, then **Run audit** to see the flagged slots. Then
   *3 · History*: every audit appears with its date and time and the totals per day. Open an earlier audit and
   download the CSV.

## 5. Demo B — your own products (about 10 minutes): "attendance" with things on the table

**Before the viva**

* Choose 4–6 boxed products that look **clearly different** (different brands or colours). Do not use flavours of
  one brand: they look almost the same to the system (section 7).
* One photo per product (this is the "remember" photo): the **front face only**, filling most of the frame, plain
  background, even light, no glare. Name each file after the product: `parle_g.jpg`, `lux_soap.jpg`, …
* Start from a clean gallery copy: `.\scripts\windows\demo.ps1 -Fresh`.
* Rehearse the whole demo once with the real products and the real camera (section 6 explains what was tested).

**Live**

1. **Remember** — *2 · Gallery* → *Remember several products at once*: choose the photos, keep the prefix `My/`,
   click **Remember these products**. The products become `My/parle_g`, `My/lux_soap`, … in a fraction of a
   second each, with no retraining.
2. **Recognize, day 1** — put the products upright on a shelf or table, side by side, front faces to the camera,
   one to three rows. Photograph them (phone, or the camera button of the photo box) and upload. Type the photo
   name *Monday*. Click **Draft planogram from photo**: the system writes down what it sees, row by row. Correct
   any wrong ids so that the JSON shows the **intended** layout. This is your "class list": copy it into a
   text file, and name the planogram *my shelf*. Click **Run audit**; ideally every slot is correct.
3. **Next day** — change the shelf: take one product away, swap two **different** products, or put in an item you
   never registered. Photograph again (photo name *Tuesday*), paste the saved planogram and click **Run audit**.
   The changed slots are flagged as MISSING, MISPLACED or UNKNOWN on the annotated photo and in the CSV.
4. **Review** — *3 · History*: both audits appear with their date and time and the compliance per day. Open
   Monday's audit again and download the history CSV.

The same steps on the command line (useful if the browser misbehaves):

```powershell
$py = "D:\CV\venv\Scripts\python.exe"
$demo = "--set", "paths.index_dir=D:/CV/work/demo_index"          # the gallery copy made by demo.ps1
& $py -m shelfaudit @demo enroll C:\path\to\product_photos --prefix My/
& $py -m shelfaudit @demo audit --image monday.jpg --planogram my_shelf.json --out outputs\monday
& $py -m shelfaudit @demo audit --image tuesday.jpg --planogram my_shelf.json --out outputs\tuesday
& $py -m shelfaudit history
```

## 6. Rehearsal on 2026-11-25 — what was actually tested

No photos of local products were available, so the flow was rehearsed with stand-ins. The four products of test
photo `s2_11` were removed from a **copy** of the gallery, and each was re-remembered from one "phone photo"
cut from a **different** shelf photo (s2_2, s2_10, s2_14, s2_16).

| Step | Result |
|---|---|
| Remember 4 products with `enroll` | 4 of 4; 0.25–0.27 s each (the first took 7 s because it loads the models) |
| Recognize, day 1, against the planogram written in the new ids | **100 %** (11 of 11 slots) |
| One product removed from the photo (painted grey) | **flagged**, 90.9 %; reported as UNKNOWN because the grey patch was detected as an object (a real empty gap may show as MISSING) |
| Two **different** products swapped in the planogram | **flagged**, 81.8 % (one MISPLACED, one UNKNOWN) |
| Two **near-identical** teas of one brand swapped | **not flagged** (100 %): for a real Tea/44 box the best match was the look-alike Tea/45 (1.18 vs 1.10), so the planogram-aware matcher accepted either |
| Threshold slider on the swap case | 0.50 → both slots MISPLACED (one blamed on an unrelated pasta box); 1.41 (validated) → MISPLACED + UNKNOWN; 2.40 → both UNKNOWN |
| History (CLI and History tab) | every audit with its date and time, totals per day, re-opening a past audit, CSV download |
| Gradio demo | all three tabs clicked through in a browser; `demo.ps1` and `demo.ps1 -Fresh` tested in Windows PowerShell 5.1 |

**Not tested:** real local products photographed with a phone or webcam. Rehearse once before the viva.

## 7. Limits to mention before being asked

* **Unknown products** (never remembered) are often reported as the most similar remembered product
  (MISPLACED) instead of UNKNOWN: only 40 % are rejected on the test set (target 70 %). The slider trades this
  off. It only affects products that do **not** match their slot: higher means more UNKNOWN, lower means more
  MISPLACED. It changes the current demo session only; all reported results use the validated value 1.41.
* **Near-identical packages** (flavours of one brand) are confused, and swaps between them are often missed. Only
  60.5 % of injected swaps are detected overall, against 93 % of insertions and 85 % of removals.
* The detector was trained on **supermarket shelves**: products should be upright and side by side, and not tiny
  in the photo. Very glossy or round items are harder.
* `demo.ps1` works on a copy of the gallery (`D:\CV\work\demo_index`), and `-Fresh` resets it. The gallery behind
  the reported results (`D:\CV\work\artifacts\index`) never changes.

## 8. The project in 60 seconds

**English.** "Our system recognizes every product on a supermarket-shelf photo. It remembers products from one
photo each: 3,286 today, and a new one is added in under a second without retraining. Given the expected shelf
layout, the planogram, it reviews the shelf and reports which products are correct, missing, misplaced or unknown.
It saves an annotated photo and a CSV, and keeps a dated history like an attendance sheet. On held-out test photos
it finds 97 % of the products, identifies 80.5 % exactly (97 % within its top five guesses), and catches 82 % of
planogram violations with 8 % false alarms. Its weak point is rejecting products it has never seen."

**বাংলা।** "আমাদের সিস্টেম সুপারমার্কেটের তাকের একটি ছবি থেকে প্রতিটি পণ্য চিনতে পারে (Recognize)। প্রতিটি পণ্যের মাত্র
একটি ছবি দেখেই সেটিকে মনে রাখে (Remember) — এখন ৩,২৮৬টি পণ্য মনে আছে, আর নতুন পণ্য কোনো রিট্রেনিং ছাড়াই এক সেকেন্ডের
কম সময়ে যোগ করা যায়। কোন পণ্য কোথায় থাকার কথা (প্ল্যানোগ্রাম), তার সাথে মিলিয়ে সিস্টেম তাক যাচাই করে (Review): কোন পণ্য
ঠিক জায়গায় আছে, কোনটি নেই, কোনটি ভুল জায়গায় আর কোনটি অচেনা — আর প্রতিটি অডিট তারিখসহ অ্যাটেনডেন্স শিটের মতো সংরক্ষণ
করে। টেস্ট ছবিতে এটি ৯৭% পণ্য খুঁজে পায়, ৮০.৫% সঠিকভাবে চেনে এবং ৮২% প্ল্যানোগ্রাম লঙ্ঘন ধরে (৮% ভুল সতর্কতা)। দুর্বল
দিক: একেবারে অচেনা পণ্যকে সবসময় 'অচেনা' বলতে পারে না।"
