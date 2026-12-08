# Finishing the project on the Windows PC (no Colab)

> Paths updated on 2026-12-07: the project moved from `E:\CV` to `D:\CV` on 2026-11-24 (storage fault). Everything below was first done on `E:\CV` on 2026-11-15. To start the demo, double-click `D:\CV\START_DEMO.bat`; for a public link that others can open, double-click `D:\CV\START_ONLINE_DEMO.bat` (README, "Online demo").

The detector was trained on a Colab T4 (YOLO11s, 17 epochs, 1.706 h, **validation** mAP@0.5 = 0.937).
It is **not retrained**. Everything below runs on the PC in `D:\CV`.

## 1. What is reused, what is recomputed, and why

| Item | Source | Reused? | Check before reuse |
|---|---|---|---|
| `sku110k_yolo11s.pt` (trained detector) | Drive 1 `MyDrive/cse437_p5/` | **yes** | `check-weights`: single class `object`, trained on the SKU-110K yaml, validation metrics inside, not the 80-class COCO file; SHA-256 recorded |
| `results/detector_training.json`, `runs/detector/*` (curves, plots) | Drive 1 | yes (report figures, F1 evidence) | none needed; `check-weights` rebuilds the record from the checkpoint if it is missing |
| gallery indexes `artifacts/index/<method>` | Drive 2 (if present) | yes | `adopt`: product list must equal the 3,286 gallery products, backbones must match |
| caches `artifacts/cache/*` | Drive 2 (if present) | yes | file names contain a hash of the settings; shapes are checked when loaded |
| `tuned.yaml` + `results/tuning_validation.json` | Drive 2 (if present) | **only if** made with the same detector | `adopt` re-measures the validation recall of two inference modes and requires the recorded numbers (tolerance 0.5 pp / 1.5 % boxes). A run with other weights is rejected and tuning is redone locally |
| any **test** result (`summary.md`, `recognition.json`, ...) | Drive 2 | **no** | test numbers are always recomputed here, from the verified weights and validation-only tuning |
| SKU-110K | not on the PC | download | only the fixed 600-image test subset is kept (`--test-only`); A1 needs it |

Safeguards in the code:

* `train` refuses to start when weights exist without a training record (`--force` needed), and refuses
  when only the SKU-110K test subset is on disk.
* `tune` skips itself when `tuning_validation.json` already records the SHA-256 of the current weights.
* `evaluate` refuses to run without current tuning (C4) and never mixes results of different weights or
  tuning in one folder (`results/run_identity.json`).
* A6 is labelled **"not measured on T4"** unless the GPU is a T4. Local timings are reported as what they
  are (exact CPU/GPU names are in `results/latency.json`).

## 2. Files to download first (manually, in the browser)

1. **Drive 1** `MyDrive/cse437_p5/sku110k_yolo11s.pt` -> `D:\CV\sku110k_yolo11s.pt` (about 19 MB).
2. **Drive 1** `MyDrive/cse437_p5/results/detector_training.json` -> `D:\CV\work\results\detector_training.json` (optional).
3. **Drive 1** `MyDrive/cse437_p5/runs/detector/` (the `.csv`, `.png`, `.yaml` files; skip `weights/`) ->
   `D:\CV\work\runs\detector\` (training curves for the report).
4. **Drive 2** (optional) `MyDrive/cse437_p5/` without the big uploads (`gp_*.tar`, the code `.zip`) ->
   unzip so that you get `D:\CV\drive2\cse437_p5\` with `artifacts\`, `results\`, `tuned.yaml` inside.
   If Drive 2 also has a `sku110k_yolo11s.pt`, do **not** replace the Drive 1 file; compare it with
   `python -m shelfaudit check-weights --weights D:\CV\drive2\cse437_p5\sku110k_yolo11s.pt`.

## 3. Commands, in order (PowerShell)

```powershell
cd D:\CV\cse437-p5-shelf-audit
Set-ExecutionPolicy -Scope Process Bypass        # allows the project scripts in this window only
.\scripts\windows\check_pc.ps1                   # GPU / Python / RAM / disk / files (changes nothing)
.\scripts\windows\setup.ps1                      # venv D:\CV\venv, torch 2.14.1 (CUDA 12.6 or CPU), libraries, local.yaml
.\scripts\windows\run_local.ps1                  # tests, weights, data, sku110k, tune, evaluate, report, pack
#   with Drive-2 work:  .\scripts\windows\run_local.ps1 -AdoptFrom "D:\CV\drive2\cse437_p5"
.\scripts\windows\run_local.ps1 -Steps demo      # live demo, open http://127.0.0.1:7860 (Ctrl+C to stop)
```

Python 3.12 (64-bit, python.org installer, "Add python.exe to PATH") must be installed before `setup.ps1`.

The same steps without the scripts (if a script misbehaves):

```powershell
cd D:\CV\cse437-p5-shelf-audit
$env:PYTHONUTF8 = "1"
$py = "D:\CV\venv\Scripts\python.exe"
& $py -m pytest -q
& $py -m shelfaudit check-weights
& $py -m shelfaudit prepare
& $py -m shelfaudit splits
& $py -m shelfaudit prepare-sku110k --test-only
& $py -m shelfaudit adopt --from "D:\CV\drive2\cse437_p5"     # optional
& $py -m shelfaudit tune
Copy-Item configs\tuned.yaml D:\CV\work\tuned.yaml -Force
& $py -m shelfaudit evaluate --skip-done
Get-Content D:\CV\work\results\summary.md
& $py -m shelfaudit pack --out D:\CV\local_outputs.zip --with-weights
& $py -m shelfaudit demo
```

Rough durations (depend on the PC): SKU-110K stream 30-90 min (internet speed; 12 GB is read once,
about 1 GB is stored), tuning 30-90 min, evaluation 30-90 min (the classical ORB/SIFT baselines are the
slow CPU part; the CPU latency stage alone is 100 pipeline runs).

## 4. Resuming and recovery

* **Anything interrupted** (power cut, closed window, error): fix the cause and run the same command
  again. Finished parts are skipped: gallery indexes and caches are kept, `tune` skips if current,
  `evaluate --skip-done` skips stages whose output exists, the SKU-110K step skips after its marker file.
* **SKU-110K download interrupted**: the marker is written only at the end, so the step simply restarts
  (the archive is streamed; there is no partial-resume).
* **Out of memory in the ORB/SIFT stage**: lower `eval: local_workers` in `configs\local.yaml` (e.g. 2).
* **CUDA error / no GPU**: `.\scripts\windows\setup.ps1 -Torch cpu`, then run again (slower; all numbers
  stay valid; A6 is reported as CPU, not T4).
* **"results ... of a DIFFERENT detector or tuning"**: the results folder holds older numbers. Use a new
  folder: `--set paths.results_dir=D:/CV/work/results_v2` - never delete or overwrite the old one.
* **Code update from the assistant**: only code is replaced; `configs\local.yaml`, `configs\tuned.yaml`
  and everything in `D:\CV\work` stay (a copy of `tuned.yaml` is also kept in `D:\CV\work`).
* **Redo tuning on purpose**: `python -m shelfaudit tune --force` (then evaluate into a new results folder).

## 5. Outputs

`D:\CV\work\results\` - `summary.md` (A1-A6), `*.json`, `figures\*.png`, `failures\`, `examples\`,
`detector_checkpoint.json`, `adoption.json`, `latency.json` (exact hardware). `D:\CV\local_outputs.zip`
bundles results, `tuned.yaml`, the main gallery index and the weights.
