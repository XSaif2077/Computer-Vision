# Detector training record — RECONSTRUCTED from verified evidence (C3)

> **This is not the original Colab console log.** The original Colab output, `results.csv`, `args.yaml`, the
> Ultralytics training plots and the original `detector_training.json` were written to Google Drive (account 1,
> `MyDrive/cse437_p5/`) and **were not downloaded to this PC** (searched 2026-11-15: `E:\CV`, Downloads,
> Desktop, Documents; both copies of the notebook are saved without cell outputs). Everything below comes
> from the checkpoint itself or from the team's written records, and each row says which.

Reconstructed 2026-11-15 by the AI assistant (Claude) on the team's Windows PC.

## Source key

| Tag | Meaning |
|---|---|
| **CKPT** | read directly from `E:\CV\sku110k_yolo11s.pt` (SHA-256 `082de873d0f27d4594b256d62d7ea5d22fbeb740a586b067c9a1230cb2e6583d`), fields `train_args`, `train_results`, `train_metrics`, `date`, `version`, model object. Extracted files are in this folder. |
| **CODE** | the project's training code at the commit used for the run (`shelfaudit/train.py`, `configs/default.yaml`, first committed 2026-11-14) |
| **TEAM** | the team's written records: `docs/HANDOFF.md`, `docs/LOCAL_WINDOWS.md`, `docs/AI_USAGE_LOG.md` (written during the Colab session; the original logs are not available) |
| **LOCAL** | measured on this PC during the 2026-11-15 audit |

## Record

| Item | Value | Source |
|---|---|---|
| Architecture | Ultralytics **YOLO11s** (`yolo11s.yaml`, scale `s`), 9,428,179 parameters, weights stored in float16 | CKPT (model object) |
| Initialisation | COCO-pretrained `yolo11s.pt` (`pretrained: True`) | CKPT `train_args.model` |
| Task / classes | detect, `single_cls: True`, 1 class (named `item` by Ultralytics; SKU-110K's only class is `object`) | CKPT |
| Training data | SKU-110K official **train** split (8,219 images), validated on the official **val** split (588 images), via `/content/drive/MyDrive/cse437_p5/runs/sku110k.yaml`; train/val images stored at 1,280 px longest side | CKPT `train_args.data`; CODE (`prepare_sku110k`, `write_data_yaml`); split sizes LOCAL (official CSVs) |
| Image size / batch | `imgsz 960`, `batch 8`, `workers 2`, `cache False`, `rect False` | CKPT |
| Seed / determinism | `seed 437`, `deterministic True` | CKPT |
| Optimizer | **AdamW**, `lr0 0.002`, `lrf 0.01`, `weight_decay 0.0005`, `warmup_epochs 3.0`, `nbs 64`, `cos_lr False`, AMP `True`. The project code does not set `optimizer`, so Ultralytics' `auto` rule chose it; the recorded values match that rule for 1 class and ≤ 10,000 planned iterations. The optimizer state itself is not stored (stripped weights). | CKPT `train_args`; CODE `train.py:220-226` |
| Augmentation | mosaic 1.0 (`close_mosaic 1`), `fliplr 0.5`, `hsv_h 0.015`, `scale 0.5`, `translate 0.1` | CKPT |
| Budget | `time: 1.7` h (Ultralytics stops on the time budget), configured upper bound 30 epochs, `patience 100` | CKPT; CODE `configs/default.yaml` |
| Completed epochs | **17** (epochs 1–17, one continuous run, `resume: False`) | CKPT `train_results.epoch` |
| Training duration | **6,139.19 s = 1.705 h** (Ultralytics' cumulative epoch timer at epoch 17); about 361 s per epoch. The team's records say 1.706 h; the 0.001 h difference cannot be traced because the original `detector_training.json` is not on this PC. | CKPT `train_results.time`; TEAM |
| Saved | 2026-11-14 22:05:20 UTC (= 2026-11-15 04:05 +06:00) | CKPT `date` |
| Training GPU | **Tesla T4 on Google Colab — per the team's records only.** The checkpoint does not store the device name. The project code writes `torch.cuda.get_device_name(0)` into the original `detector_training.json` on Drive, but that file is not available here. The local `results_v2\detector_training.json` was **rebuilt** by `check-weights` with a fixed "Tesla T4 (Colab)" label and says `reconstructed_from_checkpoint: true`. | TEAM; CODE `train.py:209`, `train.py:296-300` |
| Software (training) | Ultralytics **8.4.212** (CKPT `version`). PyTorch/CUDA versions of the Colab runtime are **not recorded** in any available file; `requirements-colab.txt` keeps Colab's own torch build and pins `ultralytics==8.4.212`, `open_clip_torch==4.2.2`. | CKPT; CODE |
| Final training losses (epoch 17) | box 1.2836, cls 0.5653, dfl 1.0190 | CKPT `train_results` |
| Final validation metrics (epoch 17, official val split) | precision 0.9082, recall 0.8765, **mAP@0.5 0.9374**, mAP@0.5:0.95 0.5928; val losses box 1.2731, cls 0.5520, dfl 1.0234 | CKPT `train_metrics` / `train_results` |
| Kept weights | `best.pt` (fitness = mAP@0.5:0.95 = 0.5928 at epoch 17, also the last epoch) | CKPT; CODE |
| Total training GPU time of the project | 1.705 h (≤ 2 h detector budget, ≤ 3 h total). No other model was trained; DINOv2, CLIP and ResNet-50 are frozen. Local RTX 3050 use was inference only (tuning ≈ 4 min, evaluation ≈ 30 min). | CKPT; LOCAL |
| Test performance (not training) | A1: mAP@0.5 0.9368 on 599 readable images of the fixed SKU-110K test subset (`results_v2\detector.json`) | LOCAL |

## Files in this folder

| File | What it is |
|---|---|
| `train_args_from_checkpoint.yaml` | every training argument as stored in the checkpoint (verbatim dump) |
| `training_history_from_checkpoint.csv` | per-epoch history stored in the checkpoint (`train_results`): time, train/val losses, P, R, mAP, learning rates |
| `checkpoint_metadata.json` | SHA-256, size, date, Ultralytics version, class names, parameter count, final `train_metrics` |
| `training_curves_from_checkpoint.png` | losses and validation mAP re-plotted from the CSV (not the original Ultralytics plots) |
| `plot_training_curves.py` | script that made the PNG |

## What would make this record complete (team action)

Download from Drive account 1 `MyDrive/cse437_p5/`: `results/detector_training.json` (original, with the GPU
name written by the code), `runs/detector/results.csv`, `runs/detector/args.yaml` and the `*.png` plots, into
`E:\CV\work\runs\detector\original_colab\`. Compare them with this record, then remove the "team records only"
caveat for the GPU if the original file confirms the Tesla T4.
