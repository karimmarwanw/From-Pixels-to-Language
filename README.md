# From Pixels to Language

**CSE485/CSE488 Deep Learning, Ain Shams University — Team 28.**
One CNN encoder, trained on CUB-200-2011 bird photos, is the backbone of three tasks:

1. **Classification**: 200 bird species (Milestone 1)
2. **Colorization**: grayscale photo → color photo, with a U-Net on the encoder (Milestone 2)
3. **Captioning**: the frozen encoder + an LSTM with attention writes a sentence about the bird (Milestone 2)

Everything runs from one command line entry point, `python -m src.cli`, on a laptop (Apple MPS),
a free Kaggle/Colab T4, or a CPU.

## Contents

- [Results](#results)
- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Trained models](#trained-models)
- [Data and EDA](#data-and-eda-task-11)
- [Classification](#classification-task-12)
- [Hyperparameter tuning](#hyperparameter-tuning-task-12)
- [Colorization](#colorization-task-21)
- [Captioning](#captioning-task-22)
- [Benchmarks](#benchmarks)
- [Experiment tracking](#experiment-tracking)
- [Reproducibility notes](#reproducibility-notes)
- [Documentation](#documentation)
- [Team](#team)

## Results

Official CUB-200-2011 split: 5,994 training images (5,095 train + 899 validation, our fixed stratified split)
and 5,794 test images. Each final model was run on the test set **once**; nothing was tuned or selected on test.

| Task | Final model | Validation | **Test** |
|---|---|---|---|
| Classification | ResNet50 (ImageNet), fine-tuned with the best tuning setting | 81.8% top-1 | **82.84% top-1**, 95.34% top-5, macro F1 82.73% |
| Classification (baseline) | Scratch CNN (4.8M parameters, no pretraining) | 43.4% top-1 | **44.77% top-1**, 75.27% top-5 |
| Colorization | U-Net on the fine-tuned ResNet50 encoder, L in → ab out (Lab) | 24.53 dB PSNR | **24.38 dB PSNR**, MAE 0.0446 (gray guess 22.57 dB, gain +1.81 dB) |
| Captioning | Frozen ResNet50 + LSTM with attention, beam search 3 | BLEU-4 0.663, ROUGE-L 0.746 | **BLEU-1..4 0.922 / 0.835 / 0.748 / 0.667, ROUGE-L 0.746** |

Benchmarks (published results for classification, open-source models for M2): [docs/benchmark.md](docs/benchmark.md).
Every run, including the ones that did not work: [docs/experiment_log.md](docs/experiment_log.md).

## Repository layout

```
├── configs/                 one YAML per experiment (+ tuning/ search spaces, caption typo map)
├── data/
│   ├── splits/split.json    the train/val split every member uses (committed)
│   └── processed/           cleaned captions, vocabulary, normalization stats (from the EDA)
├── docs/                    project spec, EDA findings, experiment log, benchmark
├── notebooks/               Kaggle launchers only (experiments, never imported by src/)
├── src/
│   ├── cli.py               the single entry point: eda, train, tune, evaluate, predict, figures, ...
│   ├── eda_steps.py         the 13 EDA steps
│   ├── data/                loading, split, caption cleaning, vocabulary, transforms, Lab color, datasets
│   ├── models/              encoders (scratch CNN, ResNet50), heads (classifier, U-Net, caption decoder),
│   │                        task models, registry, Zhang ECCV16 baseline
│   ├── training/            one Trainer for all tasks + per-task steps, optimizers, W&B tracking
│   ├── tuning/              grid search, random search, their comparison
│   ├── evaluation/          metrics and evaluation runs for every task, open-source baselines
│   ├── visualization/       EDA plots, curves, confusion matrix, Grad-CAM, M2 output grids
│   └── utils/               config dataclasses, seeding, device
├── tests/                   pytest checks (shapes, metrics, cleaning, transforms, CLI pieces)
└── outputs/
    ├── figures/             every figure and result table, by task (committed)
    ├── eda/                 EDA step outputs and image statistics
    ├── tuning/              results.csv of the grid and random searches
    ├── checkpoints/         trained models (not committed: see Trained models)
    └── predictions/         raw per-image predictions (not committed)
```

Every encoder implements one interface (`src/models/encoders/base.py`): multi-scale feature maps for the
U-Net skips and caption attention, a pooled vector for classification, and `freeze` / `unfreeze`. Models
are built from config through `src/models/registry.py`, so swapping the encoder never touches the trainer.

## Setup

Python 3.10 or newer.

```bash
git clone https://github.com/karimmarwanw/From-Pixels-to-Language.git
cd From-Pixels-to-Language
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                           # quick checks, no dataset download needed
```

- **Dataset**: downloaded automatically from Hugging Face on the first run (`Multimodal-Fatima/CUB_train`
  and `Multimodal-Fatima/CUB_test`, about 1.1 GB) and cached in `data/hf_cache/`.
- **Device**: CUDA if available, else Apple MPS, else CPU. Mixed precision is used on CUDA only.
- **W&B**: training logs to Weights & Biases. Run `wandb login` once, or add
  `--override tracking.wandb_mode=disabled` to train without it (see [Experiment tracking](#experiment-tracking)).
- **`CERTIFICATE_VERIFY_FAILED`** when pretrained weights download (python.org Python on macOS): run
  `/Applications/Python 3.x/Install Certificates.command` once, or prefix the command with
  `SSL_CERT_FILE="$(python -m certifi)"`.
- **Kaggle**: `notebooks/kaggle_launcher.ipynb` (installs only what Kaggle is missing) and
  `notebooks/kaggle_colorization.ipynb`.

## Trained models

All trained models are in the team
[Google Drive folder](https://drive.google.com/drive/folders/1x-o4TiZagPx3iNt2oovr7WjlaOippsWK?usp=share_link),
so inference and evaluation need no training. Download a model's `best.pt` and pass it to `--checkpoint`.
The commands below expect them under `outputs/checkpoints/<run>/best.pt`.

| Drive folder | Model | Use it for |
|---|---|---|
| `0_scratch_cnn_baseline` | Scratch CNN, 43.4% val, 44.8% test (W&B `snt7by8w`) | classification baseline |
| `1_stage1_frozen` | ResNet50, backbone frozen, head trained, 56.2% val (W&B `xopc44on`) | starting point of stage 2 and tuning |
| `2_OLD_stage2_first_try` | ResNet50 fine-tuned, first settings, 79.4% val (W&B `hi8u8pjj`) | history only |
| `3_FINAL_stage2_grid10` | **Final classifier**, 81.8% val, 82.8% test (W&B `ln4n82r0`) | classification; the encoder for colorization and captioning |
| `4_COLORIZATION_finetune` | **Final colorizer**, 24.53 dB val (W&B `z4ceoxw2`) | colorization. The file is named `best.zip` but it **is** the `.pt` checkpoint: save it as `best.pt`, do not unzip |
| `5_CAPTIONING_lstm_attention` | **Final captioner**, val loss 2.218 (W&B `hvw1oiey`) | captioning |

```bash
# Try all three tasks on one photo
python -m src.cli predict --task classification --checkpoint outputs/checkpoints/resnet50-stage2-final/best.pt --image bird.jpg
python -m src.cli predict --task colorization   --checkpoint outputs/checkpoints/color-finetune/best.pt        --image bird.jpg
python -m src.cli predict --task caption        --checkpoint outputs/checkpoints/caption-AB-combo/best.pt      --image bird.jpg
```

## Data and EDA (Task 1.1)

The EDA runs in 13 steps; each prints its findings and saves its figures to `outputs/figures/eda/`
(text output in `outputs/eda/stepNN_output.txt`). What we found and the decisions it led to:
[docs/eda_findings.md](docs/eda_findings.md).

```bash
python -m src.cli eda --config configs/eda.yaml --step N   # N = 1..13
```

| Step | What it does |
|---|---|
| 1–5 | records, class distribution, image sizes and color modes, duplicates, sample images |
| 6 | caption statistics: lengths, vocabulary, typos, template captions |
| 7 | stratified train/val split → `data/splits/split.json` (committed, seed 42) |
| 8 | normalization statistics |
| 9 | caption cleaning (split, lowercase, punctuation, typo map) → `data/processed/captions.json` |
| 10 | augmentation examples (train: random resized crop, horizontal flip, small rotation, mild brightness/contrast; no vertical flip, no hue change; colorization uses geometric augmentation only) |
| 11 | vocabulary from training captions only (`<pad> <bos> <eos> <unk>`, min frequency 5) → `data/processed/vocab.json` |
| 12–13 | Lab color space split and grayscale/color pairs for colorization |

## Classification (Task 1.2)

```bash
# Smoke test: 1 epoch on 256 images
python -m src.cli train --task classification --config configs/cls_scratch.yaml \
    --override data.limit=256 train.epochs=1 run_name=smoke

# From-scratch CNN baseline
python -m src.cli train --task classification --config configs/cls_scratch.yaml

# ResNet50 stage 1: pretrained encoder frozen, only the head trains
python -m src.cli train --task classification --config configs/cls_transfer_stage1.yaml

# ResNet50 stage 2: fine-tune everything, starting from the stage 1 best.pt
python -m src.cli train --task classification --config configs/cls_transfer_stage2.yaml \
    --override model.init_from=outputs/checkpoints/<stage1_run_dir>/best.pt

# Final model: stage 2 again with the best tuning settings (grid-10)
python -m src.cli train --task classification --config configs/cls_transfer_stage2.yaml \
    --override model.init_from=outputs/checkpoints/<stage1_run_dir>/best.pt \
    optim.backbone_lr=3e-4 optim.weight_decay=5e-4 model.dropout=0.5 run_name=resnet50-stage2-final

# Resume an interrupted run (same W&B run, continues after the last finished epoch)
python -m src.cli train --task classification --config configs/cls_scratch.yaml \
    --resume outputs/checkpoints/<run_dir>/last.pt

# Predict one image (top-5 species)
python -m src.cli predict --task classification --checkpoint outputs/checkpoints/<run_dir>/best.pt --image bird.jpg
```

Each run writes `outputs/checkpoints/<run_name>_<timestamp>/` with `best.pt` (best val accuracy),
`last.pt` (for resuming) and `history.csv` (one row per epoch). Any config value can be changed with
`--override key=value`, e.g. `--override optim.lr=3e-4 data.batch_size=32`.

**Evaluation and figures:**

```bash
# Evaluate a checkpoint (val by default; --split test only for the final models, once)
python -m src.cli evaluate --task classification --checkpoint outputs/checkpoints/<run_dir>/best.pt --split val

# Full metrics (macro P/R/F1, confusion matrix, most-confused pairs) from the saved predictions, no model run.
# `evaluate` already runs this; --checkpoint also adds the numbers to the run's W&B summary (<split>_eval_*)
python -m src.cli metrics --predictions outputs/predictions/<run_dir>_<split>.npz \
    --checkpoint outputs/checkpoints/<run_dir>/best.pt

# Grad-CAM: 6 correct + 6 wrong val images (or --image bird.jpg) -> outputs/figures/classification/gradcam/
python -m src.cli gradcam --checkpoint outputs/checkpoints/<run_dir>/best.pt

# Training curves per run + a comparison of the runs -> outputs/figures/classification/curves/
python -m src.cli curves --runs outputs/checkpoints/<scratch_run_dir> outputs/checkpoints/<final_run_dir> \
    --labels "Scratch CNN" "ResNet50 final"
```

Grad-CAM is our own implementation (hooks on `encoder.gradcam_layer`). It explains `y_c − mean(y)`
instead of the raw logit, because the final model's predicted logit is negative for 98% of images
(details in `src/visualization/gradcam.py`).

## Hyperparameter tuning (Task 1.2)

Grid search and random search over ResNet50 stage 2, 12 trials each, 8 epochs per trial, every trial
starting from the stage 1 `best.pt`. Winner: `grid-10` (backbone lr 3e-4, weight decay 5e-4, dropout 0.5),
79.3% val; only the backbone learning rate really mattered. Both searches took about 3.4 h; random search
found its best trial after 1.5 h, grid search after 2.8 h.

```bash
# Check the setup first: 1 trial, 64 images, 1 epoch, no W&B, results in a separate folder
python -m src.cli tune --task classification --method grid --config configs/tuning/cls_grid.yaml \
    --max-trials 1 --results-dir outputs/tuning-smoke \
    --override data.limit=64 train.epochs=1 tracking.wandb_mode=disabled

# Grid search: every combination in configs/tuning/cls_grid.yaml
python -m src.cli tune --task classification --method grid --config configs/tuning/cls_grid.yaml \
    --override model.init_from=outputs/checkpoints/<stage1_run_dir>/best.pt

# Random search: 12 settings drawn from the ranges in configs/tuning/cls_random.yaml
python -m src.cli tune --task classification --method random --config configs/tuning/cls_random.yaml \
    --override model.init_from=outputs/checkpoints/<stage1_run_dir>/best.pt

# Compare the two finished searches: table + 2 figures in outputs/figures/tuning/
python -m src.cli compare-tuning --configs configs/tuning/cls_grid.yaml configs/tuning/cls_random.yaml
```

- `outputs/tuning/<experiment>/results.csv` gets one row per trial: settings, best val accuracy, time,
  W&B run id, and `ok` or `failed`. W&B groups: `cls-tuning-grid`, `cls-tuning-random`.
- Interrupted? Run the same command again: finished trials are skipped, failed ones retried.
- Trial checkpoints are deleted after each trial (`keep_checkpoints: false`); `history.csv` stays.
- `compare-tuning` compares best val accuracy, number of trials and total time (successful trials only).

## Colorization (Task 2.1)

The model gets only L (lightness, i.e. the grayscale photo) and predicts ab (the two color channels of
CIELAB); the output keeps the input L. The encoder starts from the final classifier
(`3_FINAL_stage2_grid10/best.pt` on Drive), passed as `model.encoder_from`. Loss: L1 on ab.

```bash
# Smoke test: 1 epoch on 64 images (checks data, model, W&B and checkpoints)
python -m src.cli train --task colorization --config configs/color_frozen.yaml \
    --override model.encoder_from=path/to/phase1/best.pt data.limit=64 train.epochs=1 run_name=smoke

# Experiment 1: frozen encoder, only the decoder trains
python -m src.cli train --task colorization --config configs/color_frozen.yaml \
    --override model.encoder_from=path/to/phase1/best.pt

# Experiment 2 (final): fine-tune the encoder too (encoder lr 1e-4, decoder lr 1e-3)
python -m src.cli train --task colorization --config configs/color_finetune.yaml \
    --override model.encoder_from=path/to/phase1/best.pt

# Colorize one image -> outputs/figures/colorization/<name>_colorized.png and <name>_comparison.png
python -m src.cli predict --task colorization --checkpoint outputs/checkpoints/color-finetune/best.pt --image bird.jpg

# Training curves per run + frozen vs fine-tuned comparison (comparison.png, comparison.csv)
#   -> outputs/figures/colorization/curves/
python -m src.cli curves --task colorization \
    --runs outputs/checkpoints/color-frozen_<stamp> outputs/checkpoints/color-finetune_<stamp> \
    --labels "Frozen encoder" "Fine-tuned encoder" --out-dir outputs/figures/colorization/curves
```

`best.pt` is picked by **val PSNR** (on RGB, dB, higher is better). Every epoch also logs val MAE and
`val_psnr_gray`, the PSNR of the gray "no color" guess (ab = 0): the baseline the model has to beat.

**Frozen vs fine-tuned encoder** (same start, data, seed, 15 epochs, batch 32, Kaggle T4; the final model is
the one with the higher val PSNR):

| Run | Encoder | Best val PSNR | Val MAE | Gain over gray (22.62 dB) | Time | W&B |
|---|---|---|---|---|---|---|
| Experiment 1 | frozen, only the decoder trains (9.0M params) | 24.42 dB (epoch 14) | 0.0446 | +1.81 dB | 10.6 min | `ihfc9h3g` |
| Experiment 2 (**final**) | fine-tuned too (32.5M params) | **24.53 dB** (epoch 14) | 0.0441 | **+1.92 dB** | 14.6 min | `z4ceoxw2` |

Fine-tuning wins by only 0.11 dB: the Phase 1 classifier's features already carry most of the color
information, and the frozen run needs ~27% less training time. Curves: `outputs/figures/colorization/curves/`
(`comparison.png`, `comparison.csv`, one `*_curves.png` per run); details in the experiment log.

**Evaluation and figures:**

```bash
# Colorize every val image once: PSNR, MAE and gray-guess PSNR per image (grayscale photos left out)
python -m src.cli evaluate --task colorization --checkpoint outputs/checkpoints/color-finetune/best.pt --split val
# Final model only, ONCE: the test set
python -m src.cli evaluate --task colorization --checkpoint outputs/checkpoints/color-finetune/best.pt --split test

# gray | colorized | truth grid, best and worst images, histogram of the gain over gray (no model run)
python -m src.cli figures --task colorization --run color-finetune --split val
```

Outputs: `outputs/predictions/<run>_<split>_colorization.csv` (scores per image),
`outputs/predictions/<run>_<split>_colorization_samples.npz` (16 random images + the 4 best and 4 worst, for
the figures) and `outputs/figures/colorization/<run>_<split>_summary.csv` (mean PSNR, MAE, gray PSNR, gain);
also added to the training run in W&B as `<split>_eval_*`. Scores are averaged per image, so val PSNR can
differ by a few hundredths of a dB from the training log, which averaged per batch.

## Captioning (Task 2.2)

The final classifier's ResNet50 encoder is **frozen**; its last feature map (7 × 7) gives 49 image regions.
An LSTM decoder with attention writes the caption one word at a time, looking at the regions that matter
for each word. Training uses teacher forcing; inference uses beam search with 3 beams (`--beam-size 1` =
greedy) until `<eos>` or 40 tokens. Vocabulary: `data/processed/vocab.json` (1,123 words, training captions only).

```bash
# Smoke test: 1 epoch on 64 images (checks data, model, W&B and checkpoints)
python -m src.cli train --task caption --config configs/caption_lstm.yaml \
    --override model.encoder_from=path/to/phase1/best.pt data.limit=64 train.epochs=1 run_name=caption-smoke

# Full run (final settings): 30 epochs, best.pt = lowest val loss (~76 s/epoch on an M3 Pro)
python -m src.cli train --task caption --config configs/caption_lstm.yaml \
    --override model.encoder_from=path/to/phase1/best.pt

# Caption one image (beam search 3 by default; --beam-size 1 for greedy)
python -m src.cli predict --task caption --checkpoint outputs/checkpoints/caption-AB-combo/best.pt --image bird.jpg

# Generated vs human captions for the first 10 val images -> outputs/captions/val_samples.txt
python -m src.cli predict --task caption --checkpoint outputs/checkpoints/caption-AB-combo/best.pt --val-samples 10

# Training curves (train vs val loss and token accuracy) -> outputs/figures/captioning/curves/
python -m src.cli curves --task caption --runs outputs/checkpoints/<run_dir> [...] --out-dir outputs/figures/captioning/curves
```

The final settings (`caption-AB-combo`: 30 epochs, lr 1e-3, hidden size 1024, dropout 0.3) came from
one-change experiments against the first run; 448 px images did not help (see the experiment log).
Every epoch logs the loss and the **token accuracy** (share of next words predicted right, padding excluded).

**Evaluation and figures:**

```bash
# Caption every val image once and score it against ALL its references (BLEU-1..4, ROUGE-L)
python -m src.cli evaluate --task caption --checkpoint outputs/checkpoints/caption-AB-combo/best.pt --split val
# Same with greedy decoding (saved under its own file names)
python -m src.cli evaluate --task caption --checkpoint outputs/checkpoints/caption-AB-combo/best.pt --split val --beam-size 1
# Final model only, ONCE: the test set
python -m src.cli evaluate --task caption --checkpoint outputs/checkpoints/caption-AB-combo/best.pt --split test

# generated vs human captions, and beam 3 vs greedy (if the --beam-size 1 file exists), no model run
python -m src.cli figures --task caption --run caption-AB-combo --split val
```

Outputs: `outputs/predictions/<run>_<split>_captions.json` (every caption with its references and ROUGE-L)
and `outputs/figures/captioning/<run>_<split>_summary.csv`; also added to the training run in W&B. BLEU is
corpus-level (nltk `corpus_bleu`); ROUGE-L is the LCS F-score against the best reference of each image,
averaged over images (`src/evaluation/caption_metrics.py`). The summary also reports `unique_captions` and
`exact_match` (share of captions copied word for word from a reference), because BLEU alone rewards a model
that repeats the same safe sentence.

## Benchmarks

Details and the reasons for every difference: [docs/benchmark.md](docs/benchmark.md).

- **Classification**: compared with published CUB-200-2011 results. Our ResNet50 (82.8% at 224 px) is
  1.7–2.1 points below published plain ResNet-50 results at 448 px; our scratch CNN (44.8%) is below a
  published from-scratch ResNet-18 trained 4–9 times longer.
- **Colorization and captioning**: no published result uses our exact setup, so we ran open-source models
  as released (no training on CUB) on the same test images with the same metric code:

```bash
# BLIP captioner (COCO-trained, Hugging Face; ~1 GB download on first run): BLEU-4 0.075, ROUGE-L 0.330
python -m src.cli evaluate --task caption --model blip-base --split test   # or blip-large
python -m src.cli figures  --task caption --run blip-base --split test

# Zhang et al. ECCV 2016 colorizer (authors' ImageNet weights, ~123 MB): 21.85 dB, 0.72 dB below the gray guess
python -m src.cli evaluate --task colorization --model zhang-eccv16 --split test
python -m src.cli figures  --task colorization --run zhang-eccv16 --split test
```

The Zhang network is copied from github.com/richzhang/colorization (BSD 2-Clause) into
`src/models/zhang_eccv16.py`; its weights are checked by hash and loaded as tensors only.

## Experiment tracking

Every training run is logged to the team's Weights & Biases project `cub-dl-team/from-pixels-to-language`
(full config, git commit, seed, per-epoch metrics and learning rates, checkpoint path, figures).

```bash
wandb login      # once per machine; paste your API key from your W&B settings
```

- Another W&B account or team: `--override tracking.wandb_entity=<name>`.
- On Kaggle, add the key as a secret named `WANDB_API_KEY`; the launcher notebook reads it.
- Offline: `--override tracking.wandb_mode=offline`, then `wandb sync wandb/offline-run-*` later.
  Without W&B: `--override tracking.wandb_mode=disabled`.
- Never commit an API key.

## Reproducibility notes

- Seeds (Python, NumPy, PyTorch, DataLoader workers) come from the config (`seed: 42`) and are logged with
  every run, together with the config, the git commit and the library versions.
- The validation split is fixed in `data/splits/split.json`; the test set is used only for the final runs.
- Exact package versions are pinned in `requirements.txt`.
- On a Mac (MPS) training runs in fp32. Start long runs with `caffeinate -i python -m src.cli ...`, plugged
  in with the lid open, so the laptop does not sleep.
- cuDNN is not bit-deterministic, so a rerun on a GPU can differ by a few tenths of a point.

## Documentation

| File | What is in it |
|---|---|
| [docs/project_spec.pdf](docs/project_spec.pdf) | the course project description |
| [docs/eda_findings.md](docs/eda_findings.md) | EDA findings and the decisions they led to |
| [docs/experiment_log.md](docs/experiment_log.md) | every run that matters, including the failures |
| [docs/benchmark.md](docs/benchmark.md) | our results vs published and open-source results |

## Team

Team 28.

| Member | ID |
|---|---|
| Karim Marwan | 23P0009 |
| Adam Heshmat | 23P0222 |
| Yousef Waleed | 23P0254 |
| Mohamed Sameh | 23P0161 |
