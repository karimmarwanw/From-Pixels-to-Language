# From-Pixels-to-Language

CSE485/CSE488 Deep Learning project on CUB-200-2011: one CNN encoder for bird classification
(Milestone 1), then colorization and captioning (Milestone 2).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                           # quick checks, no download needed
```

On Kaggle use `notebooks/kaggle_launcher.ipynb` (it installs only what Kaggle is missing).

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

# Evaluate a checkpoint (val by default; --split test only for the final models)
python -m src.cli evaluate --task classification --checkpoint outputs/checkpoints/<run_dir>/best.pt --split val

# Full metrics (macro P/R/F1, confusion matrix, most-confused pairs) from saved predictions, no model run.
# `evaluate` already runs this; tables + figures go to outputs/figures/classification/
# --checkpoint also adds the numbers to the W&B run that trained it (as <split>_eval_*)
python -m src.cli metrics --predictions outputs/predictions/<run_dir>_<split>.npz \
    --checkpoint outputs/checkpoints/<run_dir>/best.pt

# Grad-CAM heatmaps: 6 correct + 6 wrong val images (or --image bird.jpg for one image)
# -> outputs/figures/classification/gradcam/
python -m src.cli gradcam --checkpoint outputs/checkpoints/<run_dir>/best.pt

# Training curves (train vs val) per run + a comparison of the runs -> outputs/figures/classification/curves/
python -m src.cli curves --runs outputs/checkpoints/<scratch_run_dir> outputs/checkpoints/<final_run_dir> \
    --labels "Scratch CNN" "ResNet50 final"

# Predict one image
python -m src.cli predict --task classification --checkpoint outputs/checkpoints/<run_dir>/best.pt --image bird.jpg
```

Any config value can be changed from the command line with `--override key=value`,
e.g. `--override optim.lr=3e-4 data.batch_size=32`.

Each run writes `outputs/checkpoints/<run_name>_<timestamp>/` with `best.pt` (best val accuracy),
`last.pt` (for resuming) and `history.csv` (one row per epoch).

### Trained models

All trained models are on [Google Drive](https://drive.google.com/drive/folders/1x-o4TiZagPx3iNt2oovr7WjlaOippsWK?usp=share_link),
so inference does not need any training. The final model is `best.pt` in the `3_FINAL_stage2_grid10` folder.
Pass the downloaded file to `--checkpoint`:

```bash
python -m src.cli predict --task classification --checkpoint path/to/best.pt --image bird.jpg
```

## Colorization (Milestone 2)

Grayscale -> color with a U-Net on the shared encoder. The model gets only L (lightness, the
grayscale photo) and predicts ab (the color channels of CIELAB); the output image keeps the input L.
The encoder starts from the Phase 1 ResNet50 classifier (81.8% val): download its `best.pt` from the
[team Drive](https://drive.google.com/drive/folders/1x-o4TiZagPx3iNt2oovr7WjlaOippsWK?usp=share_link)
(`3_FINAL_stage2_grid10`) and pass it as `model.encoder_from`.

```bash
# Smoke test: 1 epoch on 64 images (checks data, model, W&B and checkpoints)
python -m src.cli train --task colorization --config configs/color_frozen.yaml \
    --override model.encoder_from=path/to/phase1/best.pt data.limit=64 train.epochs=1 run_name=smoke

# Experiment 1: frozen encoder, only the decoder trains
python -m src.cli train --task colorization --config configs/color_frozen.yaml \
    --override model.encoder_from=path/to/phase1/best.pt

# Experiment 2: fine-tune the encoder too (encoder lr 1e-4, decoder lr 1e-3)
python -m src.cli train --task colorization --config configs/color_finetune.yaml \
    --override model.encoder_from=path/to/phase1/best.pt

# Colorize one image -> outputs/figures/colorization/<name>_colorized.png and <name>_comparison.png
python -m src.cli predict --task colorization --checkpoint outputs/checkpoints/<run_dir>/best.pt --image bird.jpg
```

Both runs pick `best.pt` by **val PSNR** (RGB, dB, higher is better). Every epoch also logs val MAE (RGB)
and `val_psnr_gray`, the PSNR of a gray "no color" guess: the baseline the model has to beat.
Compare the runs (curves per run, val PSNR per epoch, table; best run first):

```bash
python -m src.cli curves --task colorization --runs outputs/checkpoints/<frozen_run_dir> outputs/checkpoints/<finetune_run_dir> \
    --labels "Frozen encoder" "Fine-tuned encoder" --out-dir outputs/figures/colorization/curves
```

On Kaggle, use `notebooks/kaggle_colorization.ipynb` (both runs, the comparison and sample colorizations).

## Hyperparameter tuning (Task 1.2)

Grid search and random search over transfer learning stage 2 (12 trials each, 8 epochs per trial).
Every trial starts from the stage 1 `best.pt` and is an ordinary training run, tracked in W&B.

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

- `outputs/tuning/<experiment>/results.csv` gets one row per trial: settings, best val accuracy,
  time, W&B run id, and `ok` or `failed`. W&B groups: `cls-tuning-grid`, `cls-tuning-random`.
- Interrupted? Run the same command again: trials already in `results.csv` are skipped.
- Trial checkpoints are deleted after each trial (`keep_checkpoints: false`); `history.csv` stays.
- On a Mac, start long searches with `caffeinate -i python -m src.cli tune ...` so the laptop does not sleep.
  Keep it plugged in with the lid open: closing the lid on battery puts it to sleep anyway.
- `compare-tuning` compares best val accuracy, number of trials and total time. Only successful trials
  count toward the time; failed attempts are listed separately.

## Experiment tracking (Weights & Biases / CoreWeave Forge)

Every run is logged to the team's W&B project, so all members' runs share one dashboard.

```bash
wandb login                      # once per machine; paste your API key from your W&B settings
python -m src.cli train --task classification --config configs/cls_scratch.yaml \
    --override tracking.wandb_entity=<team-name>
```

- Set `tracking.wandb_entity` in the config to the team name (or pass it with `--override`).
- On Kaggle, add your key as a secret named `WANDB_API_KEY` (*Add-ons → Secrets*); the launcher notebook reads it.
- No internet or no account: `--override tracking.wandb_mode=offline`, then `wandb sync wandb/offline-run-*` later.
- Never commit an API key.

## EDA (Task 1.1)

```bash
python -m src.cli eda --config configs/eda.yaml --step N   # N = 1..10, see docs/eda_findings.md
```
