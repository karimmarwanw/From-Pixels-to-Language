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
so inference does not need any training. The final classifier is `best.pt` in the `3_FINAL_stage2_grid10` folder,
the colorizer is in `4_COLORIZATION_finetune` and the captioner in `5_CAPTIONING_lstm_attention`.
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

Evaluation: the final colorizer (`color-finetune`, W&B `z4ceoxw2`) is in the team Drive folder
`4_COLORIZATION_finetune` as `best.zip`. That file is the PyTorch checkpoint itself (a `.pt` is a zip archive),
so save it as `outputs/checkpoints/color-finetune/best.pt` without unzipping.

```bash
# Colorize every val image once: PSNR, MAE and the gray-guess PSNR per image (grayscale photos left out)
python -m src.cli evaluate --task colorization --checkpoint outputs/checkpoints/color-finetune/best.pt --split val
# Final model only, ONCE: the test set
python -m src.cli evaluate --task colorization --checkpoint outputs/checkpoints/color-finetune/best.pt --split test
```

Open-source baseline for the benchmark: Zhang et al., "Colorful Image Colorization" (ECCV 2016), the authors'
released ImageNet weights run as they are (no training on CUB) on the same test images, scored with the same code.
The network is copied from github.com/richzhang/colorization (BSD 2-Clause) into `src/models/zhang_eccv16.py`; the
first run downloads its weights (about 123 MB) into the torch hub cache.
If that download fails with `CERTIFICATE_VERIFY_FAILED` (python.org Python on macOS), run
`/Applications/Python 3.x/Install Certificates.command` once, or prefix the command with
`SSL_CERT_FILE="$(python -m certifi)"`.

```bash
python -m src.cli evaluate --task colorization --model zhang-eccv16 --split test
python -m src.cli figures  --task colorization --run zhang-eccv16 --split test
```

Outputs: `outputs/predictions/<run>_<split>_colorization.csv` (scores per image),
`outputs/predictions/<run>_<split>_colorization_samples.npz` (gray / colorized / truth of 16 random images
and the 4 best and 4 worst, for the figures) and `outputs/figures/colorization/<run>_<split>_summary.csv`
(mean PSNR, MAE, gray PSNR and the gain over gray in dB); also added to the training run in W&B as `<split>_eval_*`.
Scores are averaged per image, so val PSNR can differ by a few hundredths of a dB from the training log,
which averaged per batch.

Figures from those saved files (no model run, so the test figures never re-run the test set):

```bash
# gray | colorized | truth grid, best and worst images, histogram of the gain over gray -> outputs/figures/colorization/
python -m src.cli figures --task colorization --run color-finetune --split val
```

## Captioning (Milestone 2)

Image -> sentence. The Phase 1 ResNet50 encoder is **frozen**; its last feature map (7 x 7) gives 49 image
regions. An LSTM decoder with attention writes the caption one word at a time: before every word it
looks at the regions that matter for that word. Training uses teacher forcing (the true previous word
is the input); inference is beam search with 3 beams (keeps the 3 most likely partial captions and
returns the best whole one, until `<eos>` or 40 tokens; `--beam-size 1` = greedy, the most likely word each step).
The vocabulary is `data/processed/vocab.json` (1,123 words, training captions only).
Pass the Phase 1 `best.pt` from the [team Drive](https://drive.google.com/drive/folders/1x-o4TiZagPx3iNt2oovr7WjlaOippsWK?usp=share_link)
(`3_FINAL_stage2_grid10`) as `model.encoder_from`.

```bash
# Smoke test: 1 epoch on 64 images (checks data, model, W&B and checkpoints)
python -m src.cli train --task caption --config configs/caption_lstm.yaml \
    --override model.encoder_from=path/to/phase1/best.pt data.limit=64 train.epochs=1 run_name=caption-smoke

# Full run (final settings): 30 epochs, best.pt = lowest val loss (~76 s/epoch on an M3 Pro)
python -m src.cli train --task caption --config configs/caption_lstm.yaml \
    --override model.encoder_from=path/to/phase1/best.pt

# Caption one image (beam search 3 by default; add --beam-size 1 for greedy)
python -m src.cli predict --task caption --checkpoint outputs/checkpoints/<run_dir>/best.pt --image bird.jpg

# Generated vs human captions for the first 10 val images -> outputs/captions/val_samples.txt
python -m src.cli predict --task caption --checkpoint outputs/checkpoints/<run_dir>/best.pt --val-samples 10

# Training curves (train vs val loss and token accuracy) -> outputs/figures/captioning/curves/
python -m src.cli curves --task caption --runs outputs/checkpoints/<run_dir> [...] --out-dir outputs/figures/captioning/curves
```

Final model: `caption-AB-combo` (W&B `hvw1oiey`), val loss 2.218 and val token accuracy 47.9% at
epoch 30 of 30, generating with beam search 3 (`best.pt` in the Drive folder `5_CAPTIONING_lstm_attention`).
It came out of one-change experiments against the first run (val loss 2.430, 44.8%): 30 epochs + lr 1e-3
and a bigger LSTM (hidden 1024, dropout 0.3) both helped and are combined; 448 px images did not help.
Details in `docs/experiment_log.md`.

Every epoch logs the loss and the **token accuracy** (share of next words predicted right, padding not
counted). BLEU-1..4 and ROUGE-L against all reference captions are computed in the evaluation step:

```bash
# Caption every val image once and score it (BLEU-1..4, ROUGE-L against ALL references of each image)
python -m src.cli evaluate --task caption --checkpoint path/to/caption/best.pt --split val
# Same with greedy decoding, to compare with beam search 3 (saved under its own file names)
python -m src.cli evaluate --task caption --checkpoint path/to/caption/best.pt --split val --beam-size 1
# Final model only, ONCE: the test set
python -m src.cli evaluate --task caption --checkpoint path/to/caption/best.pt --split test
```

Open-source baseline for the benchmark: BLIP (Salesforce's COCO-trained captioner on Hugging Face), run as it is
(no training on CUB) on the same test images and scored with the same code. The first run downloads the model
(about 1 GB for `blip-base`) into the Hugging Face cache.

```bash
python -m src.cli evaluate --task caption --model blip-base --split test   # or blip-large
python -m src.cli figures  --task caption --run blip-base --split test     # its generated vs human captions
```

Outputs: `outputs/predictions/<run>_<split>_captions.json` (every generated caption with its references and
its ROUGE-L) and `outputs/figures/captioning/<run>_<split>_summary.csv`; the scores are also added to the
training run in W&B as `<split>_eval_*`. BLEU is computed at corpus level (nltk `corpus_bleu`); ROUGE-L is
the LCS F-score against the best reference of each image, averaged over images (`src/evaluation/caption_metrics.py`).
The summary also reports `unique_captions` (how many different captions the model wrote) and `exact_match`
(share of images whose caption is copied word for word from one of its references), because BLEU alone
rewards a model that repeats the same safe sentence.

```bash
# generated vs human captions, and beam 3 vs greedy (if the --beam-size 1 file exists) -> outputs/figures/captioning/
python -m src.cli figures --task caption --run caption-AB-combo --split val
```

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
