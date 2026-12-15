"""Command line entry point.

Usage:
    python -m src.cli eda      --config configs/eda.yaml --step N
    python -m src.cli train    --task classification --config configs/cls_scratch.yaml [--override optim.lr=3e-4 ...]
    python -m src.cli train    --task classification --config configs/cls_scratch.yaml --resume <run_dir>/last.pt
    python -m src.cli tune     --task classification --method grid --config configs/tuning/cls_grid.yaml \
                               --override model.init_from=<stage1_run_dir>/best.pt [--max-trials 1]
    python -m src.cli compare-tuning --configs configs/tuning/cls_grid.yaml configs/tuning/cls_random.yaml
    python -m src.cli evaluate --task classification --checkpoint <run_dir>/best.pt [--split val|test]
    python -m src.cli metrics  --predictions outputs/predictions/<run_dir>_<split>.npz [--top-pairs 15]
    python -m src.cli gradcam  --checkpoint <run_dir>/best.pt [--image bird.jpg | --n 6]
    python -m src.cli curves   --runs <run_dir> [<run_dir> ...] [--labels "Name 1" "Name 2" ...]
    python -m src.cli predict  --task classification --checkpoint <run_dir>/best.pt --image bird.jpg [--topk 5]

Milestone 2, colorization:
    python -m src.cli train    --task colorization --config configs/color_frozen.yaml \
                               --override model.encoder_from=<phase1_run_dir>/best.pt
    python -m src.cli train    --task colorization --config configs/color_finetune.yaml \
                               --override model.encoder_from=<phase1_run_dir>/best.pt
    python -m src.cli predict  --task colorization --checkpoint <run_dir>/best.pt --image bird.jpg [--out-dir DIR]

Milestone 2, captioning:
    python -m src.cli train    --task caption --config configs/caption_lstm.yaml \
                               --override model.encoder_from=<phase1_run_dir>/best.pt
    python -m src.cli predict  --task caption --checkpoint <run_dir>/best.pt --image bird.jpg
    python -m src.cli predict  --task caption --checkpoint <run_dir>/best.pt --val-samples 10 [--beam-size 1 for greedy]
    python -m src.cli evaluate --task colorization --checkpoint <run_dir>/best.pt [--split val|test]
    python -m src.cli figures  --task colorization|caption --run <run_dir name> [--split val|test]
    python -m src.cli evaluate --task caption --checkpoint <run_dir>/best.pt [--split val|test] [--beam-size 1 for greedy]
    python -m src.cli evaluate --task caption --model blip-base --split test   # open-source baseline, as-is
    python -m src.cli evaluate --task colorization --model zhang-eccv16 --split test
    python -m src.cli curves   --task caption --runs <run_dir> --out-dir outputs/figures/captioning/curves
"""

import argparse
import contextlib
import logging
import sys
from pathlib import Path
from typing import TextIO


class _Tee:
    """Write everything to several streams at once (here: the terminal and a text file)."""

    def __init__(self, *streams: TextIO) -> None:
        self.streams = streams

    def write(self, text: str) -> None:
        for s in self.streams:
            s.write(text)

    def flush(self) -> None:
        for s in self.streams:
            s.flush()


def _report_metrics(predictions: str | Path, figures_dir: str | Path, top_pairs: int,
                    log_checkpoint: str | Path | None = None) -> None:
    """Full metrics from an `evaluate` .npz: print a summary, save 3 tables and 2 figures.

    log_checkpoint: also add the numbers to the W&B run that trained this checkpoint (no model run).
    """
    import pandas as pd

    from src.evaluation.metrics import (
        confusion, load_predictions, most_confused_pairs, per_class_metrics, summary_metrics)
    from src.visualization.evaluation import plot_confused_pairs, plot_confusion_matrix

    logits, labels, names = load_predictions(predictions)
    stem = Path(predictions).stem  # <run>_<timestamp>_<split>
    run, split = stem.rsplit("_", 2)[0], stem.rsplit("_", 1)[1]
    s = summary_metrics(logits, labels, names)
    per_class = per_class_metrics(logits, labels, names)
    cm = confusion(logits, labels, len(names))
    pairs = most_confused_pairs(cm, names, top_pairs)

    out = Path(figures_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([s]).to_csv(out / f"{stem}_summary.csv", index=False, float_format="%.4f")
    per_class.to_csv(out / f"{stem}_per_class.csv", index=False, float_format="%.4f")
    pairs.to_csv(out / f"{stem}_confused_pairs.csv", index=False, float_format="%.4f")
    where = f"{run}, {split} set ({s['n']:,} images)"
    figures = [plot_confused_pairs(pairs, f"Most-confused species pairs: {where}", out / f"{stem}_confused_pairs.png"),
               plot_confusion_matrix(cm, names, f"Confusion matrix: {where}", out / f"{stem}_confusion_matrix.png")]

    print(f"\nFull metrics, {where}:")
    print(f"  top-1 {s['top1']:.4f}  top-5 {s['top5']:.4f}")
    print(f"  macro precision {s['macro_precision']:.4f}  recall {s['macro_recall']:.4f}  F1 {s['macro_f1']:.4f}")
    print(f"  mistakes that stay within the same group (e.g. warbler -> warbler): {s['within_group_error_share']:.1%}")
    print("Hardest species (lowest F1): " + ", ".join(
        f"{r['class']} {r['f1']:.2f}" for _, r in per_class.nsmallest(5, "f1").iterrows()))
    print("Most confused (true -> predicted, wrong / all):")
    for _, p in pairs.head(5).iterrows():
        print(f"  {p['true']} -> {p['predicted']}  {p['count']}/{p['true_total']}")
    print(f"Tables:  {out}/{stem}_{{summary,per_class,confused_pairs}}.csv")
    print("Figures: " + "  ".join(str(f) for f in figures))

    if log_checkpoint:
        import torch

        from src.evaluation.inference import log_to_training_run

        loss = torch.nn.functional.cross_entropy(torch.from_numpy(logits), torch.from_numpy(labels).long()).item()
        log_to_training_run(log_checkpoint, split, {"acc": s["top1"], "top5": s["top5"], "loss": loss, "n": s["n"],
                                                    **{k: s[k] for k in ("macro_precision", "macro_recall",
                                                                         "macro_f1", "within_group_error_share")}})


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m src.cli", description="From Pixels to Language")
    sub = parser.add_subparsers(dest="command", required=True)

    eda = sub.add_parser("eda", help="Run one step of the exploratory data analysis (Task 1.1)")
    eda.add_argument("--config", required=True, help="Path to the EDA YAML config")
    eda.add_argument("--step", type=int, required=True, help="EDA step number to run")

    train = sub.add_parser("train", help="Train a model from a YAML config, tracked in W&B")
    train.add_argument("--task", choices=["classification", "colorization", "caption"], default="classification")
    train.add_argument("--config", required=True, help="Path to the training YAML config")
    train.add_argument("--override", nargs="*", default=[], metavar="KEY=VALUE",
                       help="Change config values, e.g. optim.lr=3e-4 train.epochs=5")
    train.add_argument("--resume", help="last.pt of an interrupted run, to continue it")

    tune = sub.add_parser("tune", help="Grid or random search: one W&B-tracked training run per trial")
    tune.add_argument("--task", choices=["classification"], default="classification")
    tune.add_argument("--method", choices=["grid", "random"], required=True)
    tune.add_argument("--config", required=True, help="Tuning YAML in configs/tuning/")
    tune.add_argument("--override", nargs="*", default=[], metavar="KEY=VALUE",
                      help="Training config changes for EVERY trial, e.g. model.init_from=<stage1>/best.pt")
    tune.add_argument("--max-trials", type=int, help="Run only the first N trials (1 = test the setup)")
    tune.add_argument("--results-dir", help="Where results.csv goes (default: results_dir in the config)")

    compare = sub.add_parser("compare-tuning", help="Compare finished searches: table + figures (Task 1.2)")
    compare.add_argument("--task", choices=["classification"], default="classification")
    compare.add_argument("--configs", nargs="+", required=True, help="Tuning YAMLs of the searches to compare")
    compare.add_argument("--out-dir", default="outputs/figures/tuning", help="Where the table and figures go")

    evaluate = sub.add_parser("evaluate", help="Evaluate a checkpoint on the val set (or the test set, final only)")
    evaluate.add_argument("--task", choices=["classification", "colorization", "caption"], default="classification")
    evaluate.add_argument("--checkpoint", help="Our trained model to evaluate (required unless --model is given)")
    evaluate.add_argument("--model", choices=["blip-base", "blip-large", "zhang-eccv16"], help="score an open-source "
                          "model instead of ours, as-is on the test set (benchmark baseline): blip-* with --task "
                          "caption, zhang-eccv16 with --task colorization")
    evaluate.add_argument("--split", choices=["val", "test"], default="val")
    evaluate.add_argument("--out-dir", default="outputs/predictions", help="Where to save the raw predictions "
                          "(classification .npz, colorization per-image .csv + sample .npz, caption .json)")
    evaluate.add_argument("--figures-dir", help="Where the metric tables and figures go "
                          "(default: outputs/figures/<classification|colorization|captioning>)")
    evaluate.add_argument("--top-pairs", type=int, default=15, help="classification only: most-confused pairs shown")
    evaluate.add_argument("--beam-size", type=int, default=3, help="caption only: 3 = beam search (default, the "
                          "final setting), 1 = greedy")

    metrics = sub.add_parser("metrics", help="Full metrics + figures from saved predictions (no model run)")
    metrics.add_argument("--predictions", required=True, help="An .npz written by `evaluate`")
    metrics.add_argument("--figures-dir", default="outputs/figures/classification",
                         help="Where the metric tables and figures go")
    metrics.add_argument("--top-pairs", type=int, default=15, help="How many most-confused pairs to show")
    metrics.add_argument("--checkpoint", help="Also log the numbers to the W&B run that trained this checkpoint")

    predict = sub.add_parser("predict", help="Classify one image (species), colorize it, or caption it")
    predict.add_argument("--task", choices=["classification", "colorization", "caption"], default="classification")
    predict.add_argument("--checkpoint", required=True)
    predict.add_argument("--image", help="The image to run the model on (required, except caption --val-samples)")
    predict.add_argument("--val-samples", type=int, help="caption only: caption the first N val images instead, "
                         "next to their human captions -> outputs/captions/val_samples.txt")
    predict.add_argument("--beam-size", type=int, default=3, help="caption only: 3 = beam search keeping the 3 best "
                         "partial captions (default, the final setting), 1 = greedy")
    predict.add_argument("--topk", type=int, default=5, help="classification only")
    predict.add_argument("--out-dir", default="outputs/figures/colorization", help="colorization only: output images")

    figures = sub.add_parser("figures", help="M2 output figures from saved `evaluate` files (no model run)")
    figures.add_argument("--task", choices=["colorization", "caption"], required=True)
    figures.add_argument("--run", required=True, help="Run folder name used by evaluate, e.g. color-finetune")
    figures.add_argument("--split", choices=["val", "test"], default="val")
    figures.add_argument("--pred-dir", default="outputs/predictions", help="Where evaluate saved its files")
    figures.add_argument("--out-dir", help="Default: outputs/figures/colorization or outputs/figures/captioning")
    figures.add_argument("--n", type=int, help="Images per grid (default: 8 colorization, 6 caption)")

    gradcam = sub.add_parser("gradcam", help="Grad-CAM heatmaps: one image, or N correct + N wrong val images")
    gradcam.add_argument("--checkpoint", required=True)
    gradcam.add_argument("--image", help="Explain this image; without it, val images are picked")
    gradcam.add_argument("--n", type=int, default=6, help="Correct and wrong val images per figure")
    gradcam.add_argument("--seed", type=int, help="Which val images are picked (default: the run's seed)")
    gradcam.add_argument("--out-dir", default="outputs/figures/classification/gradcam")

    curves = sub.add_parser("curves", help="Training curves per run + a comparison of the runs, from history.csv")
    curves.add_argument("--task", choices=["classification", "colorization", "caption"], default="classification")
    curves.add_argument("--runs", nargs="+", required=True, help="Run folders (with history.csv) or history.csv files")
    curves.add_argument("--labels", nargs="+", help="Names for the runs in the figures (default: folder names)")
    curves.add_argument("--out-dir", default="outputs/figures/classification/curves")

    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # captions contain characters the Windows console codepage cannot print
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2"):  # the HF hub logs one line per HTTP request
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.command == "evaluate" and not (args.checkpoint or args.model):
        parser.error("evaluate needs --checkpoint (our model) or --model (an open-source baseline)")
    if args.command == "evaluate" and args.model:
        needed = "colorization" if args.model == "zhang-eccv16" else "caption"
        if args.task != needed or args.split != "test":
            parser.error(f"--model {args.model} goes with --task {needed} --split test")

    if args.command == "eda":
        from src.eda_steps import STEPS
        from src.utils.config import load_eda_config

        if args.step not in STEPS:
            parser.error(f"--step must be one of {sorted(STEPS)}")
        cfg = load_eda_config(args.config)
        # Print to the terminal AND save the same text to outputs/eda/stepNN_output.txt
        out_txt = Path(cfg.stats_dir) / f"step{args.step:02d}_output.txt"
        out_txt.parent.mkdir(parents=True, exist_ok=True)
        with open(out_txt, "w", encoding="utf-8") as f, contextlib.redirect_stdout(_Tee(sys.stdout, f)):
            STEPS[args.step](cfg)
        print(f"\nThis output was also saved to {out_txt}")

    elif args.command == "train":
        from src.training.run import train_caption, train_classification, train_colorization
        from src.utils.config import load_train_config

        cfg = load_train_config(args.config, args.override)
        if cfg.task != args.task:
            parser.error(f"--task {args.task} but the config says task: {cfg.task}")
        if args.task == "colorization":
            if not cfg.model.encoder_from and not args.resume:
                print("WARNING: no model.encoder_from: the encoder starts from ImageNet weights, not from the "
                      "Phase 1 classifier. Fine for a smoke test only.")
            result = train_colorization(cfg, resume=args.resume)
        elif args.task == "caption":
            if not cfg.model.encoder_from and not args.resume:
                print("WARNING: no model.encoder_from: the frozen encoder is the ImageNet ResNet50, not the "
                      "Phase 1 classifier. Fine for a smoke test only.")
            result = train_caption(cfg, resume=args.resume)
        else:
            result = train_classification(cfg, resume=args.resume)
        print(f"\nBest {cfg.train.monitor}: {result['best_metric']:.4f} (epoch {result['best_epoch']}, "
              f"{result['epochs_run']} epochs, {result['train_time_s'] / 60:.1f} min)")
        print(f"Checkpoints: {result['ckpt_dir']}/best.pt and last.pt")
        print(f"W&B run:     {result['run_id']}  (project {cfg.tracking.wandb_project})")

    elif args.command == "tune":
        from src.tuning.run import run_search, summarize
        from src.utils.config import load_train_config, load_tune_config

        cfg = load_tune_config(args.config)
        if cfg.method != args.method:
            parser.error(f"--method {args.method} but the config says method: {cfg.method}")
        base = load_train_config(cfg.base_config, args.override)
        if base.task != args.task:
            parser.error(f"--task {args.task} but {cfg.base_config} says task: {base.task}")
        if not base.model.init_from:
            print("WARNING: no model.init_from: trials start from ImageNet weights + a random head, "
                  "not from the stage 1 checkpoint. Fine for a smoke test only.")
        out = run_search(cfg, args.override, args.max_trials, args.results_dir)

        metric = f"best_{base.train.monitor}"
        s = summarize(out, metric, base.train.monitor_mode)
        print(f"\n{cfg.method} search {cfg.experiment}: {s['n_ok']} ok, {s['n_failed']} failed, "
              f"{s['total_time_s'] / 60:.1f} min in total")
        if s["best"]:
            b = s["best"]
            print(f"Best trial: {b['run_name']}  {metric} {float(b[metric]):.4f}  (W&B run {b['run_id']})")
            print("Settings:   " + "  ".join(f"{k}={b[k]}" for k in cfg.space))
        print(f"All trials: {out}")

    elif args.command == "compare-tuning":
        from src.tuning.compare import comparison_table, load_search
        from src.utils.config import load_train_config, load_tune_config
        from src.visualization.tuning import plot_best_so_far, plot_settings_effect

        cfgs = [load_tune_config(p) for p in args.configs]
        methods = [c.method for c in cfgs]
        if len(set(methods)) != len(methods):
            parser.error(f"Compare searches with different methods, got {methods}")
        bases = [load_train_config(c.base_config) for c in cfgs]
        if any(b.task != args.task for b in bases):
            parser.error(f"--task {args.task} but a base config has another task")
        targets = {(b.train.monitor, b.train.monitor_mode) for b in bases}
        if len(targets) != 1:
            parser.error(f"The searches pick their best trial by different metrics {targets}, so they cannot be compared")
        monitor, mode = targets.pop()
        metric = f"best_{monitor}"

        searches = [load_search(c) for c in cfgs]
        table = comparison_table(searches, metric, mode).round(
            {metric: 4, "hours_to_best": 2, "total_hours": 2, "min_per_trial": 1, "failed_min": 1})
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        name = "_vs_".join(methods)
        table.to_csv(out_dir / f"{name}.csv", index=False)
        figures = [plot_best_so_far(searches, metric, out_dir / f"{name}_best_so_far.png", mode),
                   plot_settings_effect(searches, metric, out_dir / f"{name}_settings.png")]
        print("\n" + table.to_string(index=False))
        print(f"\nTable:   {out_dir / f'{name}.csv'}")
        print("Figures: " + "  ".join(str(f) for f in figures))

    elif args.command == "evaluate" and args.model == "zhang-eccv16":
        from src.evaluation.colorize import evaluate_colorizer
        from src.models.zhang_eccv16 import load_zhang_eccv16
        from src.utils.device import get_device

        r = evaluate_colorizer(None, args.split, out_dir=args.out_dir,
                               figures_dir=args.figures_dir or "outputs/figures/colorization",
                               model=load_zhang_eccv16(get_device("auto")), run_name=args.model)
        print(f"\n{args.model}, test set ({r['n']} color images): PSNR {r['psnr']:.2f} dB  MAE {r['mae']:.4f}  "
              f"gray guess {r['psnr_gray']:.2f} dB  gain {r['gain_db']:+.2f} dB")
        print(f"Per-image scores: {r['per_image_file']}")
        print(f"Summary:          {r['summary_file']}")

    elif args.command == "evaluate" and args.model:
        from src.evaluation.oss_baselines import evaluate_oss_captioner

        r = evaluate_oss_captioner(args.model, args.split, args.beam_size, out_dir=args.out_dir,
                                   figures_dir=args.figures_dir or "outputs/figures/captioning")
        print(f"\n{args.model}, test set ({r['n']} images, beam size {r['beam_size']}): "
              + "  ".join(f"{k} {r[k]:.4f}" for k in ("bleu1", "bleu2", "bleu3", "bleu4", "rougeL")))
        print(f"Variety: {r['unique_captions']} different captions for {r['n']} images, "
              f"{r['exact_match']:.1%} copied word for word from a reference")
        print(f"Captions saved to {r['captions_file']}")
        print(f"Summary saved to  {r['summary_file']}")

    elif args.command == "evaluate" and args.task == "caption":
        from src.evaluation.caption import evaluate_captioner
        from src.evaluation.inference import log_to_training_run

        r = evaluate_captioner(args.checkpoint, args.split, args.beam_size, out_dir=args.out_dir,
                               figures_dir=args.figures_dir or "outputs/figures/captioning")
        print(f"\n{args.split} set ({r['n']} images, beam size {r['beam_size']}): "
              + "  ".join(f"{k} {r[k]:.4f}" for k in ("bleu1", "bleu2", "bleu3", "bleu4", "rougeL")))
        print(f"Variety: {r['unique_captions']} different captions for {r['n']} images, "
              f"{r['exact_match']:.1%} copied word for word from a reference")
        print(f"Captions saved to {r['captions_file']}")
        print(f"Summary saved to  {r['summary_file']}")
        label = args.split if args.beam_size == 3 else f"{args.split}_beam{args.beam_size}"
        log_to_training_run(args.checkpoint, label, {k: r[k] for k in ("bleu1", "bleu2", "bleu3", "bleu4", "rougeL",
                                                                      "unique_captions", "exact_match", "n")})

    elif args.command == "evaluate" and args.task == "colorization":
        from src.evaluation.colorize import evaluate_colorizer
        from src.evaluation.inference import log_to_training_run

        r = evaluate_colorizer(args.checkpoint, args.split, out_dir=args.out_dir,
                               figures_dir=args.figures_dir or "outputs/figures/colorization")
        print(f"\n{args.split} set ({r['n']} color images): PSNR {r['psnr']:.2f} dB  MAE {r['mae']:.4f}  "
              f"gray guess {r['psnr_gray']:.2f} dB  gain {r['gain_db']:+.2f} dB")
        print(f"Per-image scores saved to {r['per_image_file']}")
        print(f"Sample images saved to    {r['samples_file']}")
        print(f"Summary saved to          {r['summary_file']}")
        log_to_training_run(args.checkpoint, args.split, {k: r[k] for k in ("psnr", "mae", "psnr_gray", "gain_db",
                                                                           "n")})

    elif args.command == "evaluate":
        from src.evaluation.inference import evaluate_checkpoint

        r = evaluate_checkpoint(args.checkpoint, args.split, args.out_dir, log_to_wandb=False)  # logged below
        print(f"\n{args.split} set ({r['n']} images): top-1 acc {r['acc']:.4f}  top-5 acc {r['top5']:.4f}  "
              f"loss {r['loss']:.4f}")
        print(f"Predictions saved to {r['predictions_file']}")
        _report_metrics(r["predictions_file"], args.figures_dir or "outputs/figures/classification", args.top_pairs,
                        log_checkpoint=args.checkpoint)

    elif args.command == "metrics":
        _report_metrics(args.predictions, args.figures_dir, args.top_pairs, log_checkpoint=args.checkpoint)

    elif args.command == "predict" and not args.image and not (args.task == "caption" and args.val_samples):
        parser.error("predict needs --image (or, for --task caption, --val-samples N)")

    elif args.command == "predict" and args.task == "caption":
        from src.evaluation.caption import caption_image, caption_val_samples

        if args.val_samples:
            out = caption_val_samples(args.checkpoint, args.val_samples, beam_size=args.beam_size)
            print("\n" + out.read_text(encoding="utf-8"))
            print(f"Saved to {out}")
        else:
            print(f"\nCaption for {args.image}:\n  {caption_image(args.checkpoint, args.image, beam_size=args.beam_size)}")

    elif args.command == "predict" and args.task == "colorization":
        from src.evaluation.colorize import colorize_image

        r = colorize_image(args.checkpoint, args.image, args.out_dir)
        if r["psnr"] is not None:
            print(f"\nPSNR against the original colors: {r['psnr']:.2f} dB")
        print(f"Colorized image: {r['colorized']}")
        print(f"Comparison:      {r['figure']}")

    elif args.command == "predict":
        from src.evaluation.inference import predict_image

        print(f"\nTop-{args.topk} predictions for {args.image}:")
        for name, p in predict_image(args.checkpoint, args.image, args.topk):
            print(f"  {p:6.1%}  {name}")

    elif args.command == "figures" and args.task == "colorization":
        from src.visualization.m2_outputs import colorization_figures

        paths = colorization_figures(args.run, args.split, args.pred_dir,
                                     args.out_dir or "outputs/figures/colorization", n_grid=args.n or 8)
        print("\nFigures: " + "  ".join(str(p) for p in paths))

    elif args.command == "figures":
        from src.data.loading import load_cub_split
        from src.utils.config import DataConfig
        from src.visualization.m2_outputs import caption_figures

        data = DataConfig()  # dataset names + cache folder; val rows are rows of the official train split
        name, hf_split = (data.train_name, "train") if args.split == "val" else (data.test_name, "test")
        hf = load_cub_split(name, hf_split, data.cache_dir).select_columns(["image"])
        paths = caption_figures(args.run, args.split, hf, args.pred_dir,
                                args.out_dir or "outputs/figures/captioning", n_grid=args.n or 6)
        print("\nFigures: " + "  ".join(str(p) for p in paths))

    elif args.command == "gradcam":
        from src.visualization.gradcam import explain_checkpoint

        paths = explain_checkpoint(args.checkpoint, args.out_dir, args.n, args.seed, args.image)
        print("\nGrad-CAM figures: " + "  ".join(str(p) for p in paths))

    elif args.command == "curves":
        from src.visualization.curves import (
            comparison_table, load_history, plot_comparison, plot_run_curves, run_label)

        files = [Path(r) / "history.csv" if Path(r).is_dir() else Path(r) for r in args.runs]
        labels = args.labels or [run_label(f) for f in files]
        if len(labels) != len(files):
            parser.error(f"--labels needs one name per run: {len(files)} runs, {len(labels)} labels")
        histories = {label: load_history(f) for label, f in zip(labels, files)}
        out = Path(args.out_dir)
        if args.task == "caption":  # one captioning model: one figure per run, no comparison
            from src.visualization.caption_curves import plot_caption_curves

            figures = [plot_caption_curves(h, label, out / f"{run_label(f)}_curves.png")
                       for (label, h), f in zip(histories.items(), files)]
            print("Figures: " + "  ".join(str(f) for f in figures))
            return
        if args.task == "colorization":
            from src.visualization.color_curves import (
                color_comparison_table, plot_color_comparison, plot_color_run_curves)

            plot_run_curves, plot_comparison, comparison_table = (  # noqa: F811  same flow, colorization figures
                plot_color_run_curves, plot_color_comparison, color_comparison_table)
        figures = [plot_run_curves(h, label, out / f"{run_label(f)}_curves.png")
                   for (label, h), f in zip(histories.items(), files)]
        figures.append(plot_comparison(histories, out / "comparison.png"))
        table = comparison_table(histories)
        table.to_csv(out / "comparison.csv", index=False, float_format="%.4f")
        print("\n" + table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(f"\nTable:   {out / 'comparison.csv'}")
        print("Figures: " + "  ".join(str(f) for f in figures))


if __name__ == "__main__":
    main()
