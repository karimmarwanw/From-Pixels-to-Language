"""Task 1.1 EDA, one function per step: python -m src.cli eda --config configs/eda.yaml --step N

These functions are the CLI's reporting layer: they call the reusable logic in
src/data/ and src/visualization/ and print what they find, so printing is fine here.
All steps use the official TRAIN set only; the test set is never loaded.
"""

import json
import random
import textwrap
from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Image as HFImage
from PIL import Image as PILImage

from src.data.captions import (
    caption_table,
    clean_caption,
    clean_description,
    load_typo_map,
    remove_punctuation,
    repair_encoding,
    tokenize,
)
from src.data.class_stats import class_counts, imbalance_summary
from src.data.duplicates import (
    DUPLICATE_TYPES,
    duplicate_type,
    exact_duplicate_groups,
    find_near_duplicates,
    load_or_build_hashes,
    nearest_distances,
)
from src.data.image_stats import load_or_build_image_stats
from src.data.loading import get_label_names, load_cub_split
from src.data.normalization import compute_channel_stats, load_stats, save_stats
from src.data.split import load_split, make_split, save_split
from src.data.transforms import build_eval_transform, build_train_transform
from src.data.lab import AB_SCALE, L_SCALE, L_SHIFT, lab_to_rgb, rgb_to_lab
from src.data.vocab import Vocab, count_words
from src.utils.config import EDAConfig
from src.visualization.eda import (
    plot_caption_lengths,
    plot_channel_stats,
    plot_class_distribution,
    plot_color_modes,
    plot_image_grid,
    plot_image_pairs,
    plot_image_rows,
    plot_image_sizes,
    plot_nearest_distance,
    plot_records,
    plot_split_distribution,
    plot_text_rows,
    plot_word_bars,
    plot_word_frequency,
)


def _header(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def step1_inspect(cfg: EDAConfig) -> None:
    """Load the official train set, print its schema and a few full records, and show their images."""
    train = load_cub_split(cfg.train_name, "train", cfg.cache_dir)
    names = get_label_names(train)

    _header("STEP 1 - Load & inspect (official train set)")
    print(f"Rows:    {len(train)}")
    print(f"Columns: {train.column_names}")
    print("\nSchema:")
    for col, feature in train.features.items():
        kind = type(feature).__name__
        detail = f"{feature.num_classes} classes" if kind == "ClassLabel" else str(feature)
        print(f"  {col:<12} {kind:<11} {detail}")
    print(f"\nClass names: {len(names)}  (first 3: {names[:3]}, last: {names[-1]!r})")

    idx = sorted(random.Random(cfg.seed).sample(range(len(train)), cfg.n_inspect))
    images, titles = [], []
    for i in idx:
        rec = train[i]
        img = rec["image"]
        _header(f"Record {i}")
        print(f"id:          {rec['id']}")
        print(f"file_name:   {rec['file_name']}")
        print(f"label:       {rec['label']} -> {names[rec['label']]}")
        print(f"image:       {img.width}x{img.height} px (W x H), mode {img.mode}, format {img.format}")
        print(f"description: {len(rec['description'])} characters, {rec['description'].count(chr(10))} newline(s)")
        print("raw (repr, so the \\n separators are visible):")
        print(f"  {rec['description']!r}")
        images.append(img)
        titles.append(f"{names[rec['label']]} (label {rec['label']})\n{img.width}x{img.height}, {img.mode}\nrow {i}")

    out = plot_records(images, titles, "Step 1 - three training records",
                       Path(cfg.figures_dir) / "step01_records.png")
    _header("Figure")
    print(f"  {out}")


def step2_class_distribution(cfg: EDAConfig) -> None:
    """Images per class in the official train set: summary, extremes, and two plots."""
    train = load_cub_split(cfg.train_name, "train", cfg.cache_dir)
    counts = class_counts(train["label"], get_label_names(train))  # label column only, no images decoded
    s = imbalance_summary(counts)

    _header("STEP 2 - Class distribution (official train set)")
    print(f"Classes: {s['classes']}   Images: {s['images']}")
    print(f"Images per class -> min {s['min']} | max {s['max']} | mean {s['mean']:.2f} | "
          f"median {s['median']:.0f}")
    print(f"Imbalance ratio (max / min): {s['imbalance_ratio']:.3f}")

    _header("How many classes have N images")
    for n, k in counts["count"].value_counts().sort_index().items():
        print(f"  {n} images: {k:>3} classes")

    smallest = counts[counts["count"] == s["min"]]
    smallest = smallest if len(smallest) > 5 else counts.tail(5)  # show every class tied at the minimum
    _header(f"{len(smallest)} smallest classes")
    print(smallest.sort_values("label").to_string(index=False))
    _header("5 largest classes")
    n_max = (counts["count"] == s["max"]).sum()
    print(f"({n_max} classes are tied at the maximum of {s['max']}; showing the first 5 by label)")
    print(counts.head(5).to_string(index=False))

    out = plot_class_distribution(counts, Path(cfg.figures_dir) / "step02_class_distribution.png")
    _header("Figure")
    print(f"  {out}")


def step3_image_properties(cfg: EDAConfig) -> None:
    """Sizes, aspect ratios, color modes, corrupted / small / gray / dark / bright images."""
    train = load_cub_split(cfg.train_name, "train", cfg.cache_dir)
    names = get_label_names(train)
    df = load_or_build_image_stats(
        train, names, Path(cfg.stats_dir) / "image_stats.csv", cfg.gray_tolerance, cfg.rebuild_stats
    )
    ok = df[df["ok"]]
    cols = ["index", "class_name", "width", "height", "mode"]

    _header("STEP 3 - Image properties & quality (official train set)")
    print(f"Images scanned: {len(df)}   decoded OK: {len(ok)}   formats: {df['format'].value_counts().to_dict()}")
    print("\nSummary (px, bytes, brightness 0-255):")
    summary = ok[["width", "height", "aspect", "short_side", "n_bytes", "mean_brightness"]].describe()
    print(summary.loc[["min", "25%", "50%", "mean", "75%", "max"]].round(2).to_string())
    longest_500 = ((ok["width"] == 500) | (ok["height"] == 500)).mean()
    print(f"\nImages whose longest side is 500 px: {longest_500:.1%}")

    _header("Corrupted files (fail to decode)")
    bad = df[~df["ok"]]
    print(f"Count: {len(bad)}")
    if len(bad):
        print(bad[["index", "file_name", "error"]].to_string(index=False))

    _header("Color modes")
    print(df["mode"].value_counts().to_string())
    gray = ok[ok["gray_content"].astype(bool)]
    print(f"\nGrayscale images ({len(gray)}): stored as 'L', or stored as RGB but with no color "
          f"(every pixel has |R-G|,|G-B|,|R-B| <= {cfg.gray_tolerance}):")
    print(gray[cols + ["max_channel_diff"]].to_string(index=False))
    near = ok[(~ok["gray_content"].astype(bool)) & (ok["max_channel_diff"] <= 20)]
    print(f"\nNearly gray (channel difference {cfg.gray_tolerance + 1}-20), kept as color: {len(near)}")
    if len(near):
        print(near[cols + ["max_channel_diff"]].to_string(index=False))

    _header(f"Small images (shorter side < {cfg.small_side_px} px, will be upscaled)")
    small = ok[ok["short_side"] < cfg.small_side_px].sort_values("short_side")
    print(f"Count: {len(small)} ({len(small) / len(ok):.1%})")
    print(small[cols + ["short_side"]].head(10).to_string(index=False))

    wide = ok[ok["aspect"] > cfg.wide_aspect].sort_values("aspect", ascending=False)
    tall = ok[ok["aspect"] < cfg.tall_aspect].sort_values("aspect")
    dark = ok[ok["mean_brightness"] < cfg.dark_brightness].sort_values("mean_brightness")
    bright = ok[ok["mean_brightness"] > cfg.bright_brightness].sort_values("mean_brightness", ascending=False)

    _header(f"Extreme aspect ratios (wide: > {cfg.wide_aspect}, tall: < {cfg.tall_aspect})")
    print(f"Very wide: {len(wide)}");  print(wide[cols + ["aspect"]].head(5).round(2).to_string(index=False))
    print(f"\nVery tall: {len(tall)}"); print(tall[cols + ["aspect"]].head(5).round(2).to_string(index=False))

    _header(f"Very dark (< {cfg.dark_brightness}) and very bright (> {cfg.bright_brightness}); "
            "mean pixel value, 0 = black, 255 = white")
    print(f"Very dark: {len(dark)}");     print(dark[cols + ["mean_brightness"]].head(5).round(1).to_string(index=False))
    print(f"\nVery bright: {len(bright)}"); print(bright[cols + ["mean_brightness"]].head(5).round(1).to_string(index=False))

    categories = [
        ("Corrupted (cannot be opened)", bad, "fails to decode"),
        ("Grayscale", gray, f"mode L, or RGB with channel difference <= {cfg.gray_tolerance}"),
        ("Small", small, f"shorter side < {cfg.small_side_px} px"),
        ("Very wide", wide, f"aspect > {cfg.wide_aspect}"),
        ("Very tall", tall, f"aspect < {cfg.tall_aspect}"),
        ("Very dark", dark, f"mean brightness < {cfg.dark_brightness}"),
        ("Very bright", bright, f"mean brightness > {cfg.bright_brightness}"),
    ]
    _header("Summary: unusual images (official train set)")
    print(f"{'category':<30}{'count':>6}{'share':>8}   rule")
    for name, sub, rule in categories:
        print(f"{name:<30}{len(sub):>6}{len(sub) / len(df):>8.1%}   {rule}")
    flagged = set().union(*(set(sub["index"]) for _, sub, _ in categories))
    print(f"{'Any of the above (unique)':<30}{len(flagged):>6}{len(flagged) / len(df):>8.1%}"
          "   an image can be in several categories")

    # ------------------------------------------------------------------ figures
    figs = Path(cfg.figures_dir)
    out_sizes = plot_image_sizes(ok, cfg.small_side_px, figs / "step03_image_sizes.png")
    n_rgb_gray = int((gray["mode"] == "RGB").sum())
    out_modes = plot_color_modes(
        ["RGB (color)", "RGB, but no color", "L (grayscale)"],
        [int((ok["mode"] == "RGB").sum()) - n_rgb_gray, n_rgb_gray, int((ok["mode"] == "L").sum())],
        figs / "step03_color_modes.png",
    )
    n = cfg.n_unusual
    groups = [
        (f"Grayscale ({len(gray)})", gray.head(n), lambda r: f"{r['mode']}, max diff {r['max_channel_diff']}"),
        (f"Small ({len(small)})", small.head(n), lambda r: f"{r['width']}x{r['height']}"),
        (f"Wide {len(wide)} / tall {len(tall)}", pd.concat([wide.head(n - min(len(tall), 2)), tall.head(2)]),
         lambda r: f"aspect {r['aspect']:.2f}"),
        (f"Very dark ({len(dark)})", dark.head(n), lambda r: f"brightness {r['mean_brightness']:.0f}"),
        (f"Very bright ({len(bright)})", bright.head(n), lambda r: f"brightness {r['mean_brightness']:.0f}"),
    ]
    rows = []
    for title, sub, describe in groups:
        images = [train[int(i)]["image"] for i in sub["index"]]
        captions = [f"{r['class_name']}\nrow {r['index']} | {describe(r)}" for _, r in sub.iterrows()]
        rows.append((title, images, captions))
    out_grid = plot_image_rows(rows, "Step 3 - unusual training images", figs / "step03_unusual_images.png")

    _header("Files")
    for p in [Path(cfg.stats_dir) / "image_stats.csv", out_sizes, out_modes, out_grid]:
        print(f"  {p}")


def step4_duplicates(cfg: EDAConfig) -> None:
    """Exact (MD5) and near (pHash) duplicates within the official train set."""
    train = load_cub_split(cfg.train_name, "train", cfg.cache_dir)
    names = get_label_names(train)
    hashes = load_or_build_hashes(train, Path(cfg.stats_dir) / "image_hashes.csv", cfg.rebuild_stats)

    def describe(i: int) -> str:
        img = train[i]["image"]
        return f"row {i:>4}  {names[hashes.label[i]]:<26} {img.width}x{img.height}"

    _header("STEP 4 - Duplicates (official train set)")
    exact = exact_duplicate_groups(hashes)
    print(f"Exact duplicates (identical file bytes, same MD5): {len(exact)} group(s)")
    for g in exact:
        print("  " + "  =  ".join(describe(i) for i in g))

    near = find_near_duplicates(hashes["phash"], cfg.dup_max_distance)
    near["same_class"] = hashes.label[near.a].to_numpy() == hashes.label[near.b].to_numpy()
    near["type"] = [
        duplicate_type(hashes.md5[a], hashes.md5[b], train[a]["image"].size, train[b]["image"].size)
        for a, b in zip(near.a, near.b)
    ]
    _header(f"All duplicate pairs (pHash Hamming distance <= {cfg.dup_max_distance} of 64 bits)")
    print(f"Pairs: {len(near)}   same class: {near.same_class.sum()}   different class: {(~near.same_class).sum()}")
    for r in near.itertuples():
        print(f"  [{r.type}] d={r.distance}:  {describe(r.a)}   ~   {describe(r.b)}")
    involved = sorted(set(near.a) | set(near.b))
    print(f"\nImages involved: {len(involved)}  ->  extra copies: {len(involved) - len(near)}")

    _header("Duplicate pairs by type")
    print(f"{'type':<20}{'pairs':>6}   meaning")
    meaning = {
        "exact": "identical file bytes (same MD5)",
        "resized": "same photo, different width x height",
        "edited / re-saved": "same photo and size, pixels changed (brightness/contrast or recompression)",
    }
    for t in DUPLICATE_TYPES:
        print(f"{t:<20}{(near.type == t).sum():>6}   {meaning[t]}")
    print(f"{'total':<20}{len(near):>6}")

    nearest = nearest_distances(hashes["phash"])
    _header("Distance from each image to its most similar other image")
    for d, n in zip(*np.unique(nearest, return_counts=True)):
        if d <= cfg.dup_max_distance + 6:
            print(f"  distance {d:>2}: {n:>5} images")
    print(f"  median: {np.median(nearest):.0f} bits  -> a typical image is far from every other image")

    lookalikes = find_near_duplicates(hashes["phash"], cfg.dup_max_distance + 4)
    lookalikes = lookalikes[lookalikes.distance > cfg.dup_max_distance].head(cfg.n_lookalikes)

    # ------------------------------------------------------------------ figures
    def pair(a: int, b: int, label: str) -> tuple:
        ia, ib = train[a]["image"], train[b]["image"]
        return (ia, ib, f"{names[hashes.label[a]]}\nrow {a} | {ia.width}x{ia.height}",
                f"{names[hashes.label[b]]}\nrow {b} | {ib.width}x{ib.height}", label)

    figs = Path(cfg.figures_dir)
    out_dups = plot_image_pairs([pair(r.a, r.b, f"{r.type}, d = {r.distance}") for r in near.itertuples()],
                                "Step 4 - duplicate pairs in the train set", figs / "step04_duplicate_pairs.png")
    out_look = plot_image_pairs([pair(r.a, r.b, f"d = {r.distance}") for r in lookalikes.itertuples()],
                                "Step 4 - closest pairs that are NOT duplicates",
                                figs / "step04_closest_non_duplicates.png")
    out_hist = plot_nearest_distance(nearest.tolist(), cfg.dup_max_distance, figs / "step04_nearest_distance.png")

    _header("Files")
    for p in [Path(cfg.stats_dir) / "image_hashes.csv", out_dups, out_look, out_hist]:
        print(f"  {p}")


def step5_samples(cfg: EDAConfig) -> None:
    """Random sample grid with captions, and rows of look-alike species (fine-grained task)."""
    train = load_cub_split(cfg.train_name, "train", cfg.cache_dir)
    names = get_label_names(train)
    rng = random.Random(cfg.seed)

    # The first caption only: proper caption splitting/cleaning is step 6.
    def first_caption(description: str) -> str:
        return description.split("\n")[0].strip()

    _header(f"STEP 5 - {cfg.n_samples} random training images (seed {cfg.seed})")
    idx = sorted(rng.sample(range(len(train)), cfg.n_samples))
    images, titles = [], []
    for i in idx:
        rec = train[i]
        caption = first_caption(rec["description"])
        print(f"row {i:>4}  {names[rec['label']]:<28} \"{caption}\"")
        images.append(rec["image"])
        titles.append(f"{names[rec['label']]} (row {i})\n" + textwrap.fill(f'"{caption}"', cfg.caption_wrap))
    out_grid = plot_image_grid(images, titles, cfg.sample_cols,
                               f"Step 5 - {cfg.n_samples} random training images with one of their captions",
                               Path(cfg.figures_dir) / "step05_random_samples.png")

    _header("How fine-grained is the task? Species sharing their last name word")
    families = pd.Series([n.split()[-1] for n in names]).value_counts()
    print(f"{'family word':<14}{'species':>8}")
    for word, k in families[families > 1].head(12).items():
        print(f"{word:<14}{k:>8}")
    print(f"... {int((families > 1).sum())} family words are shared by 2+ species, "
          f"covering {int(families[families > 1].sum())} of {len(names)} species")

    rows = []
    for word in cfg.similar_groups:
        group = [lbl for lbl, n in enumerate(names) if word in n.split()]
        _header(f"Look-alike group '{word}': {len(group)} species, one random image each")
        group_images, group_titles = [], []
        for lbl in group:
            i = rng.choice([j for j, y in enumerate(train["label"]) if y == lbl])
            rec = train[i]
            print(f"  {names[lbl]:<24} row {i:>4}  \"{first_caption(rec['description'])}\"")
            group_images.append(rec["image"])
            group_titles.append(f"{names[lbl]}\nrow {i}")
        rows.append((f"{word}s ({len(group)})", group_images, group_titles))
    out_similar = plot_image_rows(rows, "Step 5 - look-alike species: classes differ in small details",
                                  Path(cfg.figures_dir) / "step05_similar_species.png")

    _header("Files")
    for p in [out_grid, out_similar]:
        print(f"  {p}")


def step6_captions(cfg: EDAConfig) -> None:
    """Captions: count per image, duplicates, lengths, vocabulary, characters, typos, color/body words."""
    from spellchecker import SpellChecker  # only this step needs it

    train = load_cub_split(cfg.train_name, "train", cfg.cache_dir)
    descriptions = train["description"]  # text column only, no images decoded
    caps = caption_table(descriptions)
    figs = Path(cfg.figures_dir)

    # ------------------------------------------------------------ 1. structure
    _header("STEP 6 - Caption analysis (official train set)")
    raw_lines = pd.Series([len(d.split("\n")) for d in descriptions])
    per_image = caps.groupby("image").size().reindex(range(len(descriptions)), fill_value=0)
    print(f"Images: {len(descriptions)}   captions (non-empty): {len(caps)}")
    print(f"Raw lines per description (split on \\n): {raw_lines.value_counts().to_dict()}")
    print(f"Descriptions ending with \\n: {sum(d.endswith(chr(10)) for d in descriptions)}  "
          "-> the last split piece is always an empty string")
    print(f"Non-empty captions per image: {per_image.value_counts().to_dict()}")
    not_ten = per_image[per_image != 10]
    print(f"Images WITHOUT exactly 10 captions: {len(not_ten)}" + (f" -> {not_ten.to_dict()}" if len(not_ten) else ""))
    print(f"Captions containing uppercase letters: {(caps.caption != caps.caption.str.lower()).sum()}")

    # ------------------------------------------------------------ 2. duplicates
    _header("Duplicate captions")
    dup_in_image = caps.groupby("image")["caption"].apply(lambda s: len(s) - s.nunique())
    print(f"Images with a repeated caption: {(dup_in_image > 0).sum()}  "
          f"(repeats per image: {dup_in_image[dup_in_image > 0].value_counts().sort_index().to_dict()})")
    print(f"Repeated captions within images (extra copies): {dup_in_image.sum()}")
    ex = dup_in_image[dup_in_image > 0].index[0]
    rep = caps[caps.image == ex].caption.value_counts()
    print(f"  example, image {ex}: {rep[rep > 1].index[0]!r} x{rep.iloc[0]}")
    distinct = caps.caption.nunique()
    print(f"\nDistinct captions in the whole set: {distinct} of {len(caps)} ({distinct / len(caps):.1%})")
    print("Most repeated captions across images (template-like):")
    for text, n in caps.caption.value_counts().head(10).items():
        print(f"  {n:>4} x  {text!r}")

    # --------------------------------------------------------------- 3. length
    _header("Caption length")
    for col, unit in [("n_words", "words"), ("n_chars", "characters")]:
        q = caps[col].quantile([0.95, 0.99])
        print(f"{unit:<11} min {caps[col].min():>3} | median {caps[col].median():>4.0f} | mean {caps[col].mean():>5.1f} | "
              f"95th pct {q[0.95]:>4.0f} | 99th pct {q[0.99]:>4.0f} | max {caps[col].max():>3}")
    print("\nShortest captions:")
    for c in caps.nsmallest(5, "n_words").caption:
        print(f"  {c!r}")
    print("Longest caption:")
    print(f"  {caps.loc[caps.n_words.idxmax(), 'caption']!r}")

    # ----------------------------------------------------------- 4. vocabulary
    _header("Vocabulary (words = lowercase letters with optional apostrophe; digits/punctuation excluded)")
    words = pd.Series([w for c in caps.caption for w in tokenize(c)]).value_counts()
    print(f"Word occurrences (tokens): {words.sum():,}   distinct words (vocabulary): {len(words):,}")
    print(f"Words seen once: {(words == 1).sum():,}   twice: {(words == 2).sum():,}   "
          f"-> {((words <= 2).sum()) / len(words):.0%} of the vocabulary is rare")
    print(f"\n{'min frequency':<16}{'vocab size':>11}{'tokens covered':>16}")
    vocab_sizes = []
    for t in cfg.min_freq_options:
        kept = words[words >= t]
        vocab_sizes.append(len(kept))
        print(f">= {t:<13}{len(kept):>11,}{kept.sum() / words.sum():>16.2%}")
    print(f"\nTop {cfg.n_top_words} words:")
    print("  " + ", ".join(f"{w} ({n})" for w, n in words.head(cfg.n_top_words).items()))

    # ----------------------------------------------------------- 5. characters
    _header("Characters")
    text = "".join(caps.caption)
    punct = pd.Series([ch for ch in text if not ch.isalnum() and ch != " "]).value_counts()
    print("Punctuation / symbols: " + ", ".join(f"{ch!r} {n}" for ch, n in punct.items()))
    broken = caps[caps.caption.str.contains("�")]
    print(f"\nCaptions with the replacement character U+FFFD (broken encoding): {len(broken)} "
          f"({text.count(chr(0xFFFD))} characters)")
    if len(broken):
        print(f"  example (repr): {broken.caption.iloc[0][:80]!r}...")
        print("  pattern: every space was replaced by two U+FFFD characters -> the words are intact")
    other = pd.Series([ch for ch in text if ord(ch) > 127 and ch != "�"]).value_counts()
    print(f"Other non-ASCII characters: {other.to_dict() if len(other) else 'none'}")
    digits = caps[caps.caption.str.contains(r"\d")]
    print(f"Captions with digits: {len(digits)}, e.g. {digits.caption.iloc[0][-60:]!r}" if len(digits) else "Digits: none")

    # ---------------------------------------------------------------- 6. typos
    _header("Possible typos (words not in an English dictionary, pyspellchecker)")
    spell = SpellChecker()
    unknown = words[[w not in spell for w in words.index]]
    print(f"Unknown words: {len(unknown):,} distinct, {unknown.sum():,} occurrences "
          f"({unknown.sum() / words.sum():.2%} of all tokens)")
    print("\nMost frequent unknown words (bird vocabulary AND its misspellings):")
    print("  " + ", ".join(f"{w} ({n})" for w, n in unknown.head(30).items()))
    print("\nRare unknown words with the spellchecker's suggestion (NOT applied; many are wrong):")
    for w in unknown[unknown <= 2].index[:15]:
        example = next(c for c in caps.caption if w in tokenize(c))
        print(f"  {w:<14} -> {str(spell.correction(w)):<12} in {example[:70]!r}")

    # ------------------------------------------------------ 7. color/body words
    _header("Color words and body-part words")
    colors = [(w, int(words.get(w, 0))) for w in cfg.color_words]
    parts = [(w, int(words.get(w, 0))) for w in cfg.body_part_words]
    colors.sort(key=lambda x: -x[1])
    parts.sort(key=lambda x: -x[1])
    print("Colors:     " + ", ".join(f"{w} ({n})" for w, n in colors))
    print("Body parts: " + ", ".join(f"{w} ({n})" for w, n in parts))
    has_color = caps.caption.apply(lambda c: any(w in cfg.color_words for w in tokenize(c)))
    print(f"\nCaptions mentioning at least one color word: {has_color.mean():.1%}")

    # -------------------------------------------------------------- figures
    content = words[[w not in cfg.stop_words for w in words.index]]
    outs = [
        plot_caption_lengths(caps.n_words, caps.n_chars, figs / "step06_caption_lengths.png"),
        plot_word_bars(
            [(f"Top {cfg.n_top_words} words", list(words.head(cfg.n_top_words).items())),
             (f"Top {cfg.n_top_words} content words (stop words removed)", list(content.head(cfg.n_top_words).items()))],
            "Step 6 - most frequent words in the captions", figs / "step06_top_words.png"),
        plot_word_bars([("Color words", colors), ("Body-part words", parts)],
                       "Step 6 - what the captions talk about", figs / "step06_color_bodypart_words.png"),
        plot_word_frequency(words.tolist(), cfg.min_freq_options, vocab_sizes, figs / "step06_word_frequency.png"),
    ]

    # ------------------------------------------- examples of what needs fixing
    names = get_label_names(train)
    rows = []
    if len(broken):
        b = broken.iloc[0]
        rows.append((f"1. Broken encoding: {len(broken)} captions (spaces became U+FFFD)", train[int(b.image)]["image"], [
            (f"image {b.image} - {names[train[int(b.image)]['label']]}", False),
            ("raw:      " + b.caption, True),
            ("repaired: " + " ".join(b.caption.replace("�", " ").split()), False),
        ]))
    rep_img = int(dup_in_image.idxmax())  # the image with the most repeats
    rep_caps = caps[caps.image == rep_img].caption.tolist()
    counts = pd.Series(rep_caps).value_counts()
    rows.append((f"2. Repeated within one image: {(dup_in_image > 0).sum()} images, {dup_in_image.sum()} extra copies",
                 train[rep_img]["image"],
                 [(f"image {rep_img} - {names[train[rep_img]['label']]} - its 10 captions:", False)]
                 + [(f"{k + 1:>2}. {c}" + (f"   <- appears {counts[c]}x" if counts[c] > 1 else ""), counts[c] > 1)
                    for k, c in enumerate(rep_caps)]))
    short = caps[caps.n_words < 2]
    for _, s_row in short.iterrows():
        rows.append((f"3. Cut-off caption ({len(short)})", train[int(s_row.image)]["image"],
                     [(f"image {s_row.image} - {names[train[int(s_row.image)]['label']]}", False),
                      (f"caption: {s_row.caption!r}", True),
                      ("other captions of the same image, for comparison:", False)]
                     + [(f"   {c}", False) for c in caps[caps.image == s_row.image].caption.head(3)]))
    typo_lines = [("word        sentence it appears in", False)]
    for w in cfg.typo_examples:
        hit = next((c for c in caps.caption if w in tokenize(c)), None)
        if hit is not None:
            typo_lines.append((f"{w:<11} {hit}  ({int(words.get(w, 0))}x in total)", True))
    rows.append((f"4. Typos: {len(unknown):,} words not in a dictionary ({unknown.sum() / words.sum():.2%} of words)",
                 None, typo_lines))
    outs.append(plot_text_rows(rows, "Step 6 - caption problems found in the official train set",
                               figs / "step06_caption_problems.png"))

    template = caps.caption.value_counts().index[0]
    holders = caps[caps.caption == template].image.drop_duplicates()
    picked, seen = [], set()
    for i in holders:  # one image per species, to show it is used for different birds
        lbl = train[int(i)]["label"]
        if lbl not in seen:
            seen.add(lbl)
            picked.append(int(i))
        if len(picked) == cfg.n_template_examples:
            break
    outs.append(plot_image_rows(
        [(f"{len(holders)} images", [train[i]["image"] for i in picked],
          [f"{names[train[i]['label']]}\nimage {i}" for i in picked])],
        f'Step 6 - the same caption on different birds: "{template}"', figs / "step06_template_captions.png"))
    _header("Files")
    for p in outs:
        print(f"  {p}")


def step7_split(cfg: EDAConfig) -> None:
    """Stratified 85/15 train/val split of the official train set, duplicate pairs kept together."""
    train = load_cub_split(cfg.train_name, "train", cfg.cache_dir)
    names = get_label_names(train)
    labels = list(train["label"])

    # Duplicate pairs from step 4 (same hashes, same threshold) must stay on one side.
    hashes = load_or_build_hashes(train, Path(cfg.stats_dir) / "image_hashes.csv", cfg.rebuild_stats)
    dup_pairs = find_near_duplicates(hashes["phash"], cfg.dup_max_distance)
    groups = [[int(r.a), int(r.b)] for r in dup_pairs.itertuples()]

    train_idx, val_idx = make_split(labels, cfg.val_size, cfg.seed, groups)
    save_split(cfg.split_path, train_idx, val_idx, train["file_name"], cfg.val_size, cfg.seed, groups)

    _header(f"STEP 7 - Train/val split (official train set, val_size={cfg.val_size}, seed={cfg.seed})")
    n = len(labels)
    print(f"Official train: {n}  ->  train {len(train_idx)} ({len(train_idx) / n:.1%})  +  "
          f"val {len(val_idx)} ({len(val_idx) / n:.1%})")
    print(f"Duplicate pairs kept on the same side: {len(groups)}")
    for a, b in groups:
        side = "val" if a in set(val_idx) else "train"
        print(f"  rows {a} + {b} ({names[labels[a]]}) -> both in {side}")

    tr_counts = Counter(labels[i] for i in train_idx)
    va_counts = Counter(labels[i] for i in val_idx)
    tr_per_class = [tr_counts[c] for c in range(len(names))]
    va_per_class = [va_counts[c] for c in range(len(names))]
    _header("Images per class")
    print(f"{'part':<7}{'min':>5}{'max':>5}{'mean':>7}   classes with N images")
    for part, per in [("train", tr_per_class), ("val", va_per_class)]:
        hist = dict(sorted(Counter(per).items()))
        print(f"{part:<7}{min(per):>5}{max(per):>5}{np.mean(per):>7.2f}   {hist}")
    val_share = [v / (t + v) for t, v in zip(tr_per_class, va_per_class)]
    print(f"\nVal share per class: min {min(val_share):.1%}, max {max(val_share):.1%} (target {cfg.val_size:.0%})")

    _header("Checks")
    train_set, val_set = set(train_idx), set(val_idx)
    checks = [
        ("train and val do not overlap", not (train_set & val_set)),
        ("train + val cover every row exactly once", len(train_set | val_set) == n == len(train_idx) + len(val_idx)),
        ("every class appears in val", len(va_counts) == len(names)),
        ("duplicate pairs are on the same side", all((a in val_set) == (b in val_set) for a, b in groups)),
        ("same seed gives the same split", make_split(labels, cfg.val_size, cfg.seed, groups) == (train_idx, val_idx)),
        ("saved file reads back identically", load_split(cfg.split_path) == (train_idx, val_idx)),
    ]
    for text, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {text}")

    out = plot_split_distribution(tr_per_class, va_per_class, Path(cfg.figures_dir) / "step07_split_distribution.png")
    _header("Files")
    for p in [Path(cfg.split_path), out]:
        print(f"  {p}")


def step8_normalization(cfg: EDAConfig) -> None:
    """Per-channel mean/std on the 85% train part only, compared with ImageNet; saved for training."""
    train = load_cub_split(cfg.train_name, "train", cfg.cache_dir)
    train_idx, val_idx = load_split(cfg.split_path)  # the split from step 7: only train_idx is used here

    mean, std = compute_channel_stats(train, train_idx, cfg.image_size)
    save_stats(cfg.stats_path, mean, std, computed_on=f"train part of {cfg.split_path}",
               n_images=len(train_idx), image_size=cfg.image_size, scale="pixel / 255, RGB order")

    _header(f"STEP 8 - Normalization statistics ({len(train_idx)} train images, val/test NOT used)")
    print(f"Images used: {len(train_idx)} (train part)   excluded: {len(val_idx)} val images + the whole test set")
    print(f"Each image: .convert('RGB') -> resize to {cfg.image_size}x{cfg.image_size} -> pixel / 255\n")
    print(f"{'channel':<9}{'CUB mean':>10}{'ImageNet':>10}{'diff':>8}   {'CUB std':>9}{'ImageNet':>10}{'diff':>8}")
    for c, name in enumerate(["Red", "Green", "Blue"]):
        print(f"{name:<9}{mean[c]:>10.4f}{cfg.imagenet_mean[c]:>10.4f}{mean[c] - cfg.imagenet_mean[c]:>+8.4f}   "
              f"{std[c]:>9.4f}{cfg.imagenet_std[c]:>10.4f}{std[c] - cfg.imagenet_std[c]:>+8.4f}")

    # What a pixel looks like after normalizing with ImageNet values instead of ours:
    shifted = [(m - im) / s for m, im, s in zip(mean, cfg.imagenet_mean, cfg.imagenet_std)]
    scaled = [s / s_im for s, s_im in zip(std, cfg.imagenet_std)]
    _header("If we normalized CUB images with the ImageNet values instead of CUB's own")
    print("their average would land at " + ", ".join(f"{v:+.3f}" for v in shifted) + "  (ideal: 0, 0, 0)")
    print("and their spread at        " + ", ".join(f"{v:.3f}" for v in scaled) + "   (ideal: 1, 1, 1)")

    out = plot_channel_stats((mean, std), (cfg.imagenet_mean, cfg.imagenet_std),
                             Path(cfg.figures_dir) / "step08_channel_stats.png")
    _header("Files")
    for p in [Path(cfg.stats_path), out]:
        print(f"  {p}")


def step9_cleaning(cfg: EDAConfig) -> None:
    """Clean the official train set: images -> RGB (verified), captions -> cleaned lists, saved to JSON."""
    from spellchecker import SpellChecker  # only steps 6 and 9 need it

    train =load_cub_split(cfg.train_name, "train", cfg.cache_dir)
    names = get_label_names(train)
    descriptions = train["description"]
    figs = Path(cfg.figures_dir)

    # ------------------------------------------------------------------ images
    _header("STEP 9 - Cleaning (official train set)  |  Part 1: images -> RGB")
    raw = train.select_columns(["image"]).cast_column("image", HFImage(decode=False))
    modes_before, failed, not_rgb_after = Counter(), [], []
    for i, rec in enumerate(raw):
        try:
            with PILImage.open(BytesIO(rec["image"]["bytes"])) as img:
                modes_before[img.mode] += 1
                rgb = img.convert("RGB")
                if rgb.mode != "RGB" or len(rgb.getbands()) != 3:
                    not_rgb_after.append(i)
        except Exception as exc:  # recorded, not raised
            failed.append((i, repr(exc)))
    print(f"Modes before: {dict(modes_before)}")
    print(f"After .convert('RGB'): {len(raw) - len(not_rgb_after) - len(failed)} of {len(raw)} images are 3-channel RGB")
    print(f"Failed to load: {len(failed)}   not RGB after conversion: {len(not_rgb_after)}")
    print("No image is removed or changed on disk: the conversion runs every time an image is loaded.")

    # ---------------------------------------------------------------- captions
    typo_map = load_typo_map(cfg.typo_map_path)
    _header(f"Part 2: captions  |  typo map: {len(typo_map)} hand-checked entries ({cfg.typo_map_path})")
    before = caption_table(descriptions)
    cleaned = [clean_description(d, typo_map, cfg.min_caption_words) for d in descriptions]
    after = pd.DataFrame([{"image": i, "caption": c} for i, caps in enumerate(cleaned) for c in caps])

    # what each rule removed / changed, counted on the same captions
    repaired = before.caption.str.contains("�").sum()
    per_caption = [clean_caption(c, typo_map) for c in before.caption]
    too_short = sum(len(c.split()) < cfg.min_caption_words for c in per_caption)
    typo_fixes = sum(w in typo_map for c in before.caption
                     for w in remove_punctuation(repair_encoding(c).lower()).split())
    with_punct = before.caption.str.contains(r"[^\w\s']").sum()
    repeats_removed = len(before) - too_short - len(after)

    print(f"{'rule':<46}{'affected':>10}")
    for rule, n in [
        ("2. broken spaces repaired (U+FFFD)", repaired),
        ("4. captions that had punctuation removed", with_punct),
        ("5. typo words replaced", typo_fixes),
        (f"6. captions dropped: fewer than {cfg.min_caption_words} words", too_short),
        ("7. captions dropped: repeat within the same image", repeats_removed),
    ]:
        print(f"{rule:<46}{n:>10,}")

    spell = SpellChecker()

    def vocab_stats(texts: list[str], tok) -> tuple[int, int, int]:
        words = Counter(w for t in texts for w in tok(t))
        unknown = sum(n for w, n in words.items() if not w[0].isdigit() and w not in spell)
        return len(words), sum(words.values()), unknown

    v_before = vocab_stats(before.caption.tolist(), tokenize)
    v_after = vocab_stats(after.caption.tolist(), str.split)
    per_image_after = after.groupby("image").size().reindex(range(len(descriptions)), fill_value=0)

    _header("Before vs after")
    rows = [
        ("captions", len(before), len(after)),
        ("images with exactly 10 captions", int((before.groupby('image').size() == 10).sum()), int((per_image_after == 10).sum())),
        ("images with at least 1 caption", before.image.nunique(), int((per_image_after > 0).sum())),
        ("captions containing U+FFFD", repaired, int(after.caption.str.contains("�").sum())),
        ("captions containing punctuation", with_punct, int(after.caption.str.contains(r"[^\w\s'.]").sum())),
        ("vocabulary size (distinct tokens)", v_before[0], v_after[0]),
        ("dictionary-unknown token occurrences", v_before[2], v_after[2]),
    ]
    print(f"{'':<40}{'before':>10}{'after':>10}")
    for label, b, a in rows:
        print(f"{label:<40}{b:>10,}{a:>10,}")
    print(f"\nCaptions per image after cleaning: {dict(sorted(per_image_after.value_counts().items()))}")

    # ------------------------------------------------------------ examples
    _header("Before -> after examples")
    picks = []  # (rule, image index, raw caption)

    def first(mask, rule):
        hit = before[mask].iloc[0]
        picks.append((rule, int(hit.image), hit.caption))

    first(before.caption.str.contains("�"), "broken spaces")
    first(before.caption.str.contains("&"), "& -> and")
    first(before.caption.str.contains(r"\w-\w"), "hyphen split")
    first(before.caption.str.contains(r",\S"), "comma without space")
    first(before.caption.str.contains(r"\d"), "number kept")
    first(before.caption.str.contains("`"), "backtick apostrophe")
    for w in ["retrices", "supercillary", "whtie", "witha"]:
        first(before.caption.apply(lambda c, w=w: w in tokenize(c)), f"typo: {w}")
    example_lines = []
    for rule, i, cap in picks:
        new = clean_caption(cap, typo_map)
        print(f"[{rule}] image {i}\n  before: {cap!r}\n  after:  {new!r}")
        example_lines += [(f"[{rule}]  image {i}", False), ("before: " + cap, True), ("after:  " + new, False), ("", False)]

    rep_img = int((before.groupby("image").size() - per_image_after.reindex(before.image.unique())).idxmax())
    print(f"\n[repeats removed] image {rep_img} ({names[train[rep_img]['label']]}): "
          f"{(before.image == rep_img).sum()} captions -> {len(cleaned[rep_img])}")
    for c in cleaned[rep_img]:
        print(f"  {c}")
    short_img = int(before[before.n_words < cfg.min_caption_words].image.iloc[0])
    print(f"\n[too short dropped] image {short_img}: 'this' removed -> {len(cleaned[short_img])} captions left")

    # ---------------------------------------------------------------- save
    out_json = Path(cfg.captions_path)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({
        "source": "official CUB train set (Multimodal-Fatima/CUB_train); index = row of that dataset",
        "cleaning": "split -> repair U+FFFD -> lowercase -> remove punctuation (keep words, numbers, "
                    "apostrophes) -> typo map -> drop < min_words -> drop repeats within an image",
        "typo_map": cfg.typo_map_path,
        "min_words": cfg.min_caption_words,
        "file_names": list(train["file_name"]),  # list(): the datasets column object is not JSON-serializable
        "captions": cleaned,
    }, indent=1), encoding="utf-8")

    # ------------------------------------------------------------- figures
    outs = [plot_text_rows(
        [("Each cleaning rule on a real caption (orange = raw, black = cleaned)", None, example_lines),
         (f"Repeats removed: image {rep_img} - {names[train[rep_img]['label']]}", train[rep_img]["image"],
          [(f"{(before.image == rep_img).sum()} raw captions -> {len(cleaned[rep_img])} after cleaning:", False)]
          + [(c, False) for c in cleaned[rep_img]])],
        "Step 9 - caption cleaning: before and after", figs / "step09_cleaning_examples.png")]
    counts = per_image_after.value_counts().sort_index()
    outs.append(plot_word_bars([("Images per number of captions after cleaning",
                                 [(f"{k} captions", int(v)) for k, v in counts.iloc[::-1].items()])],
                               "Step 9 - captions per image after cleaning", figs / "step09_captions_per_image.png"))

    _header("Files")
    for p in [out_json, *outs]:
        print(f"  {p}")


def step10_augmentation(cfg: EDAConfig) -> None:
    """Build train/eval transforms, justify each augmentation, and show them on real images."""
    import torch

    train = load_cub_split(cfg.train_name, "train", cfg.cache_dir)
    names = get_label_names(train)
    mean, std = (cfg.imagenet_mean, cfg.imagenet_std) if cfg.normalization == "imagenet" else load_stats(cfg.stats_path)
    aug = dict(crop_scale=cfg.crop_scale, hflip_p=cfg.hflip_p, rotation_deg=cfg.rotation_deg,
               brightness=cfg.brightness, contrast=cfg.contrast)
    train_tf = build_train_transform(cfg.image_size, mean, std, **aug)
    eval_tf = build_eval_transform(cfg.image_size, cfg.resize_size, mean, std)

    _header(f"STEP 10 - Augmentation  |  normalization: {cfg.normalization} (mean {mean}, std {std})")
    print("TRAIN transform (random, new every time an image is loaded):")
    print("  " + "\n  ".join(str(t) for t in train_tf.transforms))
    print("\nVAL / TEST transform (fixed, identical every time):")
    print("  " + "\n  ".join(str(t) for t in eval_tf.transforms))

    _header("Why each augmentation is used or rejected")
    used = [
        ("RandomResizedCrop", f"scale {cfg.crop_scale}", "bird size/position varies; images ~500x375 -> 224 (steps 3, 5); "
                                                         "min scale 0.5 so the bird is rarely cropped out"),
        ("RandomHorizontalFlip", f"p={cfg.hflip_p}", "birds face left or right; a mirrored bird is the same species"),
        ("RandomRotation", f"+-{cfg.rotation_deg} deg", "tilted camera / perched at an angle; corners filled with the mean color"),
        ("ColorJitter brightness/contrast", f"{cfg.brightness}/{cfg.contrast}",
         "lighting varies a lot: 14 very dark, 29 very bright images (step 3)"),
    ]
    rejected = [
        ("RandomVerticalFlip", "birds are never upside down; would create unrealistic images"),
        ("Hue / saturation jitter", "color separates look-alike species (gull bills, warbler throats; steps 5-6); "
                                    "97.6% of captions mention a color"),
        ("RandomGrayscale", "removes color, the key cue; only 5 of 5994 train images are gray"),
        ("Strong crops (scale < 0.5)", "a small bird in a big frame (very bright images, step 3) could be cut out"),
        ("Large rotations", "birds are photographed roughly upright; large angles are unrealistic"),
    ]
    print("USED:")
    for name, setting, why in used:
        print(f"  + {name:<32}{setting:<18}{why}")
    print("REJECTED:")
    for name, why in rejected:
        print(f"  - {name:<32}{why}")

    _header("Sanity check: what the model actually receives")
    train_idx, _ = load_split(cfg.split_path)
    # A RANDOM sample: rows are sorted by species, so the first rows are all sea birds on blue backgrounds.
    picked = random.Random(cfg.seed).sample(train_idx, cfg.n_sanity_images)
    sample = [train[int(i)]["image"] for i in picked]
    x_train = torch.stack([train_tf(img) for img in sample])  # (n, 3, 224, 224)
    x_eval = torch.stack([eval_tf(img) for img in sample])
    for label, x in [("train transform", x_train), ("eval transform", x_eval)]:
        m = x.mean(dim=(0, 2, 3)).tolist()
        s = x.std(dim=(0, 2, 3)).tolist()
        print(f"{label:<16} batch {tuple(x.shape)} {x.dtype}  per-channel mean "
              + ", ".join(f"{v:+.2f}" for v in m) + "  std " + ", ".join(f"{v:.2f}" for v in s))
    print(f"(random {cfg.n_sanity_images} train-part images; step 8 predicted, for the whole train part, means of about "
          "-0.00, +0.19, +0.12 and stds of about 0.99, 0.99, 1.16)")

    # ------------------------------------------------------------- figures
    figs = Path(cfg.figures_dir)
    torch.manual_seed(cfg.seed)  # same random augmentations on every run
    show_train = build_train_transform(cfg.image_size, mean, std, **aug, to_tensor=False)
    show_geo = build_train_transform(cfg.image_size, mean, std, **aug, color_jitter=False, to_tensor=False)
    show_eval = build_eval_transform(cfg.image_size, cfg.resize_size, mean, std, to_tensor=False)

    def aug_rows(tf, ids):
        rows = []
        for i in ids:
            img = train[i]["image"]
            rows.append((names[train[i]["label"]],
                         [img] + [tf(img) for _ in range(cfg.n_aug_examples)],
                         [f"original {img.width}x{img.height}"] + [f"augmented {k + 1}" for k in range(cfg.n_aug_examples)]))
        return rows

    outs = [
        plot_image_rows(aug_rows(show_train, cfg.aug_example_images),
                        "Step 10 - train augmentation: original + random versions (crop, flip, rotate, light)",
                        figs / "step10_train_augmentations.png"),
        plot_image_rows(aug_rows(show_geo, cfg.aug_example_images[:1]),
                        "Step 10 - geometric-only variant (no color change)", figs / "step10_geometric_only.png"),
        plot_image_rows([(f"row {i}", [train[i]["image"], show_eval(train[i]["image"])],
                          [f"original {train[i]['image'].width}x{train[i]['image'].height}",
                           f"val/test input {cfg.image_size}x{cfg.image_size}"])
                         for i in cfg.eval_example_images],
                        f"Step 10 - val/test preprocessing: resize short side to {cfg.resize_size}, "
                        f"center crop {cfg.image_size}", figs / "step10_eval_transform.png"),
    ]
    _header("Files")
    for p in outs:
        print(f"  {p}")


def step11_vocab(cfg: EDAConfig) -> None:
    """Captioning vocabulary (M2) from the cleaned captions of the TRAIN part only; saved for training."""
    captions = json.loads(Path(cfg.captions_path).read_text(encoding="utf-8"))["captions"]
    train_idx, val_idx = load_split(cfg.split_path)
    train_caps = [c for i in train_idx for c in captions[i]]
    val_caps = [c for i in val_idx for c in captions[i]]  # only to MEASURE <unk> rate, never to build
    counts, val_counts = count_words(train_caps), count_words(val_caps)
    n_train, n_val = sum(counts.values()), sum(val_counts.values())

    _header(f"STEP 11 - Captioning vocabulary ({len(train_idx)} train images, val/test NOT used to build it)")
    print(f"Train part: {len(train_caps):,} captions, {n_train:,} words, {len(counts):,} distinct words")
    print(f"Val part:   {len(val_caps):,} captions, {n_val:,} words (used only to measure unknown words)\n")
    print(f"{'min_freq':<10}{'vocab size':>12}{'train words kept':>18}{'val words -> <unk>':>20}")
    vocab_sizes = []
    for t in cfg.min_freq_options:
        v = Vocab.build(train_caps, t)
        vocab_sizes.append(len(v))
        kept = sum(n for n in counts.values() if n >= t) / n_train
        unk = sum(n for w, n in val_counts.items() if w not in v.stoi) / n_val
        mark = "   <- chosen" if t == cfg.vocab_min_freq else ""
        print(f">= {t:<7}{len(v):>12,}{kept:>18.2%}{unk:>20.2%}{mark}")
    print("(vocab size includes the 4 special tokens <pad> <bos> <eos> <unk>)")

    vocab = Vocab.build(train_caps, cfg.vocab_min_freq)
    out_vocab = vocab.save(cfg.vocab_path)

    _header(f"Chosen vocabulary: min_freq = {cfg.vocab_min_freq}, {len(vocab):,} tokens")
    print("First ids: " + ", ".join(f"{i}={vocab.itos[i]}" for i in range(10)))
    print("Last ids:  " + ", ".join(f"{i}={vocab.itos[i]} ({counts[vocab.itos[i]]}x)"
                                    for i in range(len(vocab) - 3, len(vocab))))
    dropped = sorted((w for w, n in counts.items() if n < cfg.vocab_min_freq), key=lambda w: (-counts[w], w))
    print(f"Dropped words (-> <unk>): {len(dropped):,}, e.g. " + ", ".join(dropped[:: max(1, len(dropped) // 12)][:12]))
    example = next(c for c in val_caps if any(w not in vocab.stoi for w in c.split()))
    ids = vocab.encode(example)
    print(f"\nExample (val caption with an unknown word):\n  text:    {example}\n  encode:  {ids}\n"
          f"  decode:  {vocab.decode(ids)}")

    out_fig = plot_word_frequency(list(counts.values()), cfg.min_freq_options, vocab_sizes,
                                  Path(cfg.figures_dir) / "step11_vocab_size.png",
                                  title="Step 11 - word frequencies and vocabulary size (train part only)")
    _header("Files")
    for p in [out_vocab, out_fig]:
        print(f"  {p}")


def step12_lab(cfg: EDAConfig) -> None:
    """RGB -> Lab split used by colorization: what L, a, b look like, and whether ab / 110 fits in [-1, 1]."""
    import torch
    from torchvision.transforms.functional import to_pil_image, to_tensor

    train = load_cub_split(cfg.train_name, "train", cfg.cache_dir)
    train_idx, _ = load_split(cfg.split_path)
    names = get_label_names(train)

    # 1. Value ranges over random train-part images (justifies the fixed scaling)
    rows = random.Random(cfg.seed).sample(train_idx, cfg.n_sanity_images)
    a_min = b_min = float("inf")
    a_max = b_max = float("-inf")
    outside = n_pixels = 0
    max_err = 0.0
    for r in rows:
        img = to_tensor(train[r]["image"].convert("RGB"))  # (3, H, W) in [0, 1]
        L, ab = rgb_to_lab(img)
        a, b = ab * AB_SCALE
        a_min, a_max = min(a_min, a.min().item()), max(a_max, a.max().item())
        b_min, b_max = min(b_min, b.min().item()), max(b_max, b.max().item())
        outside += (ab.abs() > 1).sum().item()
        n_pixels += ab.numel()
        max_err = max(max_err, (lab_to_rgb(L, ab) - img).abs().max().item())

    _header(f"STEP 12 - RGB -> Lab for colorization ({cfg.n_sanity_images} random train-part images)")
    print(f"a (green - / red +):    min {a_min:7.1f}   max {a_max:7.1f}")
    print(f"b (blue - / yellow +):  min {b_min:7.1f}   max {b_max:7.1f}")
    print(f"Scaling ab / {AB_SCALE:.0f}: {outside:,} of {n_pixels:,} values fall outside [-1, 1] "
          f"({outside / n_pixels:.4%})")
    print(f"L is always in [0, 100] -> L / {L_SCALE:.0f} - {L_SHIFT:.0f} is in [-1, 1]")
    print(f"Round trip RGB -> Lab -> RGB: largest pixel error {max_err:.2e} (pixel values are 0-1)")

    # 2. Figure: original | L | a only | b only | rebuilt
    fig_rows = []
    preview_L = torch.tensor(cfg.lab_preview_lightness / L_SCALE - L_SHIFT)
    for r in cfg.lab_example_images:
        rec = train[r]
        img = to_tensor(rec["image"].convert("RGB"))
        L, ab = rgb_to_lab(img)
        flat_L = preview_L.expand_as(L)
        a_only = torch.stack([ab[0], torch.zeros_like(ab[1])])
        b_only = torch.stack([torch.zeros_like(ab[0]), ab[1]])
        images = [
            to_pil_image(img),
            to_pil_image((L + L_SHIFT) / 2),  # L back to [0, 1] as a grayscale image
            to_pil_image(lab_to_rgb(flat_L, a_only)),
            to_pil_image(lab_to_rgb(flat_L, b_only)),
            to_pil_image(lab_to_rgb(L, ab)),
        ]
        captions = ["original (RGB)", "L = model INPUT (grayscale)", "a only: green <-> red",
                    "b only: blue <-> yellow", "L + a + b back to RGB"]
        fig_rows.append((names[rec["label"]].replace("_", " "), images, captions))
    out = plot_image_rows(fig_rows, "Step 12 - Lab split: the model gets L and predicts a and b",
                          Path(cfg.figures_dir) / "step12_lab_split.png")
    _header("Files")
    print(f"  {out}")


def step13_color_pairs(cfg: EDAConfig) -> None:
    """One real colorization batch (L, ab): shapes, ranges, grayscale rows left out, and question/answer pairs."""
    import torch
    from torchvision.transforms.functional import to_pil_image

    from src.data.color_dataset import build_colorization_loaders
    from src.utils.config import DataConfig
    from src.utils.seed import set_seed

    set_seed(cfg.seed)
    dcfg = DataConfig(train_name=cfg.train_name, cache_dir=cfg.cache_dir, split_path=cfg.split_path,
                      image_size=cfg.image_size, resize_size=cfg.resize_size, crop_scale=cfg.crop_scale,
                      hflip_p=cfg.hflip_p, rotation_deg=cfg.rotation_deg, batch_size=cfg.n_color_pairs,
                      num_workers=0)
    train_idx, val_idx = load_split(cfg.split_path)
    train, val = build_colorization_loaders(dcfg, seed=cfg.seed)

    _header("STEP 13 - Colorization pairs (L = input, ab = target), grayscale images left out")
    print(f"Grayscale rows left out: {dcfg.gray_rows} (EDA step 3)")
    print(f"Train: {len(train_idx)} -> {len(train.dataset)} images   Val: {len(val_idx)} -> {len(val.dataset)} images\n")
    rows = []
    for name, loader in [("val (fixed resize + center crop)", val), ("train (random crop / flip / rotation)", train)]:
        L, ab = next(iter(loader))
        print(f"{name}: L {tuple(L.shape)} in [{L.min():.2f}, {L.max():.2f}]   "
              f"ab {tuple(ab.shape)} in [{ab.min():.2f}, {ab.max():.2f}]")
        gray = [to_pil_image(lab_to_rgb(x, torch.zeros_like(y))) for x, y in zip(L, ab)]
        color = [to_pil_image(lab_to_rgb(x, y)) for x, y in zip(L, ab)]
        rows.append((f"{name.split()[0]}: input L", gray, ["question (model input)"] * len(gray)))
        rows.append((f"{name.split()[0]}: target", color, ["answer: L + real ab"] * len(color)))

    out = plot_image_rows(rows, "Step 13 - colorization pairs from real batches: the model sees the top row "
                                "and must produce the colors of the row below", Path(cfg.figures_dir) / "step13_color_pairs.png")
    _header("Files")
    print(f"  {out}")


STEPS = {
    1: step1_inspect,
    2: step2_class_distribution,
    3: step3_image_properties,
    4: step4_duplicates,
    5: step5_samples,
    6: step6_captions,
    7: step7_split,
    8: step8_normalization,
    9: step9_cleaning,
    10: step10_augmentation,
    11: step11_vocab,
    12: step12_lab,
    13: step13_color_pairs,
}
