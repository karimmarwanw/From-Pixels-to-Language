# Benchmark: our CUB-200-2011 models vs published and open-source results

Milestone 1 (classification) first; Milestone 2 (captioning and colorization) is at the end, in
[Milestone 2](#milestone-2-captioning-and-colorization).

Written 1 Nov 2026 (Karim). Every published number below was read from the source itself (table or
sentence given in the "Where" column), not from memory or a summary site. Venues and titles were
checked on 2 Nov 2026 against the publisher pages (CVF open access for ECCV, the BMVA archive for
BMVC) or, for CIN, the arXiv record ("AAAI 2020").

## Our results

Official CUB-200-2011 split: 5,994 train images (5,095 train + 899 val, our stratified split) and
5,794 test images. Each model was run on the test set once: the final ResNet50 on 1 Nov, the
scratch baseline on 2 Nov. Nothing was tuned or selected after either run.

| Model | Pretraining | Input | Training | Val top-1 | **Test top-1** | Test top-5 | Test macro F1 |
|---|---|---|---|---|---|---|---|
| ResNet50, stage 2 final (`grid-10`), W&B `ln4n82r0` | ImageNet-1k (torchvision `IMAGENET1K_V2`) | 224×224 | 10 epochs head only, then 20 epochs fine-tuning (AdamW) | 81.76% | **82.84%** | 95.34% | 82.73% |
| Scratch CNN (VGG-style, 4.8M params), W&B `snt7by8w` | none | 224×224 | 40 epochs | 43.38% | **44.77%** | 75.27% | 44.21% |

The scratch baseline was run on test (2 Nov) so that it is compared with the published from-scratch
results on the same split, as the project spec asks ("same split, same metrics", Section 5.11).
Both models score about 1 point higher on test than on val. That is within the noise of the
899-image val set (one standard error is about ±1.3 points at 82% and ±1.7 points at 44%).

## Published results

All rows use only the class labels for training (no bounding boxes, no part annotations).

| Source | Model | Pretraining | Input | Top-1 | Where |
|---|---|---|---|---|---|
| Gao et al., *Channel Interaction Networks for Fine-Grained Image Categorization*, AAAI 2020 ([arXiv:2003.05235](https://arxiv.org/abs/2003.05235)) | **ResNet-50, plain fine-tuning** | ImageNet | 448×448 | **84.9%** | Table 1 |
| same | ResNet-101, plain fine-tuning | ImageNet | 448×448 | 85.4% | Table 1 |
| same | VGG-19, plain fine-tuning | ImageNet | 448×448 | 80.2% | Table 1 |
| same | CIN (ResNet-50) | ImageNet | 448×448 | 87.5% | Table 2 |
| same | CIN (ResNet-101) | ImageNet | 448×448 | 88.1% | Table 2 |
| Yang et al., *Learning to Navigate for Fine-grained Classification* (NTS-Net), ECCV 2018, pp. 420–435 ([arXiv:1809.00287](https://arxiv.org/abs/1809.00287)) | **ResNet-50**, "implemented in" Li et al., ICCV 2017 | ImageNet | 448×448 | **84.5%** | Table 2 and Sec. 4.3 |
| same | NTS-Net (ResNet-50, K = 4) | ImageNet | 448×448 | 87.5% | Table 2 |
| same, citing Lin et al., ICCV 2015 | Bilinear-CNN (VGG) | ImageNet | (not stated in NTS-Net) | 84.1% | NTS-Net Table 2 (second-hand) |
| MMPretrain / MMClassification model zoo ([ResNet page](https://mmpretrain.readthedocs.io/en/mmcls-0.x/papers/resnet.html), open-source model `resnet50_8xb8_cub`) | ResNet-50 | **ImageNet-21k** ("mill") | 448×448 | 88.45% | "CUB-200-2011" table; split not stated on the page |
| Yu, Wang, Wu, *Mixup Without Hesitation*, 2021 ([arXiv:2101.04342](https://arxiv.org/abs/2101.04342)) | ResNet-18, fine-tuned, 150 / 300 epochs | ImageNet (PyTorch weights) | 224×224 crops | 76.35% / 77.08% | Table 7, "Baseline" rows |
| same | **ResNet-18 from scratch**, 175 / 350 epochs | none | 224×224 crops | **62.86% / 64.31%** | Table 7, "Baseline" rows |
| Branson, Van Horn, Perona, Belongie, *Improved Bird Species Recognition Using Pose Normalized Deep Convolutional Nets*, BMVC 2014 ([doi:10.5244/C.28.87](http://dx.doi.org/10.5244/C.28.87); the arXiv version, [1406.2952](https://arxiv.org/abs/1406.2952), is titled *Bird Species Categorization Using ...* and has the same passage and numbers) | CNN with ~60M parameters, whole image | ImageNet vs none | not stated | 57.0% vs **10.9%** | Sec. 5, "ImageNet pre-training is essential" |

On the split: the Mixup Without Hesitation paper states the official split (5,994 train / 5,794
test images). CIN and NTS-Net report on "CUB-200-2011", the standard benchmark, but the passages we
read do not restate the counts.

## How our results compare, and why

**Transfer model: 82.8% vs 84.5–84.9% for a plain ResNet-50 in the literature.** We are 1.7–2.1
points below the published plain ResNet-50 baselines. The likely reasons, largest first:

1. **Input resolution.** Every published ResNet-50 row uses 448×448 images: 4 times as many pixels
   as our 224×224. In fine-grained recognition the deciding details are small (eye ring, wing bars,
   beak shape, the streaks that separate a Waterthrush from an Ovenbird), and at 224 px they cover
   only a few pixels. We used 224 because it is our project default and it fits our compute:
   ~110 s per epoch on a laptop GPU, and ~4 times that at 448.
2. **Training length and recipe.** CIN trains for 100 epochs with SGD ("Implementation Details";
   the paper states this for its training in general). We train 10 epochs (head only) plus 20 epochs
   (everything), with hyperparameters tuned on val.
3. **Pretraining data.** The open-source MMPretrain model reaches 88.45% partly because it starts
   from ImageNet-21k, a much larger pretraining set with many more classes, instead of ImageNet-1k.
4. **Fewer training images.** We keep 899 of the 5,994 official training images for validation and
   train on the other 5,095 (85%). The published models are trained on the official training set; we
   did not retrain on train + val, so the size of this effect is not measured. With about 30 images
   per species, 15% fewer images probably costs a little accuracy.

**The +3 points of the specialized methods** (NTS-Net 87.5%, CIN 87.5–88.1%) come from extra
architecture built for fine-grained recognition: finding and zooming into informative regions
(NTS-Net), or modelling interactions between feature channels (CIN). Our model is a plain ResNet50
with a linear head, so the plain baselines are the fair comparison.

**Scratch model: 44.8% vs 62.9–64.3% for ResNet-18 from scratch (both on test).** The published from-scratch
ResNet-18 trains 4–9 times longer (175–350 epochs vs our 40). It also uses residual connections and
2.3 times as many parameters (about 11M vs 4.8M). Our training curves show that the scratch CNN's
val accuracy had levelled off by epoch 35, so a much longer schedule, more augmentation, or a residual
architecture would be needed to close the gap.

**Pretraining is the biggest single factor.** Pretraining adds +38 points for us (44.8% → 82.8% on
test; 43.4% → 81.8% on val), +13 points in the ResNet-18 experiments (64.3% → 77.1%), and +46 points in Branson et al.
(10.9% → 57.0%). With about 30 training images per species, a network trained from scratch cannot
learn general visual features and the fine distinctions between birds at the same time.

**A ceiling to keep in mind.** CIN notes that CUB-200-2011 has label noise of about 4.4% (they cite
Van Horn et al.), so no model can be measured as perfectly accurate on this test set.

## What would close the gap (not done, for the report's "future work")

- Fine-tune at 448×448 (about 4 times slower per epoch).
- Train stage 2 longer, using the tuning result that the backbone lr matters most.
- Start from a stronger backbone or larger pretraining (ImageNet-21k).

# Milestone 2: captioning and colorization

Written 15 Dec 2026 (Karim).

## Why open-source baselines instead of published numbers

On 15 Dec we searched for published results that match our setup exactly: CUB-200-2011 official test
split (5,794 images), Reed et al.'s 10 captions per image, BLEU-1..4 + ROUGE-L for captioning, and fully
automatic colorization scored by PSNR. We found none for either task (sources checked: Papers with Code,
papers citing Reed et al. 2016 and Hendricks et al. 2016, arXiv, ACL Anthology, theses and GitHub).
The closest papers use other splits, other caption sets or other inputs (see
[Published results, different setups](#published-results-different-setups-context-only) below).

So, as the spec allows ("open-source models or published results"), we ran two well-known open-source
models **as released** (no training or tuning on CUB) on **the same test images**, through **the same
metric code** as our models. Our own models were not run again: their test numbers are from the single
test run of 15 Dec (`docs/experiment_log.md`).

## Captioning: ours vs BLIP

Same 5,794 test images, same cleaned references (7–10 per image), same code
(`src/evaluation/caption_metrics.py`: nltk corpus BLEU without smoothing; ROUGE-L = LCS F-score
against the best reference, averaged over images). Beam search with 3 beams for both.

| Model | Trained on | BLEU-1 | BLEU-2 | BLEU-3 | **BLEU-4** | **ROUGE-L** | Different captions | Exact copies of a reference |
|---|---|---|---|---|---|---|---|---|
| **Ours**: frozen ResNet50 + LSTM with attention (`caption-AB-combo`, W&B `hvw1oiey`), beam 3 | CUB train captions (5,095 images) | 0.922 | 0.835 | 0.748 | **0.667** | **0.746** | 288 | 22.0% |
| Ours, greedy decoding | same | – | – | – | 0.515 | 0.619 | 1,456 | 3.1% |
| BLIP-base (`Salesforce/blip-image-captioning-base`), beam 3 | COCO captions (+ web image-text pretraining) | 0.432 | 0.255 | 0.149 | **0.075** | **0.330** | 1,449 | 0.0% |

BLIP: Li, Li, Xiong, Hoi, *BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language
Understanding and Generation*, ICML 2022. BLIP gets each whole image through its own processor
(384×384); ours gets the 224 center crop it was trained on. BLIP's captions are cleaned with the same
steps as the references (lowercase, punctuation, typo map) before scoring (`src/evaluation/oss_baselines.py`).

**Why BLIP scores so much lower.** It is a strong captioner, but it learned COCO's style: short, scene-level
sentences. Its most common test captions are "a small bird perched on a branch of a tree" (539 images)
and "a bird sitting on a branch" (323). The CUB references instead describe the bird's parts and colors
("this bird has a red crown and black wings"). So:

1. **Different words.** BLIP talks about the branch, the tree and the sky; the references talk about the
   crown, bill, wings and belly. Few 3- and 4-word phrases match, so BLEU-3/4 collapse.
2. **Brevity penalty.** BLIP's captions average 8.1 words; the references average 15.3. BLEU multiplies
   by a penalty for captions shorter than the references, which lowers every BLEU-n.
3. **No exact matches.** None of BLIP's captions is a copy of a reference; 22% of ours are.

**What the comparison shows.** Training the decoder on CUB's own captions is what makes our scores high:
the model learns the dataset's template ("this bird has wings that are ... and a ... belly"). That is also
the weakness: with beam search ours writes only 288 different sentences for 5,794 birds, while BLIP writes
1,449. BLEU and ROUGE-L reward matching the dataset's style, not describing each bird specifically.

## Colorization: ours vs Zhang et al.

Same 5,790 color test images (the 4 grayscale photos are left out for both), same 224×224 center crop,
same Lab conversion, same code (`src/evaluation/colorize.py`): PSNR and MAE on RGB in [0, 1] per image,
then averaged. The gray guess (ab = 0) is identical for both (22.57 dB), which confirms the inputs match.

| Model | Trained on | **PSNR** | MAE | Gray guess | **Gain over gray** | Images below gray |
|---|---|---|---|---|---|---|
| **Ours**: U-Net on the fine-tuned ResNet50 encoder, L1 loss on ab (`color-finetune`, W&B `z4ceoxw2`) | CUB train (the color images of our 5,095-image train split) | **24.38 dB** | 0.0446 | 22.57 dB | **+1.81 dB** | 23.7% |
| Zhang et al. ECCV16, released weights | ImageNet (1.3M photos) | **21.85 dB** | 0.0589 | 22.57 dB | **−0.72 dB** | 50.7% |

Zhang, Isola, Efros, *Colorful Image Colorization*, ECCV 2016 (code and weights:
github.com/richzhang/colorization, BSD 2-Clause). Its network is copied into `src/models/zhang_eccv16.py`;
with the released weights its output is identical to the authors' code (checked 15 Dec). It runs at
256×256 as in the authors' demo, and its ab is resized back to 224.

Ours beats Zhang's model on 75.6% of the test images.

**Why Zhang's model lands below the gray guess.** Its colors are plausible and in the right places (see
`outputs/figures/colorization/zhang-eccv16_test_grid.png`); the low score comes from how it is trained and
how PSNR scores:

1. **Vivid colors by design.** It predicts a distribution over 313 color bins and was trained with class
   rebalancing, which pushes it toward rare, saturated colors instead of the safe average. The paper's own
   Table 1 (10,000 ImageNet validation images; read 15 Dec 2026) shows the same trade-off: on plain per-pixel
   color accuracy (AuC, not rebalanced) the full rebalanced model scores 89.5%, about the same as predicting
   gray everywhere (89.1%) and below the same network trained without rebalancing (91.6%). In exchange,
   people mistook its colorizations for real photos more often in the authors' "colorization Turing test"
   (32.3% vs 25.2%). Our result on CUB, close to the gray guess on PSNR, is the same pattern.
2. **PSNR punishes a confident wrong color.** A bird painted bright red that is really yellow costs more
   squared error than leaving it gray. Zhang's per-image gain over gray ranges from −22.8 dB to +14.4 dB
   (median −0.09 dB): about half the images beat gray, and a long tail of confident mistakes pulls the mean down.
3. **Not trained on birds.** It learned colors from all of ImageNet. Ours learned CUB's birds and
   backgrounds, and its L1 loss favors safe, muted colors, which PSNR rewards.

**What the comparison shows.** For PSNR, a model trained on the target domain with a regression loss wins.
For how colorful and believable the results look to a person, Zhang's model may well be better; PSNR does
not measure that (the paper itself evaluates with a human "colorization Turing test").

## Published results, different setups (context only)

These are **not comparable** to our numbers (different split, caption set, training data or input),
so they are context, not a benchmark.

- **Choudhury et al., *The Curious Layperson: Fine-Grained Image Recognition Without Expert Labels*,
  IJCV 2023** ([open access](https://pmc.ncbi.nlm.nih.gov/articles/PMC10827940/)), Table 5: captioners on
  CUB-200-2011 with Reed et al.'s captions, trained on the official training images with 10% held out for
  validation. Table 5 columns (checked 15 Dec 2026): B-1, B-2, B-3, B-4, METEOR, ROUGE (ROUGE-L), CIDEr-D,
  all ×100:

  | Captioner (in Choudhury et al.) | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L |
  |---|---|---|---|---|---|
  | Show, Attend and Tell | 87.0 | 71.7 | 57.5 | 45.5 | 62.2 |
  | AoANet | 91.3 | 82.7 | 73.9 | 65.4 | 73.8 |
  | OFA | 92.4 | 81.8 | 71.4 | 62.3 | 72.9 |
  | BLIP-2 | 93.6 | 82.9 | 72.4 | 63.3 | 73.8 |
  | *Ours, for reference (test)* | *92.2* | *83.5* | *74.8* | *66.7* | *74.6* |

  **Why it is context only:** the paper does not say which images Table 5 is measured on (test or the 10%
  validation hold-out; the only captioning split it names is validation, for its Table 6), and its ROUGE-L
  and BLEU implementation may differ from ours (e.g. the COCO toolkit's ROUGE-L uses β = 1.2). Read with
  that caveat, our LSTM with attention lands at the level of AoANet and BLIP-2 and well above Show, Attend
  and Tell, the architecture closest to ours; possible reasons are our training choices (30 epochs, hidden
  size 1024, beam search) and the template-like CUB captions that beam search reproduces.
- **Chen et al., *Show, Adapt and Tell: Adversarial Training of Cross-domain Image Captioner*, ICCV 2017**,
  Table 1: CUB-200 with Reed et al.'s captions but on a different split (Hendricks et al. 2016, 4,000 training
  images) and a ResNet-101 encoder. Trained on CUB only: BLEU-4 0.421, ROUGE-L 0.596; pretrained on COCO
  and fine-tuned on CUB: BLEU-4 0.590, ROUGE-L 0.697.
- **Colorization:** we found no paper with fully automatic colorization scored on the CUB-200-2011 test set.
  Papers that use birds either use the older CUB-200 (2010), take user color hints (iColoriT), or use text
  as extra input, so we cite none of them as a benchmark.
