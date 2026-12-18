# Benchmarks

Full tables, commands and caveats behind the [README](../README.md) scoreboard. Every result follows the same protocol: train on one split, choose on validation, score on test after the checkpoint is locked. Macro F1 and accuracy are percentages. "Noise margin" means 1.96 standard errors of the difference between two scores.

| Dataset | Outcome | Seeds |
| --- | --- | --- |
| [Intel Scenes](#results-intel-scenes) | 1.6 points behind the best baseline, with a 267K-weight network trained from scratch | 42 |
| [Oxford-IIIT Pet](#results-oxford-iiit-pet) | Tied with the best baseline | 42, 7 |
| [ESC-50](#results-esc-50-audio) | Beats every baseline on both seeds | 42, 7 |
| [Crop pest](#results-crop-pest-dataset) | Loses to every pretrained baseline | 42 |

## Results: Intel Scenes

Six kinds of scene (buildings, forest, glacier, mountain, sea, street), 17,034 photos split 70/15/15 (11,922 / 2,556 / 2,556). Chance is about 17%; one test photo moves accuracy by 0.04 points. One seed (42). This is the run shown in the film. The search was **scratch-only**, so no pretrained weights were available to it. Prepare and reproduce with:

```bash
python scripts/prepare_intel_scenes.py datasets/intel datasets/intel-scenes
python scripts/run_benchmark.py datasets/intel-scenes --search-space scratch --generations 8 --population 8 \
  --proxy-epochs 3 --promote-top-k 3 --epochs 40 --baseline-epochs 15 --seed 42 \
  --baselines manual_cnn efficientnet_b0 resnet18 mobilenet_v3 shufflenet_v2
```

| Model | Starts from | Weights | Valid accuracy | Test accuracy | Test macro F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| MobileNet-V3 Small (frozen backbone) | ImageNet | 1,524,006 | 91.3 | **92.3** | **92.5** |
| EfficientNet-B0 (frozen backbone) | ImageNet | 4,015,234 | 93.3 | 92.0 | 92.1 |
| ResNet-18 (frozen backbone) | ImageNet | 11,179,590 | 92.3 | 92.0 | 92.1 |
| **NEUROFORGE** (4-layer residual CNN) | random | **266,918** | 90.3 | 90.7 | 90.8 |
| ShuffleNet-V2 0.5× (frozen backbone) | ImageNet | 347,942 | 89.7 | 89.8 | 89.9 |
| Manual 2-layer CNN | random | 19,974 | 71.8 | 71.6 | 71.5 |

The search took 79 minutes on an Apple M5: 67 evaluations, 61 of them unique (the rest reused a cached score).

What this shows:

- **A small network designed from scratch gets close to pretrained ones.** The 95% noise margin on a gap here is about ±1.5 points. NEUROFORGE is inside it against EfficientNet-B0, ResNet-18 and ShuffleNet-V2, with 267K weights.
- **It does not win.** MobileNet-V3 leads by 1.6 points, just outside that margin.
- **The search matters.** It beats the hand-designed CNN by 19 points. That CNN is also 13× smaller, so part of the gap is size.
- **The final design appeared early.** It was bred in generation 2. One generation-8 design scored higher at 3 epochs, but the 6-epoch promotion round put the generation-2 design back on top.

**The test split was scored three times for this design.** The table reports the planned 40-epoch benchmark run. Two follow-up trainings of the same architecture were also scored on test: up to 100 epochs (stopped at 43) gave 89.5%, and 80 epochs at 128 px with stronger augmentation gave 90.9%. Each run chose its checkpoint on validation, and the three results bracket the reported 90.7%.

## Results: Oxford-IIIT Pet

37 cat and dog breeds, 7,390 images split 70/15/15 (5,172 / 1,109 / 1,109). Chance is 2.7%; one test image moves accuracy by 0.09 points. Two seeds, each with its own split. Prepare and reproduce with:

```bash
python scripts/prepare_oxford_pets.py images.tar.gz datasets/oxford-pets   # from robots.ox.ac.uk/~vgg/data/pets
python scripts/run_benchmark.py datasets/oxford-pets --search-space hybrid --generations 4 --population 8 \
  --proxy-epochs 2 --promote-top-k 2 --epochs 15 --baseline-epochs 25 --seed 42 \
  --baselines manual_cnn efficientnet_b0 resnet18 mobilenet_v3 shufflenet_v2
```

Test accuracy (test macro F1 is within 0.4 points of it for every row):

| Model | Starts from | Weights | Seed 42 | Seed 7 |
| --- | --- | ---: | ---: | ---: |
| **NEUROFORGE, hybrid search** | ImageNet | 4,054,945 | **94.4** | **95.0** |
| EfficientNet-B0 (frozen backbone, head retrained) | ImageNet | 4,054,945 | **94.5** | 94.8 |
| ResNet-18 (frozen backbone) | ImageNet | 11,195,493 | 91.6 | 92.2 |
| MobileNet-V3 Small (frozen backbone) | ImageNet | 1,555,781 | 89.2 | — |
| ShuffleNet-V2 0.5× (frozen backbone) | ImageNet | 379,717 | 79.1 | — |
| NEUROFORGE, scratch-only search (4-layer GELU CNN, 64 px) | random | 220,453 | 49.9 | — |
| Manual 2-layer CNN | random | 21,989 | 10.1 | 10.1 |

Both searches picked EfficientNet-B0 from ImageNet: fine-tuned end to end at lr 3e-3 with seed 42, last stage + head at lr 1e-3 with seed 7, both at 224 px with label smoothing 0.1. Each search took about 45–65 minutes on an Apple M5.

What this shows:

- **The search matches the best standard baseline; it doesn't beat it.** Across two seeds NEUROFORGE averages 94.7% and the frozen EfficientNet-B0 baseline 94.65%. The gaps (−0.1 and +0.2 points) are one or two test images, so this is a tie.
- **It finds that model on its own.** From a mixed population of scratch CNNs and three pretrained backbones it converged on the strongest one both times, and beat ResNet-18 (2.8× larger) by 2.8 points on average.
- **Validation was a reliable guide.** Validation and test agreed within 1.2 points for NEUROFORGE's model on both seeds.
- **Pretraining is what matters on this data.** The scratch-only pick (220k weights) reached 49.9%; ShuffleNet-V2 with only 380k weights but ImageNet features reached 79.1%. At a 2-epoch proxy, scratch candidates scored about 6% against 87–94% for pretrained ones.

**Correction (30 Nov 2026).** An earlier version of this section claimed the pick beat the equal-size EfficientNet-B0 baseline by 5.8 points (94.4% vs 88.6%). Those baselines were trained before commit `f0ca56f`, which stopped frozen backbones from updating their BatchNorm statistics during training. That bug handicapped every frozen baseline. Retrained with the fix on the same seed, split and settings, EfficientNet-B0 scores 94.5%, and the other baselines rose by 0.8–4.2 points. The old bundles are kept under `runs/20261117T18*`.

## Results: ESC-50 (audio)

50 environmental sound classes, 2,000 five-second clips, official folds 1–3 / 4 / 5 (1,200 / 400 / 400). Chance is 2%; one test clip moves accuracy by 0.25 points. Log-mel spectrograms (64 bands). The folds are fixed, so the two seeds share one test set and differ in initialisation, data order and the search itself. Reproduce with:

```bash
python scripts/run_benchmark.py datasets/esc50 --generations 8 --population 8 --proxy-epochs 5 \
  --promote-top-k 2 --epochs 60 --baseline-epochs 60 --seed 42 --no-promote --target-accuracy 90 \
  --baselines manual_cnn efficientnet_b0 resnet18 mobilenet_v3 shufflenet_v2
```

Hybrid search (pretrained ImageNet backbones read the spectrogram as an image, scratch CNNs read it directly), two seeds:

| Model | Start | Weights | Test acc, seed 42 | Test acc, seed 7 | **Mean test acc** | Mean test macro F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **NEUROFORGE** (ResNet-18, fully fine-tuned, lr 3e-3) | ImageNet | 11,202,162 | **67.2** | **65.8** | **66.5** | **64.7** |
| MobileNet-V3 Small (frozen backbone, new head) | ImageNet | 1,569,106 | 58.5 | 57.8 | 58.2 | 56.9 |
| EfficientNet-B0 (frozen backbone, new head) | ImageNet | 4,071,598 | 56.5 | 57.0 | 56.8 | 54.9 |
| ResNet-18 (frozen backbone, new head) | ImageNet | 11,202,162 | 56.2 | 55.8 | 56.0 | 54.6 |
| Manual 2-layer CNN | scratch | 44,658 | 49.8 | 52.2 | 51.0 | 48.4 |
| ShuffleNet-V2 0.5× (frozen backbone, new head) | ImageNet | 393,042 | 44.0 | 42.8 | 43.4 | 39.7 |

Both searches ran all 8 generations: the best validation accuracy was 76.8% (seed 42) and 75.5% (seed 7), short of the 90% target. Each seed took 38–43 minutes on an Apple M5 for search, final training and five baselines.

What this shows:

- **NEUROFORGE beats every baseline here, on both seeds.** It leads the best baseline (MobileNet-V3) by 8.7 and 8.0 points. With 400 test clips the 95% noise margin on such a gap is about ±6.7 points, so each seed's lead is outside the noise on its own.
- **The gain is the training recipe, not a bigger network.** Both searches picked ResNet-18 and chose to fine-tune all of it (192 px and 224 px, lr 3e-3). The ResNet-18 baseline is the same network with the same weights but a frozen backbone; the search's recipe is worth about 10 points over it.
- **Pretrained audio backbones were the big step.** The earlier scratch-only search (seed 42, same budget style) reached 55.5% test with a 491k-weight residual CNN, within noise of the manual CNN. Letting ImageNet backbones read spectrograms added about 11 points.
- **Validation still overstates test.** Every model loses roughly 5–10 points from fold 4 to fold 5; folds differ in recording sources.
- **It is not state of the art.** Pretrained audio models (trained on AudioSet) exceed 90% on ESC-50. These are ImageNet backbones on a 4-second centre crop of each clip, compared on one test fold.
- Running the first ESC-50 benchmark exposed a crash: on Apple GPUs, designs with four or five pooling layers shrank the 64 mel rows below the classifier's 8 frequency bins. Fixed in `42b9e54`, with a regression test.

## Results: crop pest dataset

5 classes, 295 images (207 / 44 / 44), seed 42. Search: 5 generations × 8 designs × 3 proxy epochs. Every model was trained with the same protocol. Reproduce with:

```bash
python scripts/run_benchmark.py "datasets/crop pest dataset" --epochs 40 --baseline-epochs 25 \
  --baselines manual_cnn efficientnet_b0 resnet18 mobilenet_v3 shufflenet_v2
```

| Model | Valid F1 | Test accuracy | Test macro F1 |
| --- | ---: | ---: | ---: |
| NEUROFORGE winner (3-layer residual CNN, from scratch) | 36.0 | 34.1 | 28.7 |
| Manual 2-layer CNN (from scratch) | 28.7 | 34.1 | 28.9 |
| ResNet-18 (ImageNet-pretrained, frozen, 224px) | 92.9 | **93.2** | **93.8** |
| EfficientNet-B0 (pretrained) | 91.2 | 88.6 | 91.3 |
| MobileNet-V3 Small (pretrained) | 91.0 | 86.4 | 83.0 |
| ShuffleNet-V2 0.5× (pretrained) | 80.2 | 75.0 | 79.1 |

What this shows:

- **The search finds better designs on validation** (41.6% vs 9.3% proxy F1 for the manual CNN), but with 207 training images that advantage doesn't carry over to the test split. Networks trained from scratch can't learn general visual features from this little data.
- **Pretrained backbones win by a wide margin.** (These baselines were trained before the frozen-BatchNorm fix described under Oxford-IIIT Pet above, so they are, if anything, understated.) Earlier runs fed them 64px images with the wrong normalisation, which is why they once scored around 60%.
- **The test split has 44 images**, so one image moves accuracy by 2.3 points. Small gaps between models are noise.
- The previous crop-pest figure (37.7%) came from a checkpoint chosen on its own test split, so it was optimistic. The earlier fruits result (about 85%) was not affected: that Roboflow export ships separate valid and test folders.
