# NEUROFORGE

A local studio that evolves CNN architectures for image and audio classification, shows the full family tree of every design it tried, and reports scores you can defend.

```text
mount data → evolve designs (ranked on validation) → train the winner → test once → ship a bundle
```

## Quick start

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_studio.sh            # builds the React app if needed, serves http://127.0.0.1:8000
```

`run_studio.sh` uses `.venv` (or `$PYTHON` if set) and stops with an install hint if that interpreter is missing a dependency, instead of quietly switching to another Python. It also refuses to start if the port is taken. Use `NEUROFORGE_PORT=8010 ./run_studio.sh` to pick another port. For frontend development, run the server, then `cd frontend && npm run dev` (Vite proxies `/api` and `/ws`).

### Limits and exposure

The studio is a single-user local tool: it has no login and keeps the mounted dataset and running job in process memory. It listens on 127.0.0.1 only; don't put it on a public address as is.

| Limit | Value |
| --- | --- |
| Dataset folders you can mount | under `datasets/` or your home directory, not inside hidden folders. Set `NEUROFORGE_DATASET_ROOTS` (`:`-separated) to narrow it. |
| Dataset ZIP upload | 2 GB compressed, 8 GB / 250,000 entries uncompressed |
| Image or WAV sent for prediction | 25 MB |

## Evaluation protocol

Every number in the studio names its split. The rules come from `docs/neuroforge-ultimate-plan`, section 08:

| Split | Used for |
| --- | --- |
| train (70%) | weight updates |
| valid (15%) | ranking search candidates, choosing the training checkpoint, early stopping |
| test (15%) | measured **once**, on the locked checkpoint |

ImageFolder data is split by class (stratified) with a fixed seed. Roboflow exports keep their own train/valid/test folders. ESC-50 uses folds 1–3 / 4 / 5 and UrbanSound8K uses 1–8 / 9 / 10. Checkpoints trained before this protocol (schema v1) are flagged in the UI as legacy, because their test split was also used to pick them.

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
- **Pretrained backbones win by a wide margin.** (These baselines were trained before the frozen-BatchNorm fix described under Oxford-IIIT Pet below, so they are, if anything, understated.) Earlier runs fed them 64px images with the wrong normalisation, which is why they once scored around 60%.
- **The test split has 44 images**, so one image moves accuracy by 2.3 points. Small gaps between models are noise.
- The previous crop-pest figure (37.7%) came from a checkpoint chosen on its own test split, so it was optimistic. The earlier fruits result (about 85%) was not affected: that Roboflow export ships separate valid and test folders.

Next steps for the search itself are in the roadmap below: a larger dataset (Oxford-IIIT Pet, ESC-50), repeated seeds, and a matched random-search baseline.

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

## What the search explores

Two model families compete in one population (the default `hybrid` search space; `scratch` keeps only the first family):

| Family | Genes the search mutates |
| --- | --- |
| **From scratch** (DynamicCNN, random init) | 2–5 conv blocks; filters 16/32/64/128; kernels 3/5; plain, residual or depthwise blocks; ReLU/GELU/SiLU; BatchNorm, pooling, dropout 0–0.4; input 64/96/128 px |
| **Pretrained backbone** (ImageNet weights, new head) | backbone ResNet-18 / EfficientNet-B0 / MobileNet-V3 Small (plus ResNet-50 / ConvNeXt-Tiny / EfficientNet-V2-S with `--large-backbones`); fine-tune the head only, head + last stage, or everything; learning rate 3e-4 / 1e-3 / 3e-3 (backbone at ×0.1); input 160/192/224 px; standard or TrivialAugment; label smoothing 0 / 0.1; head dropout |

On audio data both families compete too. Scratch CNNs read the 64-band log-mel spectrogram directly (their final pool keeps 8 frequency rows so they can tell pitches apart); pretrained backbones read it as a picture, resized to their input size and copied into three channels.

Generation 1 holds the scratch seed design, one seed per backbone and mutations of both. Each later generation keeps its elite and breeds mutated children from the top half. A child can also switch family (scratch → pretrained 10%, pretrained → scratch 5%), recorded in its lineage. Frozen BatchNorm layers keep their ImageNet statistics during training.

**Search until a target.** `--generations` (or *Max generations* in the studio) is a cap. With a target (`--target-accuracy 90`, on by default at 90% in the studio's Search step) the search stops after the first generation whose best design reaches that **validation** accuracy; with `--time-budget MIN` it stops after the generation that runs past the budget. The summary records `stop_reason` (`target_reached`, `generation_cap`, `time_budget`, `stopped_by_user`). Proxy scores come from short training, so a design that reaches the target in the search usually lands higher after final training; the target is a stopping rule, not a promise about test accuracy.

After the last generation a **promotion round** re-trains the best two distinct designs for twice the proxy budget and picks the winner from those longer runs, so a design that only starts fast cannot win on a 2-epoch sprint.

Fitness on validation is `0.45·acc + 0.25·precision + 0.30·F1 − max(0, log10(params) − 5) − 100·latency`. The size penalty is logarithmic: one point per 10× growth above 100k weights. The old linear `params/1e6` cost a 25M-weight backbone 25 points and made pretrained models unselectable. Children inherit a blueprint, never weights.

Because every standard baseline backbone is inside the search space, NEUROFORGE's pick can't score below that baseline on **validation**. Test is still measured once, after the choice, so it can land a little above or below.

## Artifacts

```text
runs/<run_id>/
  search_history.json      every candidate: parent, mutations, config, validation metrics, score
  search_summary.json      budget, objective, winner, manual-baseline comparison
  split_manifest.json      exact train/valid/test membership
  model-<kind>-<time>/     immutable training bundle
    config.json  weights.pth  labels.json  preprocessing.json
    split_manifest.json  metrics.json  lineage.json  README.md
```

A search never touches the active model. A training run writes its bundle first and only then promotes it to `best_model_weights.pth` / `best_model_metadata.json` / `best_model_config.json`, which the API serves.

## Model cards (Ship)

The Ship page shows one card per dataset NEUROFORGE has trained on (`GET /api/neuroforge-models`):

- **Which model:** NEUROFORGE's best bundle on that dataset, chosen on validation F1. A bundle is NEUROFORGE's when it came out of a search (non-empty `lineage.json`); fixed-config manual-CNN bundles and transfer bundles are the baselines.
- **Rank:** its place by sealed test accuracy among the latest run of every baseline type on the same dataset and test split (the numbers the Compare page shows). A gap smaller than 1.96 standard errors of the two scores is a tie. Letters: **S** best or tied with the best, **A** within 5 points of the leader, **B** within 15, **C** within 30, **D** further. No baselines means *unranked*.
- **Efficient:** no model on that dataset is both meaningfully more accurate and no larger, or as accurate and strictly smaller.
- **Trained on:** the dataset folder, size and split, with *Use this dataset* (mounts it) and *Download model* (that card's own bundle, `GET /api/download/model-bundle?bundle_id=…`).
- **When a baseline wins,** the card says so and offers that baseline's bundle, so the user still leaves with the best model for their data.
- **Names** (NEURO-AXIOM, …) are derived from the bundle id: stable across reloads and unique among the cards.

## Repository map

| Path | Purpose |
| --- | --- |
| `server.py` | FastAPI: dataset intake, search WebSocket (with stop), training jobs, comparison, inference + Grad-CAM, downloads. Binds to localhost. |
| `architect.py` | Mutation search, run bundles, lineage, promotion. |
| `neuroforge_core.py` | DynamicCNN (plain / residual / depthwise), dataset adapters, splits, training, metrics, transfer baselines. |
| `audio_pipeline.py` | WAV decoding, log-mel features, ESC-50 / UrbanSound8K fold handling. |
| `frontend/` | React studio: editorial home (3D specimen, trajectory, lineage tree + inspector, learning curve, confusion heatmap, Coliseum, live crucible with Grad-CAM, DNA sequencer) and the mutation loop workbench (`/?view=loop`). New evidence panels live in `frontend/src/evidence/`. |
| `scripts/run_benchmark.py` | Reproducible search → train → baselines benchmark. |
| `tests/` | `python -m pytest tests -q` (`pip install -r requirements-dev.txt`). |
| `app.py` | Legacy Streamlit UI, no longer maintained. |
| `docs/` | Playbooks, system plan, presentation handoff, design archive. |

## Roadmap

1. ~~Larger image benchmark (Oxford-IIIT Pet)~~ and ESC-50 done above; ~~pretrained audio backbones~~ done (spectrogram adapter, in the search and as baselines). Next: longer final training for the Pets winner.
2. ~~Repeated seeds~~ done for ESC-50 (seeds 42 and 7, above); still to do for the other datasets, plus a matched random-search baseline to test whether parent-guided mutation helps.
3. Grouped splits / near-duplicate audit for datasets with multiple crops of one source image.
4. ~~Search over pretrained backbones and their fine-tuning recipe~~ done (hybrid search space, see above). Next: ensembles of the top designs, kept only if they beat the best single model on validation.
5. ONNX / Core ML export with measured on-device latency.
6. ~~Search until a target score~~ done (`--target-accuracy`, `--time-budget`).
