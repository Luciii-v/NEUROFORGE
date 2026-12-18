# NEUROFORGE: done vs pending (23 Nov 2026)

This checklist compares the four planning PDFs (Ultimate System Plan, Builders' Playbook, Hinglish Implementation Guide, Mutation Playbook, all dated 4 Nov 2026) and the architecture diagram against the code on `overhaul/honest-eval-and-ui` at `af7d3bc`.

> The PDFs are out of date. They quote the 4 Nov fruits run (74.19% proxy and ResNet-18 at 70.79%). Since then the evaluation was rebuilt, and the current numbers are the Oxford-IIIT Pet results below. The architecture HTML still shows the old Streamlit app, which has been replaced by the React + FastAPI studio.

## Current scoreboard (Oxford-IIIT Pet, 37 breeds, 1,109 test images, seed 42 / seed 7)

| Model | How it learns | Trainable params | Test accuracy |
| --- | --- | ---: | ---: |
| **NEUROFORGE pick (hybrid search)** | EfficientNet-B0 from ImageNet; recipe chosen by the search | 4,054,945 / 1,176,789 | **94.4% / 95.0%** |
| EfficientNet-B0 | ImageNet-pretrained, backbone frozen, head retrained, 224 px | 47,397 | 94.5% / 94.8% |
| ResNet-18 | same | 18,981 | 91.6% / 92.2% |
| MobileNet-V3 Small | same | 37,925 | 89.2% |
| ShuffleNet-V2 0.5× | same | 37,925 | 79.1% |
| NEUROFORGE pick (old scratch-only search) | from scratch, 4-layer CNN, 64 px | 220,453 | 49.9% |
| Manual 2-layer CNN | from scratch, 64 px | — | 10.1% |

Baselines retrained 29 Nov with the frozen-BatchNorm fix; the earlier 88.6% EfficientNet-B0 figure was depressed by that bug.

--- | --- | ---: | ---: |
| **NEUROFORGE pick (hybrid search, 23 Nov)** | EfficientNet-B0 from ImageNet, fine-tuned end to end; recipe chosen by the search | 4,054,945 | **94.4%** |
| ResNet-18 | ImageNet-pretrained, backbone frozen, head retrained, 224 px | 18,981 | 90.8% |
| EfficientNet-B0 | same | 47,397 | 88.6% |
| MobileNet-V3 Small | same | — | 85.5% |
| ShuffleNet-V2 0.5× | same | — | 74.9% |
| NEUROFORGE pick (old scratch-only search) | from scratch, 4-layer CNN, 64 px | 220,453 | 49.9% |
| Manual 2-layer CNN | from scratch, 64 px | — | 10.1% |

---

## Done

**Product and app**
- [x] React + Vite + Three.js studio served by FastAPI (Streamlit kept only as a legacy file)
- [x] Mount a dataset by local path, or upload/unmount/delete a ZIP; macOS junk (`__MACOSX`, `._*`) is ignored
- [x] ImageFolder, Roboflow CSV, ESC-50 and UrbanSound8K layouts are detected
- [x] Live search streamed over a WebSocket; generations, population and epochs can be set; a search can be stopped
- [x] Mutation loop page (`/?view=loop`): candidate stream, lineage, training, comparison, downloads
- [x] Live crucible: image inference, Grad-CAM heatmap, noise stress test, webcam
- [x] Audio prediction route (`/api/audio/predict`) plus audio playback and waveform in the crucible
- [x] Evidence panels: lineage tree, inspector, learning curve, confusion heatmap, Coliseum, DNA sequencer
- [x] Light/dark theme, intro sequence, reduced-motion fallbacks

**Search and training**
- [x] DynamicCNN with plain, residual and depthwise blocks
- [x] Mutation of layers (2–5), filters (16–128), kernels (3/5), activation, dropout, BatchNorm, pooling, block type, and input size (64/96/128)
- [x] Elitism, top-half parents, parent/child lineage, recorded mutation operations, duplicate-config cache
- [x] Fitness: accuracy, macro precision, macro F1, plus parameter and latency penalties
- [x] Final training: AdamW, cosine schedule, class-weighted loss, train-only augmentation, early stopping (patience 8)

**Evaluation (the "honest evaluation" overhaul)**
- [x] True 70/15/15 train/valid/test split, stratified, with a fixed seed, saved as `split_manifest.json`
- [x] Old two-way splits are detected and flagged as legacy
- [x] Candidates and checkpoints are chosen on validation; test is measured once
- [x] Immutable `runs/<run_id>/` bundles; the active model is only promoted after a bundle is written
- [x] Baselines trained under the same protocol: manual CNN, ResNet-18, MobileNet-V3, ShuffleNet-V2, EfficientNet-B0 (224 px, ImageNet normalisation)
- [x] Reproducible benchmark script (`scripts/run_benchmark.py`), crop-pest and Oxford-Pets results in the README
- [x] Oxford-Pets converter (`scripts/prepare_oxford_pets.py`)

**Engineering**
- [x] 51 automated tests (split, mutation, blocks, search/train/predict flow, path traversal, upload limits)
- [x] Hardening: upload caps, zip-bomb check, mount allow-list, inference off the event loop, `.venv` on Python 3.12

## Pending

**Accuracy (the main gap; see the analysis below)**
- [x] Pretrained backbones inside the search space (`hybrid` search, the default for images)
- [x] Fine-tuning as a gene: head only, head + last stage, or the whole network, with the backbone at a 10× lower learning rate
- [x] Stronger backbones available: ResNet-50, ConvNeXt-Tiny, EfficientNet-V2-S behind a "large backbones" switch (weights download once)
- [x] Training-recipe genes for pretrained candidates: learning rate, input resolution, TrivialAugment, label smoothing, head dropout
- [ ] Recipe genes still missing: weight decay, optimizer, mixup/cutmix
- [x] Multi-fidelity search: a promotion round re-trains the top 2 designs for twice the proxy budget before choosing
- [x] Size penalty made logarithmic so large accurate models can win
- [x] "Champion" label fixed: the lane is "NEUROFORGE pick" and the trophy goes to the most accurate model
- [x] Same-size showdown: a "Same size" filter (within 3× of the pick's weights), an equal-size callout, and pretrained/scratch tags on every lane
- [x] Oxford Pets with the hybrid search: 94.4% / 95.0% test over two seeds (was 49.9%); ties the frozen EfficientNet-B0 baseline (94.5% / 94.8%) once that baseline is trained with the BatchNorm fix
- [ ] Make the search beat its best baseline, not just match it: longer final training, ensembles, or recipe genes (weight decay, mixup)
- [ ] Repeat on fruits and crop pest to show it holds beyond one dataset (`--no-promote` keeps those runs out of the studio)
- [ ] Larger from-scratch search space: wider filters (256+), deeper networks, 160–224 px

**Scientific rigour**
- [ ] Matched random-search baseline (needed before claiming mutation beats random)
- [ ] Repeated seeds (at least 3) with mean ± spread; the benchmark only accepts one `--seed`
- [ ] Duplicate / near-duplicate and source-leakage audit across splits
- [ ] Ablations of the fitness weights and of mutation vs no mutation
- [ ] Per-class error gallery (misclassified examples); a confusion matrix exists, a gallery does not
- [ ] Confidence calibration and unknown-input (out-of-scope) rejection
- [ ] Classical baselines (Random Forest, SVM, logistic regression) on CNN embeddings

**Audio**
- [x] A real ESC-50 benchmark run: pick 55.5% vs manual CNN 49.8% test, seed 42 (see README)
- [ ] Official cross-validation fold aggregation (today: one fixed fold split)
- [ ] 4-second centre crop drops audio from 5-second ESC-50 clips
- [ ] Anti-aliased resampler (today: linear interpolation)
- [ ] The feature cache is keyed only by path, so an edited file can return stale features
- [ ] Separate image and audio bundles in the UI, so switching modality is not confusing

**Search mechanics (optional, design choices)**
- [ ] Crossover between parents
- [ ] Weight inheritance from parent to child

**Shipping**
- [ ] Run/model registry screen (the `/api/runs` endpoint exists, the UI does not use it)
- [ ] ONNX / Core ML export and quantisation, with device benchmarks
- [ ] Code-split the 1 MB frontend bundle
- [ ] CI that runs the tests on every push
- [ ] Login, per-user workspaces, persistent job state, Docker, deployment (needed only for a hosted product)
- [ ] Multimodal image + audio fusion (the plan says: only after both models are reliable)
- [ ] The "11 pm phone idea" feature: never named in any document, so it can't be built until it's defined

**Documentation**
- [ ] Refresh the four PDFs and the architecture diagram with the current protocol and Pets numbers

---

## Why the 49.9% model was called "Champion" (fixed)

The label doesn't mean it won the race. In `frontend/src/components/ModelColiseum.jsx:27` the `dynamic_cnn` lane is hard-coded with the name "NEUROFORGE Champion", the badge "CHAMPION" and the trophy icon. It means "the champion of the mutation search", the best of the ~40 from-scratch CNNs the search tried. It is not a comparison with the pretrained models. The footer of the same panel says this: "Winner: ResNet-18 at 90.8% (NEUROFORGE champion: 49.9%)". On the race view that reads as a contradiction, and an evaluator will spot it immediately.

**Fix:** call that lane "NEUROFORGE search winner (from scratch)", and give the trophy to whichever model has the best validation score. Once the search can choose pretrained backbones (below), NEUROFORGE's pick should be the model that earns the trophy.

## Why the accuracy is low

1. **The search can only build models from scratch.** It assembles 2–5 convolution layers with at most 128 filters and trains them from random weights on the 5,172 Pets training images. The baselines start with features learned from 1.2 million ImageNet photos. ResNet-18 trains just 18,981 parameters (its head) and reaches 90.8%; NEUROFORGE trains 220,453 and reaches 49.9%. The knowledge sits in the pretraining, which the search can never choose.
2. **Fine-grained task, small images.** Telling 37 cat and dog breeds apart depends on fur texture, ear shape and face detail. The winner sees 64×64 images; the baselines see 224×224.
3. **Overfitting.** At epoch 40 the winner scores 83.7% on training images but 51% on validation, so it memorises instead of generalising. That is expected for a from-scratch CNN on about 140 images per class.
4. **Small search and short training.** 40 candidates × 3 proxy epochs is a small budget. The final 40-epoch run hadn't stopped improving (best epoch = 40).
5. **The training recipe is never searched.** Learning rate, optimizer, augmentation and regularisation are fixed; the search only changes the network's shape.

Points 1 and 2 are the ceiling. Fixing 3–5 might take the from-scratch model to roughly 60–70% on Pets; it will not reach 90%.

## How to make NEUROFORGE give the top result on any dataset

The goal "best model for whatever dataset" means NEUROFORGE has to search over every way of building a model, including pretrained ones, and pick on validation:

1. **Add a model-family gene:** `scratch` (today's DynamicCNN) or a pretrained backbone (ResNet-18/50, EfficientNet-B0/V2-S, ConvNeXt-Tiny, MobileNet-V3).
2. **Add recipe genes:** how much of the backbone to unfreeze (head only, last block, all), learning rate, resolution (128–384), augmentation (TrivialAugment, mixup/cutmix), label smoothing, epochs.
3. **Multi-fidelity selection:** try many recipes cheaply, then train the top few for longer.
4. **Pick on validation, test once:** if ResNet-18 is in the search space, NEUROFORGE can't do worse than ResNet-18 on validation. Any gain is earned, not tuned against the test set.
5. **Optional ensemble** of the top 2–3 models, kept only if it beats the best single model on validation.
6. **Audio:** the same idea with a pretrained audio backbone (for example PANNs or AST) next to the from-scratch log-mel CNN.

Fine-tuned ImageNet backbones such as ConvNeXt-Tiny commonly land in the low-to-mid 90s on Oxford Pets; that needs measuring here before anyone claims it. The honest promise is: "NEUROFORGE returns the best model it found on validation, and that set of models includes every standard baseline." No system can guarantee the top score on every dataset.

What stays the same: the mutation tree, lineage and evidence remain NEUROFORGE's identity. Pretrained backbones become more branches in that tree.
