<div align="center">

<a href="docs/media/neuroforge-film.mp4"><img src="docs/media/opening.webp" width="100%" alt="The NEUROFORGE film: a dataset is mounted, networks evolve over eight generations, the winner trains from random weights and scores 90.7% on unseen photos. Click to watch with sound."></a>

# NEUROFORGE

**Bring a dataset. It breeds neural networks, keeps the strongest, and hands you the winner with a test score you can defend.**

![Python 3.12](https://img.shields.io/badge/Python-3.12-d4ff3a?style=flat-square&labelColor=0b0d14)
![PyTorch 2.14](https://img.shields.io/badge/PyTorch-2.14-ff7a59?style=flat-square&labelColor=0b0d14)
![FastAPI](https://img.shields.io/badge/FastAPI-server-3fe0d0?style=flat-square&labelColor=0b0d14)
![React and Three.js](https://img.shields.io/badge/React_+_Three.js-studio-a5b4ff?style=flat-square&labelColor=0b0d14)
![Runs locally](https://img.shields.io/badge/runs-100%25_locally-f3f4fb?style=flat-square&labelColor=0b0d14)

[**▶ Watch with sound** (1:45)](docs/media/neuroforge-film.mp4) · [Quick start](#quick-start) · [How it works](#one-run-start-to-finish) · [Scoreboard](#the-scoreboard) · [Full benchmarks](docs/BENCHMARKS.md)

</div>

NEUROFORGE is a studio that runs on your own machine and searches for the best image or audio classifier for your data. It trains a population of designs, mutates the strong ones, and records the full family tree. Then it trains the winner properly and compares it with five established baselines.

## Quick start

```bash
git clone https://github.com/Luciii-v/NEUROFORGE.git && cd NEUROFORGE
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_studio.sh            # serves the studio at http://127.0.0.1:8000
```

On a Mac, you can double-click `Start_NeuroForge.command` after installing. Training uses Apple Silicon (MPS) or CUDA when available, and the CPU otherwise.

<details>
<summary><b>Ports, frontend development and limits</b></summary>

<br>

`run_studio.sh` uses `.venv` (or `$PYTHON` if set), builds the React app if needed, and stops with an install hint if a dependency is missing. It refuses to start if the port is taken; use `NEUROFORGE_PORT=8010 ./run_studio.sh` to pick another. For frontend work, run the server, then `cd frontend && npm run dev` (Vite proxies `/api` and `/ws`).

The studio is a single-user local tool: it has no login and keeps the mounted dataset and running job in process memory. It listens on 127.0.0.1 only; don't put it on a public address as is.

| Limit | Value |
| --- | --- |
| Dataset folders you can mount | under `datasets/` or your home directory, not inside hidden folders. Set `NEUROFORGE_DATASET_ROOTS` (`:`-separated) to narrow it. |
| Dataset ZIP upload | 2 GB compressed, 8 GB / 250,000 entries uncompressed |
| Image or WAV sent for prediction | 25 MB |

</details>

## One run, start to finish

The clips below replay a real run on [Intel Scenes](docs/BENCHMARKS.md#results-intel-scenes). This search was scratch-only: no pretrained weights allowed.

### 01 · Mount

<img src="docs/media/01-mount.webp" width="100%" alt="17,034 photos of six scenes load in, then split into 11,922 training, 2,556 validation and 2,556 test photos.">

Point it at a folder of images or audio clips. The data splits three ways, and each part has one job:

| Split | Share | Its only job |
| --- | ---: | --- |
| **Train** | 70% | Update weights |
| **Validation** | 15% | Rank designs, choose the checkpoint, stop early |
| **Test** | 15% | Score a model once its checkpoint is locked |

Image folders are split by class with a fixed seed. Roboflow exports, ESC-50 and UrbanSound8K keep their official splits or folds.

### 02 · Evolve

<img src="docs/media/02-evolve.webp" width="100%" alt="A scatter of 67 trained networks grows over eight generations while the best validation accuracy rises from 71.2% to 82.9%.">

Every dot is a network that was trained and scored. The best survive, their children mutate, and a final promotion round retrains the finalists for longer so a fast starter can't win on a sprint. This search took 79 minutes on an Apple M5.

Every design keeps its ancestry. This is the winner's:

```text
G01-C07   3 layers · [32, 64, 32] · plain             38,310 weights   68.7%
   │
   │      + a fourth layer
   │      + filters[0]  32 → 64
   │      + filters[2]  32 → 64
   │      + block       plain → residual
   ▼
G02-C02   4 layers · [64, 64, 64, 32] · residual     266,918 weights   78.8%
   │
   │      promoted: 3 → 6 training epochs
   ▼
G09-C02   same design, trained longer                266,918 weights   82.9%   ♛
```

<sub>Validation accuracy after short search training.</sub>

### 03 · Train

<img src="docs/media/03-train.webp" width="100%" alt="Training and validation accuracy climb over 40 epochs, reaching 90.3% validation accuracy.">

The winning blueprint starts again from random weights and trains in full. Children inherit designs, never weights, and validation alone decides which checkpoint to keep.

### 04 · Prove

<img src="docs/media/04-prove.webp" width="100%" alt="Test accuracy counts up to 90.7%, beside EfficientNet-B0 at 92.0% and a hand-designed CNN at 71.6%.">

**90.7% on 2,556 unseen photos, from a 267K-weight network designed and trained from scratch.** That is within the noise margin of EfficientNet-B0, which is 15× larger and pretrained on ImageNet, and 19 points above a small hand-designed CNN.

The clip doesn't show the best baseline: MobileNet-V3 scored 92.3%, a 1.6-point lead. The same design was also trained twice more with other settings and scored 89.5% and 90.9%. The [benchmark notes](docs/BENCHMARKS.md#results-intel-scenes) cover all of it.

## The scoreboard

<img src="docs/media/scoreboard.svg" width="100%" alt="Test accuracy on four datasets. Intel Scenes: NEUROFORGE 90.7, best baseline 92.3. Oxford-IIIT Pet: 94.4 against 94.5, a tie. ESC-50: 67.2 against 58.5, a win. Crop pest: 34.1 against 93.2, a loss.">

- **Where it wins:** on ESC-50 audio it beat all five baselines on both seeds, averaging 66.5% against 58.2% for the best of them. The gain came from the fine-tuning recipe it found for ResNet-18.
- **Where it ties:** on Oxford-IIIT Pet it found the strongest backbone, EfficientNet-B0, on its own and matched it over two seeds (94.7% each).
- **Where it loses:** on crop pest, 207 training photos are too few to learn from scratch. Pretrained models win by a wide margin.

Intel Scenes and crop pest have one seed each. [Full tables, reproduction commands and corrections →](docs/BENCHMARKS.md)

## The studio

<img src="docs/media/05-studio.webp" width="100%" alt="The studio: setting a search budget, reading learning curves and confusion heatmaps, and browsing ranked model cards.">

| Where | What you do there |
| --- | --- |
| **Mutation loop** | Set a target accuracy or a budget, then watch generations arrive live |
| **Lineage tree** | Open any design to see its parent, mutations and scores |
| **Evidence** | Learning curves, a confusion heatmap and the split behind every number |
| **Live crucible** | Test an image, a webcam frame or a sound; see where the model looked with Grad-CAM |
| **Coliseum** | Compare the winner with every baseline on accuracy, size and speed |
| **Ship** | One ranked model card per dataset, with a download and the code to load it. If a baseline is better, the card says so and offers that model instead |

## Under the hood

```mermaid
flowchart LR
    D[Your dataset] --> S[Split<br/>70 / 15 / 15]
    S --> P[Population<br/>scratch CNNs + pretrained backbones]
    P --> T[Short training]
    T --> R[Rank on validation]
    R -- mutate the best --> P
    R -- finalists --> F[Promotion round]
    F --> W[Full training<br/>of the winner]
    W --> X[Score on test]
    X --> C[Compare with<br/>5 baselines]
    C --> M[Model card<br/>+ bundle]
```

<details>
<summary><b>What the search explores:</b> two model families, their genes and the fitness function</summary>

<br>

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

The default hybrid search includes three of the four pretrained baselines' backbones (all but ShuffleNet-V2), so it can pick the strongest of them when that beats designing from scratch. It isn't guaranteed to beat a baseline: candidates are ranked after short training, and test is scored only after the choice.

</details>

<details>
<summary><b>What a run leaves behind:</b> files and bundles</summary>

<br>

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

</details>

<details>
<summary><b>How model cards are ranked</b></summary>

<br>

The Ship page shows one card per dataset NEUROFORGE has trained on (`GET /api/neuroforge-models`):

- **Which model:** NEUROFORGE's best bundle on that dataset, chosen on validation F1. A bundle is NEUROFORGE's when it came out of a search (non-empty `lineage.json`); fixed-config manual-CNN bundles and transfer bundles are the baselines.
- **Rank:** its place by sealed test accuracy among the latest run of every baseline type on the same dataset and test split (the numbers the Compare page shows). A gap smaller than 1.96 standard errors of the two scores is a tie. Letters: **S** best or tied with the best, **A** within 5 points of the leader, **B** within 15, **C** within 30, **D** further. No baselines means *unranked*.
- **Efficient:** no model on that dataset is both meaningfully more accurate and no larger, or as accurate and strictly smaller.
- **Trained on:** the dataset folder, size and split, with *Use this dataset* (mounts it) and *Download model* (that card's own bundle, `GET /api/download/model-bundle?bundle_id=…`).
- **When a baseline wins,** the card says so and offers that baseline's bundle, so the user still leaves with the best model for their data.
- **Names** (NEURO-AXIOM, …) are derived from the bundle id: stable across reloads and unique among the cards.

</details>

### Repository map

| Path | Purpose |
| --- | --- |
| `server.py` | FastAPI: dataset intake, live search, training jobs, comparison, inference with Grad-CAM, downloads |
| `architect.py` | Mutation search, run bundles, lineage, promotion |
| `neuroforge_core.py` | DynamicCNN, dataset adapters, splits, training, metrics, transfer baselines |
| `audio_pipeline.py` | WAV decoding, log-mel features, ESC-50 and UrbanSound8K folds |
| `frontend/` | React and Three.js studio |
| `scripts/` | Reproducible benchmark runner and dataset preparation |
| `tests/` | `pip install -r requirements-dev.txt && python -m pytest tests -q` |
| `docs/` | Benchmarks, playbooks and the system plan |
| `app.py` | The original Streamlit UI, no longer maintained |

## Next on the anvil

- [ ] A matched random-search baseline, to test whether guided mutation really helps
- [ ] Repeated seeds for Intel Scenes and crop pest
- [ ] Backbones pretrained on audio
- [ ] Ensembles of the top designs, kept only if they beat the best single model on validation
- [ ] Grouped splits and a near-duplicate audit
- [ ] ONNX and Core ML export with measured on-device latency

---

<div align="center">

**Built by Vivaan Veer Mahatha**<br>
<sub>Bennett University</sub>

*Models are forged, not found.*

</div>
