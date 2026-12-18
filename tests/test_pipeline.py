"""Fast regression tests for the evaluation contract and the API.

Everything runs on a tiny synthetic ImageFolder dataset inside a temp dir and
never touches the real checkpoints, runs or datasets in the project folder.

    python -m pytest tests -q
"""

import json
import random
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import architect  # noqa: E402
import neuroforge_core  # noqa: E402

CLASSES = ("alpha", "beta", "gamma")


@pytest.fixture(autouse=True)
def no_weight_downloads(monkeypatch):
    """Build pretrained backbones with random weights so tests never hit the network."""
    original = neuroforge_core._build_pretrained_candidate
    monkeypatch.setattr(neuroforge_core, "_build_pretrained_candidate", lambda config, num_classes, pretrained=True: original(config, num_classes, pretrained=False))


@pytest.fixture(scope="session")
def tiny_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("data") / "tiny"
    rng = random.Random(0)
    for class_index, name in enumerate(CLASSES):
        folder = root / name
        folder.mkdir(parents=True)
        for i in range(14):
            # Each class gets a distinct dominant colour so the task is learnable.
            colour = [rng.randint(0, 60) for _ in range(3)]
            colour[class_index] = 200 + rng.randint(0, 55)
            Image.new("RGB", (40, 40), tuple(colour)).save(folder / f"{i:02d}.png")
    # macOS archive junk that must be ignored
    (root / "__MACOSX").mkdir()
    (root / "alpha" / "._00.png").write_bytes(b"junk")
    return root


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    """Point every artifact path at a temp folder."""
    import server

    monkeypatch.setattr(architect, "RUNS_DIR", str(tmp_path / "runs"))
    for name, filename in {
        "PROJECT_ROOT": None,
        "WEIGHTS_PATH": "best_model_weights.pth",
        "CONFIG_PATH": "best_model_config.json",
        "METADATA_PATH": "best_model_metadata.json",
        "HISTORY_PATH": "search_history.json",
        "LATEST_SEARCH_PATH": "latest_search.json",
        "MANUAL_BASELINE_PATH": "manual_baseline.json",
        "DATASETS_DIR": "datasets",
        "RUNS_DIR": "runs",
    }.items():
        monkeypatch.setattr(server, name, tmp_path if filename is None else tmp_path / filename)
    monkeypatch.setattr(server, "_baseline_paths", lambda key: (tmp_path / f"{key}_w.pth", tmp_path / f"{key}_m.json"))
    # pytest's temp root holds both this test's folder and the session's tiny dataset.
    monkeypatch.setenv("NEUROFORGE_DATASET_ROOTS", str(tmp_path.parent))
    server.workspace_state.update({"dataset_dir": None, "dataset_metadata": None, "dataset_owned": False})
    return tmp_path


# --- splits -----------------------------------------------------------------


def test_split_is_three_way_disjoint_and_complete():
    labels = [i % 4 for i in range(103)]
    split = neuroforge_core.get_split_indices(len(labels), seed=7, labels=labels)
    train, valid, test = set(split["train"]), set(split["valid"]), set(split["test"])
    assert not (train & valid) and not (train & test) and not (valid & test)
    assert train | valid | test == set(range(len(labels)))
    # every class appears in valid and test
    assert {labels[i] for i in valid} == {labels[i] for i in test} == {0, 1, 2, 3}


def test_split_is_deterministic():
    labels = [i % 3 for i in range(60)]
    assert neuroforge_core.get_split_indices(60, seed=1, labels=labels) == neuroforge_core.get_split_indices(60, seed=1, labels=labels)


def test_legacy_two_way_split_is_regenerated(tiny_dataset):
    legacy = {"train": list(range(30)), "test": list(range(30, 42)), "seed": 42}
    assert not neuroforge_core.split_is_current(legacy)
    _, loader, _ = neuroforge_core.get_dataloaders(dataset_dir=str(tiny_dataset), split_indices=legacy, evaluation_split="valid")
    assert len(loader.dataset) < 12  # valid partition, not the leaked legacy "test"


def test_imagefolder_ignores_macos_junk(tiny_dataset):
    meta = neuroforge_core.get_dataset_metadata(str(tiny_dataset))
    assert meta["class_names"] == list(CLASSES)
    assert meta["num_samples"] == 42
    assert sum(meta["splits"].values()) == 42


# --- search space ---------------------------------------------------------------


@pytest.mark.parametrize("seed", range(25))
def test_mutations_always_produce_valid_configs(seed):
    rng = random.Random(seed)
    config = dict(architect.DEFAULT_CONFIG)
    for _ in range(10):
        config, operations = architect.mutate_config(config, rng=rng, return_operations=True)
        neuroforge_core.validate_config(config)
        assert operations


def test_audio_mutations_never_touch_input_size():
    rng = random.Random(3)
    config = dict(architect.DEFAULT_CONFIG)
    for _ in range(200):
        config = architect.mutate_config(config, rng=rng, modality="audio")
        assert "input_size" not in config


@pytest.mark.parametrize("block_type", ["plain", "residual", "depthwise"])
@pytest.mark.parametrize("size", [64, 96, 128])
def test_every_block_type_runs_forward(block_type, size):
    config = {**architect.DEFAULT_CONFIG, "block_type": block_type, "input_size": size, "filters": [16, 32, 32]}
    model = neuroforge_core.DynamicCNN(config, num_classes=5)
    assert model(torch.randn(2, 3, size, size)).shape == (2, 5)


@pytest.mark.parametrize("seed", range(25))
def test_hybrid_mutations_stay_valid_and_switch_families(seed):
    rng = random.Random(seed)
    config = dict(architect.DEFAULT_CONFIG)
    for _ in range(40):
        config, operations = architect.mutate_config(config, rng=rng, return_operations=True, search_space="hybrid")
        neuroforge_core.validate_config(config)
        assert operations
        if neuroforge_core.is_pretrained_config(config):
            assert config["backbone"] in architect.backbone_choices(large_backbones=False)


def test_family_switch_is_recorded():
    rng = random.Random(0)
    seen = set()
    config = dict(architect.DEFAULT_CONFIG)
    for _ in range(300):
        config, operations = architect.mutate_config(config, rng=rng, return_operations=True, search_space="hybrid")
        seen |= {(op.get("from"), op.get("to")) for op in operations if op["field"] == "family"}
    assert ("scratch", "pretrained") in seen and ("pretrained", "scratch") in seen


def test_audio_hybrid_search_reaches_pretrained_and_scratch_stays_sizeless():
    rng = random.Random(1)
    config = dict(architect.DEFAULT_CONFIG)
    families = set()
    for _ in range(300):
        config = architect.mutate_config(config, rng=rng, modality="audio", search_space="hybrid")
        pretrained = neuroforge_core.is_pretrained_config(config)
        families.add(pretrained)
        if not pretrained:
            assert "input_size" not in config  # scratch audio nets read the raw 64-mel spectrogram
    assert families == {True, False}
    # A scratch-only audio search never switches family.
    config = dict(architect.DEFAULT_CONFIG)
    for _ in range(300):
        config = architect.mutate_config(config, rng=rng, modality="audio", search_space="scratch")
        assert not neuroforge_core.is_pretrained_config(config)


def test_pretrained_config_rejects_wrong_stage_description():
    config = neuroforge_core.pretrained_config("resnet18")
    with pytest.raises(ValueError):
        neuroforge_core.validate_config({**config, "filters": [32, 64, 128, 256]})
    with pytest.raises(ValueError):
        neuroforge_core.validate_config({**config, "finetune": "half"})


@pytest.mark.parametrize("backbone", ["resnet18", "efficientnet_b0", "mobilenet_v3_small"])
@pytest.mark.parametrize("finetune", ["head", "last", "full"])
def test_pretrained_candidates_freeze_as_declared(backbone, finetune):
    config = neuroforge_core.pretrained_config(backbone, finetune=finetune, input_size=160)
    model = neuroforge_core._build_model(config, num_classes=5)
    head = getattr(model, model.nf_head_prefix)
    assert all(p.requires_grad for p in head.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    head_size = sum(p.numel() for p in head.parameters())
    if finetune == "head":
        assert trainable == head_size
    elif finetune == "last":
        assert head_size < trainable < total
    else:
        assert trainable == total
    model.eval()
    assert model(torch.randn(2, 3, 160, 160)).shape == (2, 5)


def test_frozen_batchnorm_keeps_running_stats():
    model = neuroforge_core._build_model(neuroforge_core.pretrained_config("resnet18", finetune="head"), num_classes=3)
    neuroforge_core._set_train_mode(model)
    assert not model.bn1.training and model.fc.training


def test_size_penalty_does_not_ban_large_models():
    small = {"accuracy": 50, "precision": 50, "f1": 50, "parameters": 220_000, "inference_latency_per_sample_seconds": 0.001}
    large = {**small, "accuracy": 52, "precision": 52, "f1": 52, "parameters": 11_000_000}
    assert architect._fitness(large) > architect._fitness(small)


def test_plain_blocks_keep_legacy_state_dict_layout():
    legacy_keys = {"features.0.weight", "features.1.running_mean", "classifier.weight"}
    keys = set(neuroforge_core.DynamicCNN(architect.DEFAULT_CONFIG, num_classes=3).state_dict())
    assert legacy_keys <= keys


# --- search + training protocol -------------------------------------------------


def test_search_never_touches_active_model(sandbox, tiny_dataset):
    sentinel = b"active-weights"
    (sandbox / "best_model_weights.pth").write_bytes(sentinel)
    (sandbox / "best_model_metadata.json").write_text('{"keep": true}')
    result = architect.run_architect_search(
        generations=2, population_size=2, proxy_epochs=1,
        dataset_dir=str(tiny_dataset), output_dir=str(sandbox),
    )
    assert (sandbox / "best_model_weights.pth").read_bytes() == sentinel
    assert json.loads((sandbox / "best_model_metadata.json").read_text()) == {"keep": True}
    run_dir = Path(result["run_dir"])
    for name in ("search_history.json", "search_summary.json", "split_manifest.json", "manual_baseline.json", "selected_config.json"):
        assert (run_dir / name).exists(), name
    assert all(c["evaluation_split"] == "valid" for c in result["history"])


def test_search_can_be_stopped(sandbox, tiny_dataset):
    calls = {"n": 0}

    def stop_after_first_generation():
        calls["n"] += 1
        return calls["n"] > 1

    result = architect.run_architect_search(
        generations=5, population_size=2, proxy_epochs=1,
        dataset_dir=str(tiny_dataset), output_dir=str(sandbox), should_stop=stop_after_first_generation,
    )
    assert result["metadata"]["stopped_early"] is True
    assert result["metadata"]["generations_completed"] == 1


def test_hybrid_search_seeds_backbones_and_promotes(sandbox, tiny_dataset):
    result = architect.run_architect_search(
        generations=1, population_size=4, proxy_epochs=1, promote_top_k=2,
        dataset_dir=str(tiny_dataset), output_dir=str(sandbox), search_space="hybrid",
    )
    first = [c for c in result["history"] if c["generation"] == 1]
    assert any(neuroforge_core.is_pretrained_config(c["config"]) for c in first)
    assert any(not neuroforge_core.is_pretrained_config(c["config"]) for c in first)
    promoted = [c for c in result["history"] if c.get("stage") == "promotion"]
    assert len(promoted) == 2 and {c["proxy_epochs"] for c in promoted} == {2}
    assert result["best_candidate_id"] in {c["candidate_id"] for c in promoted}
    assert result["metadata"]["search_space"] == "hybrid"


def test_scratch_search_space_never_builds_backbones(sandbox, tiny_dataset):
    result = architect.run_architect_search(
        generations=2, population_size=3, proxy_epochs=1, promote_top_k=0,
        dataset_dir=str(tiny_dataset), output_dir=str(sandbox), search_space="scratch",
    )
    assert not any(neuroforge_core.is_pretrained_config(c["config"]) for c in result["history"])


def test_pretrained_winner_trains_and_serves(client, sandbox, tiny_dataset):
    config = neuroforge_core.pretrained_config("resnet18", finetune="last", input_size=160)
    out = architect.train_final_model(
        config=config, dataset_dir=str(tiny_dataset), epochs=2,
        output_weights_path=str(sandbox / "best_model_weights.pth"),
        output_metadata_path=str(sandbox / "best_model_metadata.json"),
        output_config_path=str(sandbox / "best_model_config.json"),
    )
    assert "resnet18" in Path(out["bundle_dir"]).name
    meta = json.loads((sandbox / "best_model_metadata.json").read_text())
    assert meta["training_mode"] == "neuroforge_pretrained" and meta["backbone"] == "resnet18"
    assert meta["preprocessing"]["center_crop"] == 160 and meta["training"]["finetune"] == "last"

    client.post("/api/dataset/load", json={"path": str(tiny_dataset)})
    image = client.get("/api/sample-image", params={"rel_path": "alpha/00.png"}).content
    prediction = client.post("/api/predict", files={"file": ("x.png", image, "image/png")}).json()
    assert prediction["prediction"] in CLASSES
    assert prediction["saliency_map"], "Grad-CAM should work on torchvision backbones"
    rows = {r["id"]: r for r in client.get("/api/comparison").json()["models"]}
    assert rows["dynamic_cnn"]["family"] == "pretrained" and "ResNet-18" in rows["dynamic_cnn"]["kind"]
    assert rows["dynamic_cnn"]["pretrained"] is True
    assert rows["resnet18"]["pretrained"] is True and rows["manual_cnn"]["pretrained"] is False


def test_final_training_selects_on_valid_and_writes_bundle(sandbox, tiny_dataset):
    search = architect.run_architect_search(generations=1, population_size=2, proxy_epochs=1, dataset_dir=str(tiny_dataset), output_dir=str(sandbox))
    out = architect.train_final_model(
        config=search["best_config"], dataset_dir=str(tiny_dataset), epochs=3,
        output_weights_path=str(sandbox / "best_model_weights.pth"),
        output_metadata_path=str(sandbox / "best_model_metadata.json"),
        output_config_path=str(sandbox / "best_model_config.json"),
        search_summary=search["metadata"], search_history=search["history"],
    )
    bundle = Path(out["bundle_dir"])
    for name in ("config.json", "weights.pth", "labels.json", "preprocessing.json", "split_manifest.json", "metrics.json", "lineage.json", "README.md"):
        assert (bundle / name).exists(), name
    meta = json.loads((sandbox / "best_model_metadata.json").read_text())
    assert meta["schema_version"] == 2 and meta["training_complete"]
    assert meta["trained_config"] == search["best_config"]
    assert meta["held_out_test_metrics"]["split"] == "test"
    assert "validation" in meta["training"]["selection_rule"]
    assert json.loads((bundle / "lineage.json").read_text())[-1]["candidate_id"] == search["best_candidate_id"]


def test_scratch_recipe_genes_train_and_are_recorded(sandbox, tiny_dataset):
    config = {**architect.DEFAULT_CONFIG, "input_size": 96, "augment": "trivial", "label_smoothing": 0.1, "mixup": 1.0}
    out = architect.train_final_model(
        config=config, dataset_dir=str(tiny_dataset), epochs=2, patience=20,
        output_weights_path=str(sandbox / "w.pth"), output_metadata_path=str(sandbox / "m.json"),
    )
    meta = json.loads((sandbox / "m.json").read_text())
    recipe = meta["training"]["recipe"] if "recipe" in meta["training"] else meta["training"]
    assert meta["training_complete"] and out["held_out_test_metrics"]["split"] == "test"
    assert "label smoothing 0.1" in json.dumps(recipe) and "trivial" in json.dumps(recipe) and "mixup_cutmix" in json.dumps(recipe)
    for bad in ({"augment": "wild"}, {"label_smoothing": 0.9}, {"mixup": 2}):
        with pytest.raises(ValueError):
            neuroforge_core.validate_config({**architect.DEFAULT_CONFIG, **bad})


# --- API -----------------------------------------------------------------------


@pytest.fixture()
def client(sandbox):
    from fastapi.testclient import TestClient

    import server

    return TestClient(server.app)


def test_sample_image_rejects_path_traversal(client, tiny_dataset):
    client.post("/api/dataset/load", json={"path": str(tiny_dataset)})
    assert client.get("/api/sample-image", params={"rel_path": "../../../../etc/hosts"}).status_code == 404
    assert client.get("/api/sample-image", params={"rel_path": "alpha/00.png"}).status_code == 200


def test_mount_is_limited_to_allowed_roots(client, sandbox):
    assert client.post("/api/dataset/load", json={"path": "/etc"}).status_code == 403
    hidden = sandbox / ".secret" / "data"
    hidden.mkdir(parents=True)
    assert client.post("/api/dataset/load", json={"path": str(hidden)}).status_code == 403


def _zip_bytes(entries):
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def test_zip_upload_rejects_bombs_and_escapes(client, sandbox, monkeypatch):
    import server

    monkeypatch.setattr(server, "MAX_EXTRACT_BYTES", 1024)
    bomb = _zip_bytes({"alpha/big.png": b"\0" * 10_000})  # ~30 bytes compressed, 10 KB expanded
    response = client.post("/api/dataset/upload-zip", files={"file": ("bomb.zip", bomb, "application/zip")})
    assert response.status_code == 413
    assert not (sandbox / "datasets" / "bomb" / "alpha").exists()

    escape = _zip_bytes({"../../evil.txt": b"x"})
    response = client.post("/api/dataset/upload-zip", files={"file": ("escape.zip", escape, "application/zip")})
    assert response.status_code == 400
    assert not (sandbox / "evil.txt").exists()


def test_predict_rejects_oversized_uploads(client, monkeypatch):
    import server

    monkeypatch.setattr(server, "MAX_PREDICT_BYTES", 1024)
    response = client.post("/api/predict", files={"file": ("x.png", b"\0" * 4096, "image/png")})
    assert response.status_code == 413


def test_comparison_has_no_placeholder_metrics(client, tiny_dataset):
    client.post("/api/dataset/load", json={"path": str(tiny_dataset)})
    rows = client.get("/api/comparison").json()["models"]
    assert all(row["status"] == "not_run" and row["metrics"] is None for row in rows)
    assert not any("vit" in row["id"] for row in rows)


def test_full_flow_search_train_predict(client, tiny_dataset):
    assert client.post("/api/dataset/load", json={"path": str(tiny_dataset)}).status_code == 200
    with client.websocket_connect("/ws/search") as ws:
        ws.send_json({"generations": 1, "population": 2, "proxy_epochs": 1})
        while (message := ws.receive_json())["type"] != "search_completed":
            assert message["type"] != "error", message
    response = client.post("/api/train/full", json={"epochs": 2})
    assert response.status_code == 200, response.text
    status = client.get("/api/status").json()
    assert status["active_model"]["ready"] and status["active_model"]["test_is_independent"]

    samples = client.get("/api/samples").json()["samples"]
    assert {s["class_name"] for s in samples} == set(CLASSES)
    image = client.get("/api/sample-image", params={"rel_path": samples[0]["rel_path"]}).content
    prediction = client.post("/api/predict", files={"file": ("x.png", image, "image/png")}).json()
    assert prediction["prediction"] in CLASSES
    assert abs(sum(c["confidence"] for c in prediction["all_classes"]) - 1) < 1e-3
    garbage = client.post("/api/predict", files={"file": ("x.png", b"not an image", "image/png")})
    assert garbage.status_code == 400

    rows = {row["id"]: row for row in client.get("/api/comparison").json()["models"]}
    assert rows["dynamic_cnn"]["status"] == "ready" and rows["dynamic_cnn"]["test_is_independent"]
    assert client.get("/api/download/bundle").status_code == 200


def test_training_requires_a_search_for_this_dataset(client, tiny_dataset):
    client.post("/api/dataset/load", json={"path": str(tiny_dataset)})
    assert client.post("/api/train/full", json={"epochs": 1}).status_code == 400


def test_evaluate_config_trains_a_hand_built_design(client, tiny_dataset):
    client.post("/api/dataset/load", json={"path": str(tiny_dataset)})
    config = {"num_layers": 2, "filters": [16, 32], "kernel_sizes": [3, 3], "batch_norm": True, "activation": "ReLU", "pooling": True, "dropout": 0.0}
    response = client.post("/api/evaluate-config", json={"config": config, "proxy_epochs": 1})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["split"] == "valid" and 0 <= body["metrics"]["accuracy"] <= 100
    bad = client.post("/api/evaluate-config", json={"config": {**config, "kernel_sizes": [7, 3]}})
    assert bad.status_code == 400


# --- Audio ---------------------------------------------------------------------

# Classes differ in texture (steady tone / broadband noise / impulse train).
# Pure pitch differences are deliberately avoided: the CNN's global average pool
# discards frequency position, so it cannot separate tones by pitch alone.
SOUND_CLASSES = ("clicks", "hiss", "hum")


def _wav_bytes(samples, rate=16000, width=2, channels=1):
    """Encode floats in [-1, 1] as PCM WAV at any of the four standard widths."""
    import io
    import wave

    scale = {1: 127, 2: 32767, 3: 8388607, 4: 2147483647}[width]
    frames = bytearray()
    for value in samples:
        level = int(max(-1.0, min(1.0, value)) * scale)
        encoded = bytes([level + 128]) if width == 1 else level.to_bytes(width, "little", signed=True)
        frames += encoded * channels
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(width)
        handle.setframerate(rate)
        handle.writeframes(bytes(frames))
    return buffer.getvalue()


def _sound(kind, seconds=1.0, rate=16000, rng=None, amplitude=0.5):
    import math

    rng = rng or random.Random(0)
    count = int(seconds * rate)
    if kind == "hum":
        frequency, phase = 220.0 * rng.uniform(0.9, 1.1), rng.uniform(0, 2 * math.pi)
        return [amplitude * math.sin(2 * math.pi * frequency * i / rate + phase) for i in range(count)]
    if kind == "hiss":
        return [amplitude * rng.uniform(-1, 1) for _ in range(count)]
    period, offset = int(rate / rng.uniform(6, 10)), rng.randrange(200)
    return [(amplitude if (i - offset) % period < 40 else 0.0) for i in range(count)]


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_wav_decoder_handles_every_pcm_width(width):
    import io

    import audio_pipeline

    signal = [0.0, 0.5, -0.5, 0.999, -0.999, 0.25, -0.25]
    waveform, rate = audio_pipeline._decode_wav(io.BytesIO(_wav_bytes(signal, width=width, channels=2)))
    assert rate == 16000 and waveform.shape == (len(signal),)
    assert torch.allclose(waveform, torch.tensor(signal), atol=1.0 / 64 if width == 1 else 1e-4)


@pytest.mark.parametrize("payload", [b"", b"RIFFgarbage", b"not audio at all", None])
def test_wav_decoder_rejects_unusable_files(payload):
    import audio_pipeline

    payload = _wav_bytes([]) if payload is None else payload
    with pytest.raises(audio_pipeline.AudioDecodeError):
        audio_pipeline.audio_sample_from_bytes(payload)


@pytest.fixture(scope="session")
def sound_dataset(tmp_path_factory):
    """Three sound classes recorded at mixed rates and bit depths, like real uploads."""
    root = tmp_path_factory.mktemp("audio") / "sounds"
    rng = random.Random(7)
    for name in SOUND_CLASSES:
        folder = root / name
        folder.mkdir(parents=True)
        # 60 clips per class: full_train uses batch 64, so fewer clips means too few optimiser steps.
        for i in range(60):
            rate = rng.choice([16000, 22050])
            samples = _sound(name, seconds=rng.uniform(2.5, 4.0), rate=rate, rng=rng, amplitude=rng.uniform(0.2, 0.8))
            (folder / f"{i:02d}.wav").write_bytes(_wav_bytes(samples, rate=rate, width=rng.choice([1, 2, 3, 4])))
    return root


def test_audio_model_trains_and_serves_uploads(client, sandbox, sound_dataset):
    config = {"num_layers": 2, "filters": [16, 32], "kernel_sizes": [3, 3], "batch_norm": True, "activation": "ReLU", "pooling": True, "dropout": 0.0}
    architect.train_final_model(
        config=config, dataset_dir=str(sound_dataset), epochs=25,
        output_weights_path=str(sandbox / "best_model_weights.pth"),
        output_metadata_path=str(sandbox / "best_model_metadata.json"),
        output_config_path=str(sandbox / "best_model_config.json"),
    )
    meta = json.loads((sandbox / "best_model_metadata.json").read_text())
    assert meta["dataset"]["modality"] == "audio" and meta["training_complete"]
    # Chance is 33%. Across seeds this lands at 89-100% on 18 test clips; below 85% the pipeline is broken.
    assert meta["held_out_test_metrics"]["accuracy"] >= 85.0

    rng = random.Random(99)
    for name, (width, channels, rate) in zip(SOUND_CLASSES, [(3, 1, 48000), (2, 2, 44100), (4, 1, 16000)]):
        upload = _wav_bytes(_sound(name, seconds=3.0, rate=rate, rng=rng), rate=rate, width=width, channels=channels)
        response = client.post("/api/audio/predict", files={"file": ("clip.wav", upload, "audio/wav")})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["modality"] == "audio" and body["prediction"] == name and body["feature_shape"] == [1, 64, 251]

    for bad in (b"RIFFgarbage", _wav_bytes([]), b""):
        response = client.post("/api/audio/predict", files={"file": ("bad.wav", bad, "audio/wav")})
        assert response.status_code == 400 and "Could not read the audio" in response.json()["detail"]


def test_image_models_keep_global_pool_layout():
    model = neuroforge_core.DynamicCNN(architect.DEFAULT_CONFIG, num_classes=4)
    assert model.classifier.weight.shape == (4, 128)


def test_audio_model_can_hear_pitch(tmp_path):
    """Pure tones differ only in frequency position; a globally pooled CNN cannot separate them."""
    import math

    rng = random.Random(3)
    for name, frequency in {"low": 220.0, "mid": 1000.0, "high": 3500.0}.items():
        (tmp_path / name).mkdir()
        for i in range(60):
            rate = 16000
            phase, pitch = rng.uniform(0, 2 * math.pi), frequency * rng.uniform(0.97, 1.03)
            tone = [0.5 * math.sin(2 * math.pi * pitch * t / rate + phase) for t in range(int(rate * rng.uniform(2.5, 4.0)))]
            (tmp_path / name / f"{i:02d}.wav").write_bytes(_wav_bytes(tone, rate=rate))
    config = {"num_layers": 2, "filters": [16, 32], "kernel_sizes": [3, 3], "batch_norm": True, "activation": "ReLU", "pooling": True, "dropout": 0.0}
    neuroforge_core.full_train(config, epochs=6, dataset_dir=str(tmp_path), weights_path=str(tmp_path / "w.pth"), metadata_path=str(tmp_path / "m.json"))
    assert json.loads((tmp_path / "m.json").read_text())["held_out_test_metrics"]["accuracy"] >= 85.0


def test_audio_checkpoints_from_before_frequency_pooling_still_load(tmp_path, sound_dataset):
    config = {"num_layers": 2, "filters": [16, 32], "kernel_sizes": [3, 3], "batch_norm": True, "activation": "ReLU", "pooling": True, "dropout": 0.0}
    legacy = neuroforge_core.DynamicCNN(config, num_classes=3, in_channels=1, frequency_bins=1)
    torch.save(legacy.state_dict(), tmp_path / "legacy.pth")
    clip = _wav_bytes(_sound("hum", seconds=2.0))
    probabilities, shape = neuroforge_core.predict_audio_distribution(clip, config, 3, weights_path=str(tmp_path / "legacy.pth"), dataset_dir=str(sound_dataset))
    assert probabilities.shape == (3,) and shape == [1, 64, 251]
    current = neuroforge_core._build_model(config, 3, dataset_dir=str(sound_dataset))
    assert current.frequency_bins == neuroforge_core.AUDIO_FREQUENCY_BINS


def test_deep_audio_model_pools_below_frequency_bins():
    """5 pooling layers shrink 64 mel rows to 2, fewer than AUDIO_FREQUENCY_BINS; this crashed on MPS."""
    import torch
    config = {"num_layers": 5, "filters": [16, 16, 32, 32, 64], "kernel_sizes": [3, 3, 3, 3, 3],
              "batch_norm": True, "activation": "ReLU", "pooling": True, "dropout": 0.0}
    for block in ("plain", "residual", "depthwise"):
        model = neuroforge_core.DynamicCNN({**config, "block_type": block}, num_classes=50, in_channels=1,
                                           frequency_bins=neuroforge_core.AUDIO_FREQUENCY_BINS).eval()
        with torch.no_grad():
            assert model(torch.zeros(2, 1, 64, 251)).shape == (2, 50)


def _fake_bundle(runs, run_id, name, dataset_root, accuracy, valid_f1, mode="dynamic_cnn", lineage=None, config=None, samples=100):
    bundle = runs / run_id / name
    bundle.mkdir(parents=True)
    (bundle / "metrics.json").write_text(json.dumps({
        "bundle_id": f"{run_id}/{name}", "run_id": run_id, "training_complete": True, "training_mode": mode,
        "dataset": {"dataset_root": str(dataset_root), "modality": "image", "num_classes": 3},
        "held_out_test_metrics": {"accuracy": accuracy, "f1": accuracy - 1, "sample_count": samples, "inference_latency_per_sample_seconds": 0.002},
        "validation_metrics": {"f1": valid_f1, "accuracy": valid_f1}, "parameters": 1000,
        "trained_config": config or dict(architect.DEFAULT_CONFIG),
    }))
    (bundle / "lineage.json").write_text(json.dumps(lineage or []))


def test_model_cards_one_per_dataset_ranked_against_its_own_baselines(client, sandbox):
    runs = sandbox / "runs"  # the sandbox fixture points server.RUNS_DIR here
    pets, birds = sandbox / "data" / "pets", sandbox / "data" / "birds"
    winner = [{"candidate_id": "R1-G03-C02", "generation": 3}]
    # pets: two NEUROFORGE models; the card must take the better *validation* one, not the better test one.
    _fake_bundle(runs, "R1", "model-dynamic-20260101T000000Z", pets, accuracy=90, valid_f1=70, lineage=winner)
    _fake_bundle(runs, "R1", "model-dynamic-20260102T000000Z", pets, accuracy=80, valid_f1=85, lineage=winner)
    _fake_bundle(runs, "B1", "model-resnet18-20260101T000000Z", pets, accuracy=88, valid_f1=88, mode="transfer_learning_resnet18")
    _fake_bundle(runs, "B2", "model-resnet18-20260105T000000Z", pets, accuracy=70, valid_f1=60, mode="transfer_learning_resnet18")  # latest run counts
    _fake_bundle(runs, "B3", "model-dynamic-20260101T000000Z", pets, accuracy=40, valid_f1=40, config=dict(architect.MANUAL_BASELINE_CONFIG))
    _fake_bundle(runs, "B4", "model-dynamic-20260101T000001Z", pets, accuracy=99, valid_f1=99, config={**architect.DEFAULT_CONFIG, "filters": [8, 8, 8]})  # one-off, ignored
    _fake_bundle(runs, "B5", "model-efficientnet_b0-20260101T000000Z", pets, accuracy=95, valid_f1=95, mode="transfer_learning_efficientnet_b0", samples=50)  # other split size
    # birds: NEUROFORGE only, so it is unranked.
    _fake_bundle(runs, "R2", "model-dynamic-20260103T000000Z", birds, accuracy=60, valid_f1=60, lineage=[{"candidate_id": "R2-G01-C01", "generation": 1}])

    payload = client.get("/api/neuroforge-models").json()
    cards = {card["dataset"]: card for card in payload["cards"]}
    assert set(cards) == {"pets", "birds"}
    pets_card = cards["pets"]
    assert pets_card["accuracy"] == 80 and pets_card["generation"] == 3
    assert [row["label"] for row in pets_card["field"]] == ["NEUROFORGE", "ResNet-18", "Manual 2-layer CNN"]
    assert pets_card["rank"] == 1 and pets_card["field_size"] == 3 and pets_card["tier"] == "S"
    assert cards["birds"]["rank"] is None and cards["birds"]["tier"] is None
    assert cards["pets"]["name"] != cards["birds"]["name"] and cards["pets"]["name"].startswith("NEURO-")
    assert client.get("/api/neuroforge-models").json()["cards"][0]["name"] in {c["name"] for c in payload["cards"]}  # stable
    # 80% vs ResNet's 70% on 100 samples is inside the noise: a tie, still ranked 1st.
    assert pets_card["tied_with"] == ["ResNet-18"] and pets_card["noise_margin"] > 10
    # The manual CNN (40%, same 1000 params in this fixture) is not better, so NEUROFORGE is efficient.
    assert pets_card["efficient"] is True and pets_card["dataset_path"].endswith("pets")
    assert pets_card["dataset_available"] is False  # fixture folders are not created on disk
    assert pets_card["recommendation"] is None  # NEUROFORGE is not beaten here

    zipped = client.get("/api/download/model-bundle", params={"bundle_id": pets_card["bundle_id"]})
    assert zipped.status_code == 200 and zipped.content[:2] == b"PK"
    for bad in ("../../etc", "R1", "R1/../R2/model-dynamic-20260103T000000Z/..", "/etc/passwd"):
        assert client.get("/api/download/model-bundle", params={"bundle_id": bad}).status_code == 404, bad


def test_noise_margin_turns_small_gaps_into_ties():
    import server
    assert server._noise_margin(94.4, 94.5, 1109) > 0.1  # one image on Oxford Pets is a tie
    assert server._noise_margin(34.1, 93.2, 44) < 59.1   # a 59-point gap is not
    assert server._tier(1, 0) == "S" and server._tier(3, 4) == "A" and server._tier(5, 59) == "D"


def test_losing_card_recommends_the_winning_baseline(client, sandbox):
    runs, data = sandbox / "runs", sandbox / "data" / "leaves"
    _fake_bundle(runs, "R1", "model-dynamic-20260101T000000Z", data, accuracy=40, valid_f1=40, lineage=[{"candidate_id": "R1-G01-C01", "generation": 1}], samples=500)
    _fake_bundle(runs, "B1", "model-resnet18-20260101T000000Z", data, accuracy=93, valid_f1=93, mode="transfer_learning_resnet18", samples=500)
    card = client.get("/api/neuroforge-models").json()["cards"][0]
    assert card["rank"] == 2 and card["tier"] == "D"
    assert card["recommendation"]["label"] == "ResNet-18" and card["recommendation"]["bundle_id"] == "B1/model-resnet18-20260101T000000Z"
    assert client.get("/api/download/model-bundle", params={"bundle_id": card["recommendation"]["bundle_id"]}).status_code == 200


def test_cards_say_who_made_the_network(client, sandbox):
    runs = sandbox / "runs"
    scratch_data, tuned_data = sandbox / "data" / "scenes", sandbox / "data" / "pets"
    lineage = [{"candidate_id": "R1-G02-C01", "generation": 2}]
    _fake_bundle(runs, "R1", "model-dynamic-20260101T000000Z", scratch_data, accuracy=90, valid_f1=90, lineage=lineage)
    resnet = neuroforge_core.pretrained_config("resnet18", finetune="full", input_size=192, learning_rate=0.003)
    _fake_bundle(runs, "R2", "model-dynamic-20260101T000000Z", tuned_data, accuracy=80, valid_f1=80, lineage=lineage, config=resnet, samples=1000)
    _fake_bundle(runs, "B1", "model-resnet18-20260101T000000Z", tuned_data, accuracy=60, valid_f1=60, mode="transfer_learning_resnet18", samples=1000)
    cards = {card["dataset"]: card for card in client.get("/api/neuroforge-models").json()["cards"]}

    own = cards["scenes"]["origin"]
    assert own["designed_by_neuroforge"] and not own["outside_weights"] and own["base"] is None
    assert len([line for line in own["details"] if line.startswith("Layer ")]) == len(architect.DEFAULT_CONFIG["filters"])
    assert "random starting values" in own["summary"]

    tuned = cards["pets"]["origin"]
    assert not tuned["designed_by_neuroforge"] and tuned["outside_weights"]
    assert tuned["base"] == "ResNet-18" and "Microsoft Research" in tuned["headline"]
    # The same network trained the standard way is the fair yardstick for what the search added.
    assert tuned["same_network_baseline"] == {"label": "ResNet-18", "accuracy": 60, "delta": 20, "verdict": "better"}
    for card in cards.values():
        assert "_build_model" in card["load_snippet"] and card["input_spec"]


@pytest.mark.parametrize("target, budget, reason, generations_done", [
    (1.0, None, "target_reached", 1),      # any design clears 1%: stop after generation 1
    (None, None, "generation_cap", 3),     # no target: run every generation (the tiny data reaches 100%, so no target is "unreachable")
    (None, 1e-6, "time_budget", 1),        # budget gone after the first generation
])
def test_search_stops_at_target_cap_or_budget(sandbox, tiny_dataset, target, budget, reason, generations_done):
    result = architect.run_architect_search(
        generations=3, population_size=2, proxy_epochs=1, dataset_dir=str(tiny_dataset),
        output_dir=str(sandbox), search_space="scratch", promote_top_k=1,
        target_accuracy=target, time_budget_minutes=budget,
    )
    summary = result["metadata"]
    assert summary["stop_reason"] == reason and summary["generations_completed"] == generations_done
    assert summary["target_reached"] is (reason == "target_reached")
    assert summary["promotion"]["candidates"], "the promotion round still runs after an early stop"


def test_search_rejects_nonsense_targets(sandbox, tiny_dataset):
    for kwargs in ({"target_accuracy": 0}, {"target_accuracy": 120}, {"time_budget_minutes": -5}):
        with pytest.raises(ValueError):
            architect.run_architect_search(generations=1, population_size=2, proxy_epochs=1, dataset_dir=str(tiny_dataset), output_dir=str(sandbox), **kwargs)


@pytest.mark.parametrize("backbone", ["resnet18", "efficientnet_b0", "mobilenet_v3_small"])
def test_pretrained_backbones_read_spectrograms(sound_dataset, backbone):
    config = neuroforge_core.pretrained_config(backbone, finetune="last", input_size=160)
    model = neuroforge_core._build_model(config, 3, dataset_dir=str(sound_dataset))
    assert isinstance(model, neuroforge_core.SpectrogramBackbone) and model.nf_head_prefix.startswith("backbone.")
    assert model(torch.randn(2, 1, 64, 251)).shape == (2, 3)


@pytest.mark.parametrize("transfer_model", ["resnet18", "efficientnet_b0", "mobilenet_v3", "shufflenet_v2"])
def test_transfer_baselines_build_for_audio(sound_dataset, transfer_model):
    model = neuroforge_core._build_model(architect.MANUAL_BASELINE_CONFIG, 3, dataset_dir=str(sound_dataset), use_transfer_learning=True, transfer_model=transfer_model)
    assert model(torch.randn(2, 1, 64, 251)).shape == (2, 3)


def test_pretrained_audio_model_trains_and_serves(client, sandbox, sound_dataset):
    config = neuroforge_core.pretrained_config("resnet18", finetune="full", input_size=160, learning_rate=0.001)
    architect.train_final_model(
        config=config, dataset_dir=str(sound_dataset), epochs=2,
        output_weights_path=str(sandbox / "best_model_weights.pth"),
        output_metadata_path=str(sandbox / "best_model_metadata.json"),
        output_config_path=str(sandbox / "best_model_config.json"),
    )
    meta = json.loads((sandbox / "best_model_metadata.json").read_text())
    assert meta["dataset"]["modality"] == "audio" and meta["training_complete"]
    assert "backbone_input" in meta["preprocessing"]
    upload = _wav_bytes(_sound("hiss", seconds=2.0), width=3)
    response = client.post("/api/audio/predict", files={"file": ("clip.wav", upload, "audio/wav")})
    assert response.status_code == 200, response.text
    assert response.json()["prediction"] in SOUND_CLASSES
