import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from kettl.cli import app
from kettl.config.schemas import TrainConfig
from kettl.core import BaseTrainer
from kettl.trainers import backends, mlx, publication
from kettl.trainers.unsloth import UnslothTrainer


def test_installed_backend_runs_under_shared_publication_contract(tmp_path, monkeypatch):
    model = tmp_path / "base"
    model.mkdir()
    dataset = tmp_path / "train.jsonl"
    dataset.write_text('{"text":"example"}\n', encoding="utf-8")
    target = tmp_path / "published"
    artifact = Mock()
    monkeypatch.setattr(publication, "TransformersEngine", artifact)

    class Trainer(BaseTrainer):
        def __init__(self, config):
            self.config = config

        def train(self):
            assert self.config.output_dir != str(target)
            assert not target.exists()
            self.on_device("plugin-device")
            (Path(self.config.output_dir) / "model.safetensors").write_bytes(b"weights")

    descriptor = backends.TrainingBackend(Trainer, ("dependency",), fuses_adapter=True)
    entry = SimpleNamespace(value="pkg:BACKEND", dist=SimpleNamespace(name="my-plugin"),
                            load=Mock(return_value=descriptor))
    discovered = Mock(return_value=[entry])
    monkeypatch.setattr(backends, "entry_points", discovered)
    monkeypatch.setattr(publication, "_dependencies", lambda extra: dict.fromkeys(extra, "1.0"))
    config = TrainConfig(task="train", backend="custom", adapter="lora", model=str(model),
                         dataset=str(dataset), output_dir=str(target))
    publication.publish_training(config)
    manifest = json.loads((target / "run-manifest.json").read_text())
    assert manifest["backend"] == "custom"
    assert manifest["backend_implementation"] == "pkg:BACKEND"
    assert manifest["dependencies"] == {"dependency": "1.0", "my-plugin": "1.0"}
    assert manifest["device"] == "plugin-device"
    assert manifest["artifact_kind"] == "model"
    assert manifest["reload_check"] == "passed"
    assert manifest["compatibility"]["backend"] == "custom"
    assert artifact.call_args.kwargs == {"strict_weights": True}
    discovered.assert_called_once_with(group="kettl.training_backends", name="custom")


@pytest.mark.parametrize("entries", [[], [Mock(), Mock()]])
def test_unknown_or_ambiguous_backend_fails_closed(monkeypatch, entries):
    monkeypatch.setattr(backends, "entry_points", Mock(return_value=entries))
    with pytest.raises(ValueError, match="not installed|multiple registrations"):
        backends.resolve_backend("custom")


def test_unsloth_uses_exact_revision_and_public_peft_adapter(monkeypatch):
    peft_settings = SimpleNamespace()
    model = SimpleNamespace(config=SimpleNamespace(model_type="qwen2"),
                            peft_config={"default": peft_settings})
    tokenizer = object()
    backend = Mock()
    backend.from_pretrained.return_value = model, tokenizer
    backend.get_peft_model.return_value = model
    monkeypatch.setitem(sys.modules, "unsloth", SimpleNamespace(FastLanguageModel=backend))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        float16="half", cuda=SimpleNamespace(is_available=lambda: True),
    ))
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(LoraConfig=Mock()))
    monkeypatch.setitem(sys.modules, "peft.utils.constants", SimpleNamespace(
        TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING={"qwen2": ["q_proj", "v_proj"]},
    ))
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=Mock(return_value=[{"text": "hello"}])))
    trl = SimpleNamespace(SFTTrainer=Mock(), SFTConfig=Mock())
    monkeypatch.setitem(sys.modules, "trl", trl)
    config = TrainConfig(task="train", model="org/base", model_revision="a" * 40,
                         dataset="org/data", backend="unsloth", adapter="lora", precision="fp16")
    UnslothTrainer(config).train()
    assert backend.from_pretrained.call_args.kwargs["use_exact_model_name"] is True
    assert backend.from_pretrained.call_args.kwargs["revision"] == config.model_revision
    assert (peft_settings.base_model_name_or_path, peft_settings.revision) == (config.model, config.model_revision)
    assert trl.SFTTrainer.call_args.kwargs["model"] is model
    assert trl.SFTTrainer.call_args.kwargs["peft_config"] is None
    assert trl.SFTConfig.call_args.kwargs["fp16"] is True


def test_mlx_uses_seeded_split_and_fuses_checkpoint(tmp_path, monkeypatch):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text('{"model_type":"qwen2"}')
    output = tmp_path / "staged"
    output.mkdir()
    rows = [{"prompt": str(i), "completion": " answer"} for i in range(5)]
    rows.append({"prompt": "0", "completion": " alternative"})
    monkeypatch.setattr(mlx, "load_training_dataset", lambda _: rows)
    python = sys.executable
    monkeypatch.setattr(mlx, "sys", SimpleNamespace(platform="darwin", executable=python))
    monkeypatch.setattr(mlx.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(mlx.shutil, "which", lambda _: python)
    monkeypatch.setattr(mlx, "_runtime_versions", lambda _: {"mlx-lm": "mock"})
    calls = []

    def run(executable, command):
        assert executable == python
        calls.append(command)
        if command[0] == "lora":
            data = Path(command[command.index("--data") + 1])
            train = {json.loads(line)["prompt"] for line in (data / "train.jsonl").read_text().splitlines()}
            valid = {json.loads(line)["prompt"] for line in (data / "valid.jsonl").read_text().splitlines()}
            assert train and valid and not train & valid
        else:
            fused = Path(command[command.index("--save-path") + 1])
            fused.mkdir()
            (fused / "config.json").write_text("{}")

    monkeypatch.setattr(mlx, "_run_mlx", run)
    config = TrainConfig(task="train", model=str(base), dataset="org/data", backend="mlx",
                         adapter="lora", max_steps=2, output_dir=str(output))
    trainer = mlx.MLXTrainer(config)
    trainer.on_device = Mock()
    trainer.train()
    trainer.on_device.assert_called_once_with("metal")
    assert [command[0] for command in calls] == ["lora", "fuse"]
    assert "--mask-prompt" in calls[0]
    manifest = json.loads((output / "backend-run.json").read_text())
    assert manifest["optimizer_steps"] == 2
    assert set(manifest["prepared_sha256"]) == {"train", "valid"}
    assert (output / "config.json").is_file()


@pytest.mark.parametrize("name", ["unsloth", "mlx"])
def test_backend_recipes_dry_run_without_hardware(name):
    result = CliRunner().invoke(app, ["train", "-c", f"configs/train-{name}.yaml", "--dry-run"])
    assert result.exit_code == 0, result.output
