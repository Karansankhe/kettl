import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from kettl.cli import app
from kettl.config.schemas import TrainConfig
from kettl.trainers.sft import TRLTrainer

CONFIG = Path(__file__).resolve().parents[1] / "configs/train.yaml"


@pytest.mark.parametrize("dry_run", [True, False])
def test_tiny_cpu_training(monkeypatch, tmp_path, dry_run):
    monkeypatch.chdir(CONFIG.parents[1])
    dataset = object()
    load_dataset = Mock(return_value=dataset)
    lora_config = Mock()
    sft_config = Mock()
    trainer = Mock()
    build_trainer = Mock(return_value=trainer)
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(LoraConfig=lora_config))
    monkeypatch.setitem(sys.modules, "trl", SimpleNamespace(
        SFTTrainer=build_trainer, SFTConfig=sft_config,
    ))

    config = tmp_path / "train.yaml"
    config.write_text(
        CONFIG.read_text(encoding="utf-8") + f'\noutput_dir: "{(tmp_path / "artifact").as_posix()}"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr("kettl.trainers.publication.pin_training_inputs", lambda config: config)
    monkeypatch.setattr("kettl.trainers.publication.TransformersEngine", Mock())
    args = ["train", "-c", str(config)]
    if dry_run:
        args.append("--dry-run")
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    if dry_run:
        load_dataset.assert_not_called()
        build_trainer.assert_not_called()
        return

    load_dataset.assert_called_once_with(
        "json", data_files=str(Path("configs/tiny-train.jsonl")), split="train"
    )
    assert sft_config.call_args.kwargs["use_cpu"] is True
    lora_config.assert_called_once_with(task_type="CAUSAL_LM")
    build_trainer.assert_called_once_with(
        model="hf-internal-testing/tiny-random-LlamaForCausalLM",
        args=sft_config.return_value, train_dataset=dataset,
        peft_config=lora_config.return_value,
    )
    trainer.train.assert_called_once_with()
    trainer.save_model.assert_called_once_with(sft_config.call_args.kwargs["output_dir"])


def test_fp16_training_uses_trl_mixed_precision_for_full_epochs(monkeypatch):
    cuda_available = Mock(return_value=False)
    args = Mock()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=cuda_available),
    ))
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=Mock()))
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(LoraConfig=Mock()))
    monkeypatch.setitem(sys.modules, "trl", SimpleNamespace(SFTConfig=args, SFTTrainer=Mock()))
    runner = TRLTrainer(TrainConfig(
        task="train", model="org/base", dataset="org/data", adapter="lora",
        epochs=3, precision="fp16",
    ))
    with pytest.raises(RuntimeError, match="requires an available CUDA device"):
        runner.train()
    args.assert_not_called()
    cuda_available.return_value = True
    runner.train()
    assert args.call_args.kwargs["fp16"] is True
    assert args.call_args.kwargs["num_train_epochs"] == 3
    assert "max_steps" not in args.call_args.kwargs



