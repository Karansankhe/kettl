import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from open_stack_llm.cli import app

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
    monkeypatch.setattr("open_stack_llm.trainers.publication.pin_training_inputs", lambda config: config)
    monkeypatch.setattr("open_stack_llm.trainers.publication.TransformersEngine", Mock())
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



