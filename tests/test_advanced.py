import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from open_stack_llm.cli import app
from open_stack_llm.config.schemas import JudgeConfig
from open_stack_llm.evals.judge import LLMJudge

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("method,adapter", [("dpo", "lora"), ("sft", "qlora"), ("dpo", "qlora")])
def test_training_routes(monkeypatch, tmp_path, method, adapter):
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("LOCAL_RANK", "0")
    trainer = Mock()
    args_type = Mock()
    trainer_type = Mock(return_value=trainer)
    lora = Mock()
    quantize = Mock()
    torch = SimpleNamespace(cuda=SimpleNamespace(
        is_available=lambda: True, device_count=lambda: 1,
    ), float32="float32")
    modules = {
        "trl": SimpleNamespace(**{f"{method.upper()}Config": args_type,
                                 f"{method.upper()}Trainer": trainer_type}),
        "datasets": SimpleNamespace(load_dataset=Mock()),
        "peft": SimpleNamespace(LoraConfig=lora),
        "bitsandbytes": SimpleNamespace(),
        "torch": torch,
        "transformers": SimpleNamespace(BitsAndBytesConfig=quantize),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    dataset = "tiny-dpo" if method == "dpo" else "tiny-train"
    config = tmp_path / "train.yaml"
    config.write_text(
        f"task: train\nmodel: tiny\ndataset: configs/{dataset}.jsonl\n"
        f"method: {method}\nadapter: {adapter}\n", encoding="utf-8",
    )
    with config.open("a", encoding="utf-8") as handle:
        handle.write(f'output_dir: "{(tmp_path / "artifact").as_posix()}"\n')
    monkeypatch.setattr("open_stack_llm.trainers.publication.pin_training_inputs", lambda config: config)
    monkeypatch.setattr("open_stack_llm.trainers.publication.TransformersEngine", Mock())
    result = CliRunner().invoke(app, ["train", "-c", str(config)])
    assert result.exit_code == 0, result.output
    args = args_type.call_args.kwargs
    if method == "dpo":
        assert args["beta"] == 0.1
    if adapter == "qlora":
        assert args["gradient_checkpointing"]
        assert args["model_init_kwargs"]["device_map"] == {"": 0}
        assert args["model_init_kwargs"]["quantization_config"] is quantize.return_value
        assert quantize.call_args.kwargs["bnb_4bit_quant_type"] == "nf4"
        assert lora.call_args.kwargs["target_modules"] == "all-linear"
    trainer_type.assert_called_once()
    trainer.train.assert_called_once_with()
    trainer.save_model.assert_called_once_with(args["output_dir"])


def test_judge_cli(monkeypatch):
    monkeypatch.chdir(ROOT)
    engine = Mock()
    engine.generate.side_effect = ["1", "0"]
    factory = Mock(return_value=engine)
    monkeypatch.setattr("open_stack_llm.evals.judge.TransformersEngine", factory)
    result = CliRunner().invoke(app, ["eval", "-c", "configs/judge.yaml"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {"count": 2, "metric": "llm_judge", "score": 0.5}
    factory.assert_called_once()
    assert '"reference": "four"' in engine.generate.call_args_list[0].args[0]


def test_invalid_judge_output():
    engine = Mock()
    engine.generate.return_value = "1 because it matches"
    judge = LLMJudge(JudgeConfig(model="tiny", rubric="Match the reference"), engine)
    with pytest.raises(ValueError, match="exactly 0 or 1"):
        judge({"prediction": "four"})



