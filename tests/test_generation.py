import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from typer.testing import CliRunner

from open_stack_llm.cli import app
from open_stack_llm.config.schemas import SynthConfig
from open_stack_llm.synth import synthesize

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("task", ["infer", "synth"])
def test_generation_cli(monkeypatch, tmp_path, task):
    monkeypatch.chdir(tmp_path)
    output = MagicMock()
    model = Mock()
    model.generate.return_value = output
    inputs = MagicMock()
    inputs.to.return_value = {"input_ids": SimpleNamespace(shape=(1, 5))}
    tokenizer = Mock(return_value=inputs)
    tokenizer.decode.return_value = "A generated answer."
    models = Mock()
    models.from_pretrained.return_value = model
    tokenizers = Mock()
    tokenizers.from_pretrained.return_value = tokenizer
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForCausalLM=models, AutoTokenizer=tokenizers,
    ))

    result = CliRunner().invoke(app, [task, "-c", str(CONFIGS / f"{task}.yaml")])
    assert result.exit_code == 0, result.output
    model.to.assert_called_once_with("cpu")
    model.eval.assert_called_once()
    output.__getitem__.assert_called_with((0, slice(5, None)))
    assert model.generate.call_args.kwargs["do_sample"] == (task == "synth")
    if task == "infer":
        assert result.output.strip() == "A generated answer."
    else:
        path = tmp_path / "outputs/synth.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert rows == [{"prompt": "Generate an arithmetic question.",
                         "completion": "A generated answer."}] * 3
        assert model.generate.call_count == 3
        assert model.generate.call_args.kwargs["temperature"] == 0.8


def test_failed_synthesis_preserves_output(tmp_path):
    target = tmp_path / "rows.jsonl"
    target.write_text("previous data", encoding="utf-8")
    config = SynthConfig(
        task="synth", model="tiny", prompt="Hello", count=2, output_file=str(target),
    )
    engine = Mock()
    engine.generate.side_effect = ["first row", RuntimeError("generation failed")]
    with pytest.raises(RuntimeError, match="generation failed"):
        synthesize(config, engine)
    assert target.read_text(encoding="utf-8") == "previous data"
    assert list(tmp_path.iterdir()) == [target]

