import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from open_stack_llm.config.schemas import InferConfig
from open_stack_llm.inference.local import TransformersEngine


@pytest.mark.parametrize("saved_tokenizer", [True, False])
def test_adapter_uses_base_weights_and_correct_tokenizer(monkeypatch, tmp_path, saved_tokenizer):
    (tmp_path / "adapter_config.json").touch()
    if saved_tokenizer:
        (tmp_path / "tokenizer_config.json").touch()

    metadata = Mock()
    metadata.from_pretrained.return_value = SimpleNamespace(
        base_model_name_or_path="org/base", revision="pinned-revision",
    )
    adapter, base, tokenizer = Mock(), Mock(), Mock()
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftConfig=metadata, PeftModel=adapter))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForCausalLM=base, AutoTokenizer=tokenizer,
    ))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())

    path = str(tmp_path)
    TransformersEngine(InferConfig(task="infer", model=path, prompt="Hello"))

    base.from_pretrained.assert_called_once_with("org/base", revision="pinned-revision")
    if saved_tokenizer:
        tokenizer.from_pretrained.assert_called_once_with(path)
    else:
        tokenizer.from_pretrained.assert_called_once_with("org/base", revision="pinned-revision")
    adapter.from_pretrained.assert_called_once_with(base.from_pretrained.return_value, path)
    adapter.from_pretrained.return_value.to.assert_called_once_with("cpu")
    adapter.from_pretrained.return_value.eval.assert_called_once_with()

