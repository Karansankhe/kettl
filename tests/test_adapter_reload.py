import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kettl.config.schemas import InferConfig
from kettl.inference.local import TransformersEngine


@pytest.mark.parametrize("saved_tokenizer", [True, False])
@pytest.mark.parametrize("fp16", [False, True])
def test_adapter_uses_base_weights_and_correct_tokenizer(monkeypatch, tmp_path, saved_tokenizer, fp16):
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
    dtype = object()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        float16=dtype, cuda=SimpleNamespace(is_available=lambda: fp16),
    ))

    path = str(tmp_path)
    device = "cuda" if fp16 else "cpu"
    TransformersEngine(InferConfig(
        task="infer", model=path, prompt="Hello", device=device,
        dtype="float16" if fp16 else "float32",
    ))

    model_options = {"dtype": dtype} if fp16 else {}
    base.from_pretrained.assert_called_once_with("org/base", revision="pinned-revision", **model_options)
    if saved_tokenizer:
        tokenizer.from_pretrained.assert_called_once_with(path)
    else:
        tokenizer.from_pretrained.assert_called_once_with("org/base", revision="pinned-revision")
    adapter_options = {"autocast_adapter_dtype": False} if fp16 else {}
    adapter.from_pretrained.assert_called_once_with(base.from_pretrained.return_value, path, **adapter_options)
    adapter.from_pretrained.return_value.to.assert_called_once_with(device)
    adapter.from_pretrained.return_value.eval.assert_called_once_with()

