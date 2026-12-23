"""Opt-in offline integration test for the torchrun worker launch."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


@pytest.mark.skipif(os.environ.get("KETTL_DDP_CPU_SMOKE") != "1", reason="opt-in CPU distributed smoke")
def test_two_cpu_ranks_publish_one_adapter(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    base = tmp_path / "base"
    vocabulary = {"[UNK]": 0, "[PAD]": 1, "[BOS]": 2, "[EOS]": 3, "hello": 4, "there": 5}
    raw = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, model_input_names=["input_ids", "attention_mask"],
        unk_token="[UNK]", pad_token="[PAD]", bos_token="[BOS]", eos_token="[EOS]",
    )
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=len(vocabulary), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32,
        bos_token_id=2, eos_token_id=3, pad_token_id=1,
    ))
    model.save_pretrained(base)
    tokenizer.save_pretrained(base)
    (tmp_path / "train.jsonl").write_text('{"text":"hello there"}\n{"text":"there hello"}\n')
    recipe = dict(task="train", model="base", dataset="train.jsonl", use_cpu=True, adapter="lora",
                  max_steps=1, output_dir="published")
    (tmp_path / "train.yaml").write_text(yaml.safe_dump(recipe))
    (tmp_path / "launch.yaml").write_text(
        "task: launch\nrecipe: train.yaml\nprocesses_per_node: 2\ntimeout_seconds: 60\n",
    )
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "PYTHONPATH": src, "OMP_NUM_THREADS": "1", "HF_HUB_OFFLINE": "1",
           "HF_DATASETS_OFFLINE": "1", "HF_HOME": str(tmp_path / "cache")}
    log = tmp_path / "launch.log"
    try:
        with log.open("w", encoding="utf-8") as stream:
            result = subprocess.run([sys.executable, "-m", "kettl.cli", "launch", "-c", "launch.yaml"],
                                    cwd=tmp_path, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=180)
    except subprocess.TimeoutExpired:
        pytest.fail(log.read_text(encoding="utf-8", errors="replace"))
    assert result.returncode == 0, log.read_text(encoding="utf-8", errors="replace")
    target = tmp_path / "published"
    manifest = json.loads((target / "run-manifest.json").read_text())
    assert manifest["distributed"]["world_size"] == 2
    assert manifest["device"] == "cpu:0" or manifest["device"] == "cpu"
    assert manifest["status"] == "completed"
    assert (target / "adapter_model.safetensors").is_file()
