"""Optional real-backend smoke test. The tiny checkpoint is built offline."""
import json
import os

import pytest
import yaml
from typer.testing import CliRunner

from kettl.cli import app


def test_cpu_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf-cache"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf-cache" / "datasets"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    if os.environ.get("OPEN_STACK_REQUIRE_REAL_BACKENDS") != "1":
        for dependency in ("trl", "peft", "torch"):
            pytest.importorskip(dependency)
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    monkeypatch.chdir(tmp_path)
    torch.manual_seed(7)
    vocabulary = ["[UNK]", "[PAD]", "[BOS]", "[EOS]", "two", "four", "plus", "equals", "."]
    raw = Tokenizer(WordLevel({word: i for i, word in enumerate(vocabulary)}, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        model_input_names=["input_ids", "attention_mask"],
        tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]",
        bos_token="[BOS]", eos_token="[EOS]",
    )
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=len(vocabulary), hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=32, bos_token_id=2, eos_token_id=3, pad_token_id=1,
    ))
    base = tmp_path / "base"
    model.generation_config.suppress_tokens = [0, 1, 2, 3]
    model.save_pretrained(base)
    tokenizer.save_pretrained(base)
    runner = CliRunner()

    def run(task, **settings):
        path = tmp_path / f"{task}.yaml"
        path.write_text(yaml.safe_dump(dict(task=task, **settings)), encoding="utf-8")
        result = runner.invoke(app, [task, "-c", str(path)], catch_exceptions=False)
        assert result.exit_code == 0, result.output
        return result.output

    run("synth", model=str(base), prompt="two plus two equals", count=1,
        temperature=0.8, max_new_tokens=3, output_file="train.jsonl")
    run("train", model=str(base), dataset="train.jsonl", use_cpu=True,
        adapter="lora", output_dir="adapter")
    assert (tmp_path / "adapter" / "adapter_model.safetensors").is_file()
    manifest = json.loads((tmp_path / "adapter" / "run-manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["reload_check"] == "passed"
    assert manifest["artifact_kind"] == "peft_adapter"
    assert manifest["config"]["output_dir"] == "adapter"
    assert len(manifest["dataset_sha256"]) == 64
    prediction = run("infer", model="adapter", prompt="two plus two equals", max_new_tokens=3)
    (tmp_path / "predictions.jsonl").write_text(
        json.dumps({"prediction": prediction.strip()}) + "\n", encoding="utf-8",
    )
    (tmp_path / "schema.json").write_text('{"type": "string"}', encoding="utf-8")
    report = run("eval", dataset="predictions.jsonl", metric="json_schema", schema_file="schema.json")
    assert json.loads(report)["score"] == 1.0

    (tmp_path / "reference.jsonl").write_text(
        '{"prompt":"two plus two equals","reference":"four"}\n', encoding="utf-8",
    )
    run("train", model=str(base), dataset="reference.jsonl", use_cpu=True,
        method="grpo", grpo_max_completion_length=3, output_dir="grpo")
    run("train", model=str(base), dataset="reference.jsonl", use_cpu=True,
        method="distill", teacher={"model": str(base), "max_new_tokens": 3},
        output_dir="distill")
    for method in ("grpo", "distill"):
        artifact = tmp_path / method
        assert (artifact / "model.safetensors").is_file()
        manifest = json.loads((artifact / "run-manifest.json").read_text(encoding="utf-8"))
        assert manifest["reload_check"] == "passed"

    # Interrupt at the first on-disk checkpoint, then resume into a fresh destination.
    from transformers import TrainerCallback
    from trl import SFTTrainer

    class InterruptAfterSave(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if state.global_step == 1:
                raise KeyboardInterrupt

    original_train = SFTTrainer.train

    def interrupt(self, *args, **kwargs):
        self.add_callback(InterruptAfterSave())
        return original_train(self, *args, **kwargs)

    resume_settings = dict(
        model=str(base), dataset="train.jsonl", use_cpu=True, max_steps=2, save_steps=1,
    )
    from kettl.config.schemas import TrainConfig
    from kettl.trainers.publication import publish_training

    with monkeypatch.context() as patch:
        patch.setattr(SFTTrainer, "train", interrupt)
        with pytest.raises(KeyboardInterrupt):
            publish_training(TrainConfig(task="train", output_dir="interrupted", **resume_settings))
    staging = next(tmp_path.glob(".interrupted.*/run-manifest.json")).parent
    assert json.loads((staging / "run-manifest.json").read_text())["status"] == "interrupted"
    checkpoint = staging / "checkpoint-1"
    run("train", output_dir="resumed", resume_from=str(checkpoint), **resume_settings)
    resumed = json.loads((tmp_path / "resumed" / "run-manifest.json").read_text())
    assert resumed["resumed_from_step"] == 1
    assert resumed["status"] == "completed"
    assert checkpoint.is_dir()
    assert not (tmp_path / "interrupted").exists()



    # Continued pre-training updates existing weights on raw text.
    from safetensors.torch import load_file

    corpus = tmp_path / "corpus.txt"
    corpus.write_text("two plus two equals four.\nfour plus two.\n", encoding="utf-8")
    run("train", method="pretrain", pretraining={"source": "checkpoint", "sequence_length": 16},
        model=str(base), dataset=str(corpus), use_cpu=True, max_steps=1, output_dir="continued")
    start = load_file(base / "model.safetensors")
    end = load_file(tmp_path / "continued" / "model.safetensors")
    assert any(not torch.equal(start[key], end[key]) for key in start)

    # The scratch template intentionally has tokenizer and config, without weights.
    template = tmp_path / "template"
    model.config.save_pretrained(template)
    tokenizer.save_pretrained(template)
    assert not (template / "model.safetensors").exists()
    run("train", method="pretrain", pretraining={"source": "scratch", "sequence_length": 16},
        model=str(template), dataset=str(corpus), use_cpu=True, max_steps=1, output_dir="scratch")
    for name in ("continued", "scratch"):
        artifact = tmp_path / name
        assert (artifact / "model.safetensors").is_file()
        manifest = json.loads((artifact / "run-manifest.json").read_text())
        assert manifest["status"] == "completed"
        assert manifest["reload_check"] == "passed"
