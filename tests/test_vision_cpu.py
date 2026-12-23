"""Real vision SFT smoke test, enabled by the optional vision extra."""
import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from open_stack_llm.cli import app


def test_vision_sft_cpu(tmp_path, monkeypatch):
    pytest.importorskip("PIL")
    torch = pytest.importorskip("torch")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import (
        CLIPImageProcessor, CLIPVisionConfig, LlamaConfig, LlavaConfig,
        LlavaForConditionalGeneration, LlavaProcessor, PreTrainedTokenizerFast,
    )

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "dataset-cache"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    torch.manual_seed(4)
    vocab = {token: i for i, token in enumerate(["[UNK]", "[PAD]", "[EOS]", "[BOS]", "<image>", "red"])}
    raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]",
        bos_token="[BOS]", additional_special_tokens=["<image>"],
        model_input_names=["input_ids", "attention_mask"],
    )
    processor = LlavaProcessor(
        image_processor=CLIPImageProcessor(do_resize=False, do_center_crop=False),
        tokenizer=tokenizer, patch_size=4, vision_feature_select_strategy="default",
        num_additional_image_tokens=1,
    )
    model = LlavaForConditionalGeneration(LlavaConfig(
        vision_config=CLIPVisionConfig(
            hidden_size=16, intermediate_size=32, num_hidden_layers=2,
            num_attention_heads=2, image_size=8, patch_size=4,
        ),
        text_config=LlamaConfig(
            vocab_size=len(vocab), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32,
            pad_token_id=1, eos_token_id=2, bos_token_id=3,
        ),
        image_token_index=4, image_seq_length=4,
    ))
    base = tmp_path / "base"
    model.save_pretrained(base)
    processor.save_pretrained(base)
    image = Path(__file__).resolve().parents[1] / "configs" / "tiny-red.png"
    dataset = tmp_path / "images.jsonl"
    dataset.write_text(
        json.dumps({"images": [str(image)], "text": "<image> red"}) + "\n", encoding="utf-8",
    )
    target = tmp_path / "trained"
    recipe = tmp_path / "vision.yaml"
    recipe.write_text(yaml.safe_dump(dict(
        task="train", modality="vision", model=str(base), use_cpu=True,
        dataset=str(dataset), output_dir=str(target),
    )), encoding="utf-8")
    result = CliRunner().invoke(app, ["train", "-c", str(recipe)], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    assert (target / "model.safetensors").is_file()
    manifest = json.loads((target / "run-manifest.json").read_text(encoding="utf-8"))
    assert manifest["reload_check"] == "passed"
