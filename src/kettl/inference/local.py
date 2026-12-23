from pathlib import Path

from ..config.schemas import GenerationConfig
from ..core import BaseInferenceEngine
from ..limits import enforce_limit


class TransformersEngine(BaseInferenceEngine):
    def __init__(self, config: GenerationConfig, *, strict_weights: bool = False) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Generation dependencies are missing. Reinstall kettl with its dependencies.") from exc

        self.config = config
        self.torch = torch
        model_options = {}
        if config.dtype == "float16":
            if not torch.cuda.is_available():
                raise RuntimeError("Float16 generation requires an available CUDA device.")
            model_options["dtype"] = torch.float16
        artifact = Path(config.model)
        if (artifact / "adapter_config.json").is_file():
            try:
                from peft import PeftConfig, PeftModel
            except ImportError as exc:
                raise RuntimeError(
                    "PEFT is missing. Reinstall kettl with its dependencies."
                ) from exc

            adapter = PeftConfig.from_pretrained(config.model)
            base = adapter.base_model_name_or_path
            if not base:
                raise ValueError(f"Adapter {artifact} has no base model in adapter_config.json.")
            base_options = {"revision": adapter.revision} if adapter.revision else {}
            tokenizer_source = config.model if (artifact / "tokenizer_config.json").is_file() else base
            tokenizer_options = base_options if tokenizer_source == base else {}
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, **tokenizer_options)
            base_model = AutoModelForCausalLM.from_pretrained(base, **base_options, **model_options)
            adapter_options = {"autocast_adapter_dtype": False} if model_options else {}
            self.model = PeftModel.from_pretrained(base_model, config.model, **adapter_options)
        else:
            options = {"revision": config.revision} if config.revision is not None else {}
            self.tokenizer = AutoTokenizer.from_pretrained(config.model, **options)
            if strict_weights:
                self.model, info = AutoModelForCausalLM.from_pretrained(
                    config.model, **options, **model_options, output_loading_info=True,
                )
                if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
                    raise ValueError("The checkpoint weights do not match its Transformers architecture.")
            else:
                self.model = AutoModelForCausalLM.from_pretrained(config.model, **options, **model_options)
        self.model.to(config.device)
        self.model.eval()

    def generate(self, prompt: str) -> str:
        enforce_limit("Prompt characters", len(prompt), self.config.max_input_chars)
        if self.config.chat:
            inputs = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True, return_dict=True, return_tensors="pt",
            )
        else:
            inputs = self.tokenizer(prompt, return_tensors="pt")
        if self.config.max_input_tokens is not None:
            enforce_limit("Prompt tokens", inputs["input_ids"].shape[-1], self.config.max_input_tokens)
        inputs = inputs.to(self.config.device)
        options = {"max_new_tokens": self.config.max_new_tokens,
                   "do_sample": self.config.temperature > 0}
        if options["do_sample"]:
            options["temperature"] = self.config.temperature
        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, **options)
        completion = generated[0, inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(completion, skip_special_tokens=True)
