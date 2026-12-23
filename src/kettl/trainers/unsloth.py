from .sft import TRLTrainer


class UnslothTrainer(TRLTrainer):
    """Use Unsloth's model and LoRA kernels with Kettl's existing TRL SFT path."""

    def _optimized_model(self):
        import torch

        try:
            from unsloth import FastLanguageModel
        except ImportError as exc:
            raise RuntimeError("Install an Unsloth build compatible with Kettl's training dependencies.") from exc
        from peft.utils.constants import TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING

        config = self.config
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=config.model, revision=config.model_revision, use_exact_model_name=True,
            max_seq_length=1024, dtype=torch.float16, load_in_4bit=False, trust_remote_code=False,
        )
        targets = TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING.get(model.config.model_type)
        if not targets:
            raise ValueError("The model has no default PEFT LoRA targets for the Unsloth backend.")
        model = FastLanguageModel.get_peft_model(
            model, target_modules=targets, r=8, lora_alpha=8, lora_dropout=0,
            bias="none", use_gradient_checkpointing=False, random_state=config.seed,
        )
        adapter = model.peft_config["default"]
        adapter.base_model_name_or_path = config.model
        adapter.revision = config.model_revision
        return model, tokenizer
