import os

from ..config.schemas import TrainConfig
from ..core import BaseTrainer
from .data import load_training_dataset


def _quantized_model_kwargs() -> dict:
    try:
        import bitsandbytes  # noqa: F401
        import torch
        from transformers import BitsAndBytesConfig
    except ImportError as exc:
        raise RuntimeError('Install the qlora extra to enable bitsandbytes support.') from exc

    if not torch.cuda.is_available():
        raise RuntimeError("QLoRA requires a CUDA-enabled PyTorch installation and GPU.")
    device = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.device_count() <= device or device < 0:
        raise RuntimeError(f"CUDA device {device} is unavailable.")
    return {
        "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float32,
        ),
        "device_map": {"": device},
    }


class TRLTrainer(BaseTrainer):
    def __init__(self, config: TrainConfig, training_options: dict | None = None) -> None:
        self.config = config
        self.training_options = training_options or {}

    def _optimized_model(self):
        return None

    def train(self) -> None:
        config = self.config
        if config.precision == "fp16":
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError('Training requires pip install "kettl[train]".') from exc

            if not torch.cuda.is_available():
                raise RuntimeError("FP16 mixed-precision training requires an available CUDA device.")
        # Optional backends can patch Transformers before TRL and PEFT are imported.
        optimized_model = self._optimized_model()
        try:
            from peft import LoraConfig
            import trl

            if self.config.method == "dpo":
                args_type, trainer_type = trl.DPOConfig, trl.DPOTrainer
            elif self.config.method == "grpo":
                args_type, trainer_type = trl.GRPOConfig, trl.GRPOTrainer
            else:
                args_type, trainer_type = trl.SFTConfig, trl.SFTTrainer
        except ImportError as exc:
            raise RuntimeError('Training requires pip install "kettl[train]".') from exc

        options = self.training_options.copy()
        adapter_options = {}
        trainer_options = {}
        if config.method == "dpo":
            options["beta"] = config.dpo_beta
        if config.adapter == "qlora" and optimized_model is None:
            options["model_init_kwargs"] = _quantized_model_kwargs()
            adapter_options["target_modules"] = "all-linear"

        dataset = load_training_dataset(config)
        if config.max_steps is not None:
            options["max_steps"] = config.max_steps
        if config.save_steps is not None:
            options["save_steps"] = config.save_steps

        if config.method == "grpo":
            from .extended import exact_reward, validate_reference_rows

            validate_reference_rows(dataset)
            options.update(
                num_generations=config.grpo_generations,
                steps_per_generation=config.grpo_generations,
                max_completion_length=config.grpo_max_completion_length,
            )
            trainer_options["reward_funcs"] = exact_reward
        elif config.method == "distill":
            from .extended import distill_responses

            dataset = distill_responses(config, dataset)
        elif config.pretraining is not None:
            from .pretraining import raw_text_dataset

            dataset = raw_text_dataset(dataset)
            options.update(max_length=config.pretraining.sequence_length, completion_only_loss=False)
        elif config.modality == "vision":
            from .extended import prepare_vision_dataset

            dataset = prepare_vision_dataset(dataset)
            options.update(max_length=None, remove_unused_columns=False)

        model = config.model
        if optimized_model is not None:
            model, trainer_options["processing_class"] = optimized_model
        elif config.pretraining is not None and config.pretraining.source == "scratch":
            from .pretraining import initialize_from_scratch

            model, trainer_options["processing_class"] = initialize_from_scratch(config)
        elif config.model_revision is not None:
            from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

            if config.modality == "vision":
                model_class, processor = AutoModelForImageTextToText, AutoProcessor
            else:
                model_class, processor = AutoModelForCausalLM, AutoTokenizer
            init_kwargs = options.pop("model_init_kwargs", {})
            model = model_class.from_pretrained(config.model, revision=config.model_revision, **init_kwargs)
            trainer_options["processing_class"] = processor.from_pretrained(
                config.model, revision=config.model_revision,
            )
            adapter_options["revision"] = config.model_revision

        args = args_type(
            output_dir=config.output_dir,
            num_train_epochs=config.epochs,
            per_device_train_batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            seed=config.seed,
            data_seed=config.seed,
            use_cpu=config.use_cpu,
            bf16=False,
            fp16=config.precision == "fp16",
            gradient_checkpointing=config.adapter == "qlora",
            report_to="none",
            **options,
        )
        adapter = None
        if config.adapter != "none" and optimized_model is None:
            adapter = LoraConfig(task_type="CAUSAL_LM", **adapter_options)
        trainer = trainer_type(
            model=model, args=args, train_dataset=dataset, peft_config=adapter, **trainer_options,
        )
        if self.on_device is not None:
            self.on_device(str(trainer.args.device))
        if config.resume_from is None:
            trainer.train()
        else:
            trainer.train(resume_from_checkpoint=config.resume_from)
        trainer.save_model(config.output_dir)


class SFTTrainer(TRLTrainer):
    def __init__(self, config: TrainConfig) -> None:
        if config.method != "sft":
            raise ValueError("SFTTrainer requires method=sft.")
        super().__init__(config)
