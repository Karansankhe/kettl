from typing import Annotated, Literal

from pydantic import Field, PositiveFloat, PositiveInt, model_validator


from .base import Config, GenerationConfig
from .distributed import LaunchConfig
from .artifacts import ExportConfig, ValidateArtifactsConfig
from .endpoints import ChatEndpointConfig
from .gates import CheckConfig
from .improve import ImproveConfig
from .patches import PatchCompareConfig, PatchConfig
from .training_data import TrainingDataConfig
from .workflows import BenchmarkConfig, CurateConfig, ToolSynthConfig


class PretrainingConfig(Config):
    source: Literal["checkpoint", "scratch"] = "checkpoint"
    sequence_length: int = Field(default=512, ge=2)


class TrainConfig(TrainingDataConfig):
    task: Literal["train"]
    model: str
    backend: str = Field(default="trl", pattern=r"^[a-z][a-z0-9_-]{0,63}$")
    backend_python: str | None = None
    model_revision: str | None = None
    seed: int = Field(default=42, ge=0, le=4294967295)
    max_steps: PositiveInt | None = None
    save_steps: PositiveInt | None = None
    resume_from: str | None = None
    method: Literal["sft", "dpo", "grpo", "distill", "pretrain"] = "sft"
    adapter: Literal["none", "lora", "qlora"] = "none"
    use_cpu: bool = False
    precision: Literal["float32", "fp16"] = "float32"
    modality: Literal["text", "vision"] = "text"
    teacher: GenerationConfig | None = None
    pretraining: PretrainingConfig | None = None
    grpo_generations: int = Field(default=2, ge=2)
    grpo_max_completion_length: PositiveInt = 64
    dpo_beta: PositiveFloat = 0.1
    epochs: PositiveInt = 1
    batch_size: PositiveInt = 1
    learning_rate: PositiveFloat = 0.00002
    output_dir: str = "outputs/train"


    @model_validator(mode="after")
    def validate_device(self) -> "TrainConfig":
        if (self.method == "pretrain") != (self.pretraining is not None):
            raise ValueError("A pretraining block is required exactly when method is pretrain.")
        if self.pretraining and self.pretraining.source == "scratch" and self.adapter != "none":
            raise ValueError("Pre-training from scratch requires adapter: none.")
        if (self.method == "distill") != (self.teacher is not None):
            raise ValueError("A teacher is required exactly when method is distill.")
        if self.modality == "vision" and (self.method != "sft" or self.adapter != "none"):
            raise ValueError("Vision training currently supports full-model SFT.")
        if self.adapter == "qlora" and self.use_cpu:
            raise ValueError("QLoRA requires CUDA. Set use_cpu to false.")
        if self.precision == "fp16" and self.use_cpu:
            raise ValueError("FP16 mixed-precision training requires CUDA. Set use_cpu to false.")
        if self.backend != "trl" and self.resume_from is not None:
            raise ValueError("resume_from currently requires the trl backend.")
        if self.backend_python is not None and self.backend != "mlx":
            raise ValueError("backend_python is currently available only for the mlx backend.")
        if self.backend in {"unsloth", "mlx"} and (self.method != "sft" or self.modality != "text"):
            raise ValueError(f"The {self.backend} backend currently supports text SFT.")
        if self.backend == "unsloth" and (self.adapter != "lora" or self.precision != "fp16"):
            raise ValueError("The unsloth backend requires adapter: lora and precision: fp16.")
        if self.backend == "mlx" and (
            self.adapter != "lora" or self.precision != "float32" or self.use_cpu or self.save_steps is not None
        ):
            raise ValueError("The mlx backend requires LoRA, native precision, and the default device and save schedule.")
        return self



class JudgeConfig(GenerationConfig):
    rubric: str | None = None
    criteria: dict[str, Annotated[str, Field(min_length=1)]] | None = None

    @model_validator(mode="after")
    def validate_criteria(self) -> "JudgeConfig":
        if bool(self.rubric) == bool(self.criteria):
            raise ValueError("Supply either a rubric or a nonempty criteria mapping.")
        return self


class EvalConfig(Config):
    task: Literal["eval"]
    dataset: str
    predictions_file: str | None = None
    max_records: PositiveInt | None = None
    metric: str = "exact_match"
    schema_file: str | None = None
    judge: JudgeConfig | None = None
    prediction_model: GenerationConfig | None = None
    calibrate: bool = False
    error_policy: Literal["fail", "skip"] = "fail"

    @model_validator(mode="after")
    def validate_judge(self) -> "EvalConfig":
        if self.calibrate and self.judge is None:
            raise ValueError("Calibration requires an LLM judge.")
        if (self.metric == "llm_judge") != (self.judge is not None):
            raise ValueError("A judge config is required exactly when metric is llm_judge.")
        return self


class InferConfig(GenerationConfig):
    endpoint: ChatEndpointConfig | None = None
    task: Literal["infer"]
    error_policy: Literal["fail", "skip"] = "fail"
    prompt: str


    @model_validator(mode="after")
    def validate_endpoint_limits(self) -> "InferConfig":
        if self.endpoint is not None and self.dtype != "float32":
            raise ValueError("Hosted inference dtype is configured on the endpoint.")
        if self.endpoint is not None and (self.max_input_tokens is not None or self.revision is not None):
            raise ValueError("Hosted inference supports max_input_chars. Model revisions are set by the endpoint.")
        return self


class SynthConfig(GenerationConfig):
    task: Literal["synth"]
    prompt: str | None = None
    prompts: list[Annotated[str, Field(min_length=1)]] | None = None
    error_policy: Literal["fail", "skip"] = "fail"
    count: PositiveInt = 1
    max_records: PositiveInt | None = None
    output_file: str = "outputs/synth.jsonl"

    @model_validator(mode="after")
    def validate_prompts(self) -> "SynthConfig":
        if bool(self.prompt) == bool(self.prompts):
            raise ValueError("Supply either prompt or a nonempty prompts list.")
        return self


class ServeConfig(Config):
    task: Literal["serve"]
    engine: Literal["vllm", "sglang", "llama.cpp"]
    model: str = Field(pattern=r"^[^-]")
    port: int = Field(default=8000, ge=1, le=65535)
    alias: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._/-]*$")
    gguf_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    context_size: int | None = Field(default=None, ge=128)
    gpu_layers: int | None = Field(default=None, ge=-1)

    @model_validator(mode="after")
    def validate_gguf(self) -> "ServeConfig":
        if self.engine == "llama.cpp":
            if not self.model.lower().endswith(".gguf") or self.alias is None:
                raise ValueError("llama.cpp serving requires a local GGUF model path and an alias.")
        elif any(value is not None for value in (self.alias, self.gguf_sha256, self.context_size, self.gpu_layers)):
            raise ValueError("These serving options apply only to llama.cpp.")
        return self


class DeployConfig(Config):
    task: Literal["deploy"]
    name: str
    model: str
    revision: str | None = None
    namespace: str | None = None
    accelerator: Literal["cpu", "gpu"]
    instance_type: str
    instance_size: str
    region: str
    vendor: str
    min_replica: int = Field(default=1, ge=0)
    max_replica: PositiveInt = 1
    wait_timeout_seconds: PositiveInt | None = None

    @model_validator(mode="after")
    def validate_replicas(self) -> "DeployConfig":
        if self.min_replica > self.max_replica:
            raise ValueError("min_replica cannot exceed max_replica.")
        return self


TaskConfig = Annotated[
    TrainConfig | EvalConfig | InferConfig | SynthConfig | ServeConfig | DeployConfig
    | BenchmarkConfig | CheckConfig | CurateConfig | ExportConfig | ImproveConfig | LaunchConfig | ToolSynthConfig
    | PatchCompareConfig | PatchConfig | ValidateArtifactsConfig,
    Field(discriminator="task"),
]
