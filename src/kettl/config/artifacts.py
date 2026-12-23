from typing import Annotated, Literal

from pydantic import Field, PositiveInt, model_validator

from .base import Config
from .endpoints import ValidationEndpointConfig

Commit = Annotated[str, Field(pattern=r"^[0-9a-fA-F]{40}$")]


class ExportConfig(Config):
    task: Literal["export"]
    adapter: str | None = None
    checkpoint: str | None = None
    base_model: str | None = None
    base_revision: Commit | None = None
    converter: str
    converter_python: str | None = None
    quantizer: str = "llama-quantize"
    quantization: Literal["Q4_K_M", "Q5_K_M", "Q8_0"] = "Q4_K_M"
    timeout_seconds: PositiveInt = 1800
    output_dir: str

    @model_validator(mode="after")
    def validate_source(self) -> "ExportConfig":
        if (self.adapter is None) == (self.checkpoint is None):
            raise ValueError("Specify exactly one export source: adapter or checkpoint.")
        if (self.checkpoint is not None) != (self.base_model is not None):
            raise ValueError("Specify base_model for a full checkpoint export.")
        return self


class ValidateArtifactsConfig(Config):
    task: Literal["validate-artifacts"]
    bundle: str
    dataset: str
    dataset_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    metric: Literal["exact_match", "label_exact_match", "json_schema"] = "exact_match"
    schema_file: str | None = None
    labels_file: str | None = None
    slices_file: str | None = None
    prompt_prefix: str | None = None
    output_dir: str
    max_records: PositiveInt = 1000
    max_input_chars: PositiveInt = 8192
    max_new_tokens: PositiveInt = 64
    context_size: int = Field(default=2048, ge=128)
    threads: PositiveInt = 4
    transformers_device: Literal["cpu", "cuda"] = "cpu"
    llama_gpu_layers: int = Field(default=0, ge=-1)
    endpoint: ValidationEndpointConfig | None = None
    endpoint_only: bool = False

    @model_validator(mode="after")
    def validate_suite(self) -> "ValidateArtifactsConfig":
        if (self.metric == "json_schema") != (self.schema_file is not None):
            raise ValueError("Supply schema_file exactly when metric is json_schema.")
        if (self.metric == "label_exact_match") != (self.labels_file is not None):
            raise ValueError("Supply labels_file exactly when metric is label_exact_match.")
        if self.max_new_tokens >= self.context_size:
            raise ValueError("max_new_tokens must be smaller than context_size.")
        if self.endpoint_only and self.endpoint is None:
            raise ValueError("endpoint_only requires an endpoint configuration.")
        return self
