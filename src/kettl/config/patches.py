from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, model_validator

from .base import Config

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class PatchConfig(Config):
    task: Literal["patch"]
    base: str
    patch: str
    output_dir: str | None = None


class PatchProvenance(Config):
    editor: str
    objective: str
    editor_version: str | None = None


class PatchManifest(Config):
    schema_version: Literal[1]
    base_sha256: Sha256
    tensors_sha256: Sha256
    operation: Literal["replace", "add"]
    provenance: PatchProvenance


class PatchAttempt(Config):
    report: str | None = None
    failure: str | None = None
    elapsed_seconds: FiniteFloat = Field(gt=0)
    cost: FiniteFloat = Field(ge=0)

    @model_validator(mode="after")
    def validate_result(self) -> "PatchAttempt":
        if (self.report is None) == (self.failure is None):
            raise ValueError("An attempt requires either a validation report or a failure description.")
        return self


class PatchCandidate(Config):
    method: Literal["prompt", "lora", "weight_patch"]
    attempts: list[PatchAttempt] = Field(min_length=1)


class PatchCompareConfig(Config):
    task: Literal["compare-patches"]
    gate: str
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    candidates: list[PatchCandidate] = Field(min_length=2)
    output_dir: str

    @model_validator(mode="after")
    def validate_methods(self) -> "PatchCompareConfig":
        methods = [candidate.method for candidate in self.candidates]
        if len(methods) != len(set(methods)) or not {"lora", "weight_patch"} <= set(methods):
            raise ValueError("The comparison requires one LoRA arm and one weight patch arm.")
        return self
