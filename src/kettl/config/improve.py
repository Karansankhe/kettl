from typing import Annotated, Literal

from pydantic import Field, PositiveInt, StringConstraints, model_validator

from .base import Config, GenerationConfig


class ImproveConfig(Config):
    task: Literal["improve"]
    predictions: str
    held_out: str
    training: str
    output_dir: str
    max_rows: PositiveInt = 20_000
    max_patterns: int = Field(default=10, ge=1, le=100)
    examples_per_label: int = Field(default=4, ge=1, le=20)
    text_marker: Annotated[str, StringConstraints(strip_whitespace=False)] | None = None
    text_suffix: Annotated[str, StringConstraints(strip_whitespace=False)] | None = None
    generator: GenerationConfig | None = None
    samples_per_pattern: int = Field(default=2, ge=1, le=10)

    @model_validator(mode="after")
    def validate_template(self) -> "ImproveConfig":
        if bool(self.text_marker) != bool(self.text_suffix):
            raise ValueError("Set both text_marker and text_suffix for wrapped prompts.")
        return self
