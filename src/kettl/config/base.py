from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator


class Config(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, str_strip_whitespace=True,
        str_min_length=1, allow_inf_nan=False,
    )


class GenerationConfig(Config):
    model: str
    revision: str | None = None
    max_input_chars: PositiveInt | None = None
    max_input_tokens: PositiveInt | None = None
    device: Literal["cpu", "cuda"] = "cpu"
    dtype: Literal["float32", "float16"] = "float32"
    chat: bool = False
    max_new_tokens: PositiveInt = 64
    temperature: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def validate_dtype(self) -> "GenerationConfig":
        if self.dtype == "float16" and self.device != "cuda":
            raise ValueError("Float16 generation requires device: cuda.")
        return self

