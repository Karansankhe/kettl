from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt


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
    chat: bool = False
    max_new_tokens: PositiveInt = 64
    temperature: float = Field(default=0.0, ge=0)

