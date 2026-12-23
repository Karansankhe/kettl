from typing import Annotated, Literal

from pydantic import Field, PositiveInt

from .base import Config, GenerationConfig


class BenchmarkConfig(Config):
    task: Literal["benchmark"]
    model: str = Field(pattern=r"^[^,]+$")
    tasks: list[Annotated[str, Field(pattern=r"^[a-zA-Z0-9_][a-zA-Z0-9_.@-]*$")]] = Field(min_length=1)
    device: Literal["cpu", "cuda"] = "cpu"
    batch_size: PositiveInt = 1
    limit: PositiveInt | None = None
    output_dir: str = "outputs/benchmark"


class AddTool(Config):
    name: Literal["add"]
    left: float
    right: float


class UppercaseTool(Config):
    name: Literal["uppercase"]
    text: str


class ToolTurn(Config):
    user: str
    tool: Annotated[AddTool | UppercaseTool, Field(discriminator="name")]


class ToolSynthConfig(GenerationConfig):
    task: Literal["synth-tools"]
    turns: list[ToolTurn] = Field(min_length=2)
    count: PositiveInt = 1
    max_generations: PositiveInt | None = None
    output_file: str = "outputs/tool-conversations.jsonl"


class CurateConfig(Config):
    task: Literal["curate"]
    dataset: str
    max_records: PositiveInt | None = None
    output_file: str = "outputs/curated.jsonl"
    required_fields: list[str] = Field(default_factory=list)
    schema_file: str | None = None
    deduplicate: bool = True


