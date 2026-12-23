from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, model_validator

from .base import Config

ReportPath = Annotated[str, Field(pattern=r"^[^.]+(?:\.[^.]+)*$")]


class GateRule(Config):
    metric: ReportPath
    op: Literal["min", "max", "min_gain", "max_drop", "max_increase"]
    limit: FiniteFloat

    @model_validator(mode="after")
    def validate_limit(self) -> "GateRule":
        if self.op in {"min_gain", "max_drop", "max_increase"} and self.limit < 0:
            raise ValueError("Regression limits must be nonnegative.")
        return self


class CheckConfig(Config):
    task: Literal["check"]
    report: str
    baseline: str | None = None
    # Pinned report fields, for example an immutable revision or split digest.
    expected: dict[ReportPath, str | int | FiniteFloat | bool] = Field(min_length=1)
    match: list[ReportPath] = Field(default_factory=list)
    rules: list[GateRule] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_baseline(self) -> "CheckConfig":
        compares = any(rule.op in {"min_gain", "max_drop", "max_increase"} for rule in self.rules)
        if compares and (self.baseline is None or not self.match):
            raise ValueError("Regression rules require a baseline and explicit match fields.")
        if not compares and (self.baseline is not None or self.match):
            raise ValueError("Baseline and match fields require a regression rule.")
        if len(self.match) != len(set(self.match)):
            raise ValueError("Match fields must be unique.")
        return self
