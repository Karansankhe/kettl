from abc import ABC, abstractmethod


class BaseTrainer(ABC):
    @abstractmethod
    def train(self) -> None:
        """Train and save the resulting model or adapter."""


class BaseEvaluator(ABC):
    @abstractmethod
    def evaluate(self) -> dict[str, str | int | float | dict[str, float]]:
        """Evaluate predictions and return aggregate metrics."""


class BaseInferenceEngine(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Return the generated continuation."""

