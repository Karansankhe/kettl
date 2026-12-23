from pathlib import PurePath

from pydantic import PositiveInt, model_validator

from .base import Config


class TrainingDataConfig(Config):
    dataset: str
    dataset_revision: str | None = None
    dataset_subset: str | None = None
    dataset_split: str = "train"
    max_records: PositiveInt | None = None

    @model_validator(mode="after")
    def validate_dataset_selector(self) -> "TrainingDataConfig":
        local_file = PurePath(self.dataset).suffix.lower() in {".json", ".jsonl", ".txt"}
        if local_file and (self.dataset_subset is not None or self.dataset_split != "train"):
            raise ValueError("dataset_subset and custom dataset_split select Hub data. Supply a separate local file.")
        return self
