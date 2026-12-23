from pathlib import Path

import yaml
from pydantic import TypeAdapter

from .schemas import TaskConfig

_adapter = TypeAdapter(TaskConfig)


def load_config(path: str | Path) -> TaskConfig:
    """Validate a single YAML document without accessing model or dataset resources."""
    with Path(path).open(encoding="utf-8") as stream:
        return _adapter.validate_python(yaml.safe_load(stream))
