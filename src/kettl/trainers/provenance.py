import hashlib
import re
from pathlib import Path

from huggingface_hub import HfApi

from ..config.schemas import TrainConfig

_COMMIT = re.compile(r"[0-9a-fA-F]{40}")


def fingerprint(path: Path) -> str | None:
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def _revision(identifier: str, requested: str | None, kind: str) -> str | None:
    location = Path(identifier)
    if location.exists() or (kind == "dataset" and location.suffix.lower() in {".json", ".jsonl", ".txt"}):
        if requested:
            raise ValueError(f"{kind}_revision is only valid for a Hub repository.")
        if not location.exists():
            raise FileNotFoundError(f"Training dataset not found: {location}")
        return None
    if requested and _COMMIT.fullmatch(requested):
        return requested.lower()
    api = HfApi()
    lookup = api.model_info if kind == "model" else api.dataset_info
    try:
        commit = lookup(identifier, revision=requested, timeout=15).sha
    except Exception as exc:
        raise RuntimeError(
            f"Could not resolve the Hub {kind} revision. Check access or use an existing commit SHA."
        ) from exc
    if not isinstance(commit, str) or not _COMMIT.fullmatch(commit):
        raise ValueError(f"The Hub did not return a commit SHA for the {kind}.")
    return commit.lower()


def pin_training_inputs(config: TrainConfig) -> TrainConfig:
    teacher = config.teacher
    if teacher is not None:
        teacher = teacher.model_copy(update={"revision": _revision(teacher.model, teacher.revision, "model")})
    return config.model_copy(update={
        "model_revision": _revision(config.model, config.model_revision, "model"),
        "dataset_revision": _revision(config.dataset, config.dataset_revision, "dataset"),
        "teacher": teacher,
    })


def model_fingerprint(identifier: str) -> str | None:
    path = Path(identifier)
    if not path.is_dir():
        return fingerprint(path)
    extensions = {".json", ".safetensors", ".bin", ".model", ".txt", ".tiktoken", ".jinja"}
    digest = hashlib.sha256()
    for file in sorted(path.iterdir()):
        if file.suffix in extensions and file.is_file():
            digest.update(file.name.encode("utf-8") + b"\0")
            digest.update(bytes.fromhex(fingerprint(file)))
    base_metadata = path / "adapter_config.json"
    if base_metadata.is_file():
        import json

        base = json.loads(base_metadata.read_text(encoding="utf-8")).get("base_model_name_or_path")
        if isinstance(base, str) and Path(base).is_dir() and Path(base).resolve() != path.resolve():
            for file in sorted(Path(base).iterdir()):
                if file.suffix in extensions and file.is_file():
                    digest.update(file.name.encode("utf-8") + b"\0")
                    digest.update(bytes.fromhex(fingerprint(file)))
    return digest.hexdigest()
