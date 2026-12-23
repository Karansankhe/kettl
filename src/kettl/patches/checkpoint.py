import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from ..trainers.provenance import fingerprint

_MODEL = "model.safetensors"
_INDEX = "model.safetensors.index.json"
_ASSET_SUFFIXES = {".json", ".model", ".txt", ".tiktoken", ".jinja", ".vocab", ".merges", ".spm"}
_RUN_METADATA = {"run-manifest.json", "backend-run.json", "weight-patch.json"}


@dataclass(frozen=True)
class Checkpoint:
    root: Path
    files: tuple[Path, ...]
    tensors: dict[str, str]

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        for path in self.files:
            value = fingerprint(path)
            if value is None:
                raise FileNotFoundError(f"Missing checkpoint file: {path}")
            name = path.relative_to(self.root).as_posix()
            digest.update(name.encode("utf-8") + b"\0" + bytes.fromhex(value))
        return digest.hexdigest()


def _shard_map(root: Path) -> dict[str, set[str] | None]:
    index = root / _INDEX
    if not index.is_file():
        if not (root / _MODEL).is_file():
            raise ValueError("Expected model.safetensors or a model.safetensors.index.json index.")
        return {_MODEL: None}
    if (root / _MODEL).exists():
        raise ValueError("The checkpoint contains both sharded and unsharded model weights.")
    document = json.loads(index.read_text(encoding="utf-8"))
    mapping = document.get("weight_map") if isinstance(document, dict) else None
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("The checkpoint index must contain a nonempty weight_map.")
    shards: dict[str, set[str] | None] = {}
    for tensor, filename in mapping.items():
        if (not tensor or not isinstance(filename, str) or not filename.endswith(".safetensors")
                or any(part in filename for part in ("/", "\\", ":"))):
            raise ValueError("Checkpoint index entries must name local safetensors shards by filename.")
        names = shards.setdefault(filename, set())
        assert names is not None
        names.add(tensor)
    return shards


def read_checkpoint(path: str | Path) -> Checkpoint:
    from safetensors import safe_open

    root = Path(path).resolve(strict=True)
    if not root.is_dir() or (root / "adapter_config.json").exists():
        raise ValueError("A weight patch requires a local full-model safetensors checkpoint.")
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Expected a checkpoint config.json object.")
    if any(config.get(field) for field in ("quantization", "quantization_config", "quantization_parameters")):
        raise ValueError("Patch an unquantized checkpoint before exporting or quantizing it.")
    tensors = {}
    shards = _shard_map(root)
    for filename, indexed in shards.items():
        with safe_open(str(root / filename), framework="pt", device="cpu") as shard:
            keys = set(shard.keys())
        if not keys or (indexed is not None and indexed != keys):
            raise ValueError(f"Tensor names in {filename} do not match the checkpoint index.")
        tensors.update(dict.fromkeys(keys, filename))
    files = [path for path in root.iterdir() if path.is_file() and (
        path.name in shards or path.suffix in _ASSET_SUFFIXES and path.name not in _RUN_METADATA
    )]
    files.extend(path for path in (root / "additional_chat_templates").glob("*.jinja") if path.is_file())
    return Checkpoint(root, tuple(sorted(files, key=lambda path: path.relative_to(root).as_posix())), tensors)


def checkpoint_fingerprint(path: str | Path) -> str:
    """Return the base digest used by weight patch manifests."""
    return read_checkpoint(path).fingerprint()
