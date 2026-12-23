import json
import re
from pathlib import Path

from ..patches.checkpoint import checkpoint_fingerprint
from ..trainers.provenance import fingerprint, model_fingerprint
from .export import FORMATS, verify_gguf


def _checkpoint_digest(path: Path, entry: dict) -> str | None:
    return (checkpoint_fingerprint(path) if entry.get("digest_kind") == "patch_checkpoint_v1"
            else model_fingerprint(str(path)))


def inspect_artifacts(bundle: Path, selected: str | None = None) -> tuple[dict, dict[str, Path]]:
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("version") != 1:
        raise ValueError("Expected a version 1 Kettl export bundle.")
    quantization = manifest.get("quantization")
    if not isinstance(quantization, str) or quantization not in FORMATS:
        raise ValueError("Invalid export quantization.")
    files = {"merged": bundle / "merged", "gguf_f16": bundle / "model-f16.gguf",
             "gguf_quantized": bundle / f"model-{quantization}.gguf"}
    base, artifacts = manifest.get("base"), manifest.get("artifacts")
    if not isinstance(base, dict) or not isinstance(artifacts, dict):
        raise ValueError("Export manifest is missing base or artifact metadata.")
    if selected is None:
        model_id, revision, digest = base.get("model"), base.get("revision"), base.get("sha256")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("Export manifest is missing the base model.")
        if digest is None:
            if not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}", revision) or Path(model_id).exists():
                raise ValueError("Expected a pinned Hub base model.")
        elif revision is not None or not Path(model_id).is_dir() or _checkpoint_digest(Path(model_id), base) != digest:
            raise ValueError("The local base checkpoint no longer matches the export manifest.")
    else:
        files = {selected: files[selected]}
    for name, path in files.items():
        entry = artifacts.get(name)
        if not isinstance(entry, dict):
            raise ValueError(f"Artifact digest is missing: {name}.")
        if name != "merged":
            verify_gguf(path)
        observed = _checkpoint_digest(path, entry) if name == "merged" else fingerprint(path)
        if observed is None or observed != entry.get("sha256"):
            raise ValueError(f"Artifact digest mismatch: {name}.")
        source = manifest.get("source")
        if name == "merged" and isinstance(source, dict) and source.get("kind") == "weight_patch":
            receipt = fingerprint(path / "weight-patch.json")
            if receipt is None or receipt != source.get("patch_receipt_sha256"):
                raise ValueError("The exported weight patch receipt does not match its digest.")
    return manifest, files
