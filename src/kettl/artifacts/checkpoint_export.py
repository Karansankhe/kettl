import json
import re
import shutil
from pathlib import Path

from ..config.artifacts import ExportConfig
from ..patches.checkpoint import read_checkpoint
from ..trainers.provenance import fingerprint, model_fingerprint


def stage_full_checkpoint(config: ExportConfig, destination: Path) -> tuple[dict, dict, str]:
    assert config.checkpoint is not None and config.base_model is not None
    source = read_checkpoint(config.checkpoint)
    base = Path(config.base_model)
    revision = config.base_revision
    if base.is_dir():
        if revision is not None:
            raise ValueError("A local base checkpoint does not use a Hub revision.")
        base = base.resolve()
        base_metadata = {"model": str(base), "revision": None,
                         "sha256": read_checkpoint(base).fingerprint(), "digest_kind": "patch_checkpoint_v1",
                         "comparison_sha256": model_fingerprint(str(base))}
    else:
        if revision is None:
            raise ValueError("A Hub baseline requires base_revision.")
        base_metadata = {"model": config.base_model, "revision": revision.lower(), "sha256": None}
    expected = source.fingerprint()
    source_metadata = {
        "kind": "full_checkpoint", "sha256": expected,
        "is_base": expected == base_metadata["sha256"],
    }
    receipt_path = source.root / "weight-patch.json"
    receipt_bytes = receipt_path.read_bytes() if receipt_path.is_file() else None
    if receipt_bytes is not None:
        receipt = json.loads(receipt_bytes)
        if (not isinstance(receipt, dict) or receipt.get("schema_version") != 1
                or receipt.get("output_sha256") != expected
                or not isinstance(receipt.get("base_sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", receipt["base_sha256"])):
            raise ValueError("The weight patch receipt does not match the export checkpoint.")
        if receipt["base_sha256"] != base_metadata["sha256"]:
            raise ValueError("Use the original local base checkpoint referenced by the weight patch receipt.")
        source_metadata.update(kind="weight_patch", base_sha256=receipt["base_sha256"])
    for file in source.files:
        target = destination / file.relative_to(source.root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, target)
    if read_checkpoint(destination).fingerprint() != expected:
        raise ValueError("The full checkpoint changed while staging the export.")
    if receipt_bytes is not None:
        target = destination / receipt_path.name
        target.write_bytes(receipt_bytes)
        source_metadata["patch_receipt_sha256"] = fingerprint(target)
    return base_metadata, source_metadata, expected
