import json
import platform
import re
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import mkdtemp
from typing import TYPE_CHECKING

from ..config.schemas import GenerationConfig, TrainConfig
from ..core import BaseTrainer
from ..inference.local import TransformersEngine
from ..diagnostics import run_id, stage
from .provenance import fingerprint, model_fingerprint, pin_training_inputs
from .recovery import reserve, validate_resume, write_manifest
from .backends import resolve_backend

if TYPE_CHECKING:
    from .distributed import DistributedTraining


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dependencies(extra: tuple[str, ...] = ()) -> dict[str, str]:
    versions = {}
    for name in (
        "kettl", "torch", "transformers", "trl", "peft", "datasets",
        "accelerate", "tokenizers", "huggingface-hub", "bitsandbytes", *extra,
    ):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            continue
    return versions


def _redact_locations(value):
    # Settings may contain signed URLs. Keep credentials out of manifests.
    if isinstance(value, dict):
        return {key: _redact_locations(item) for key, item in value.items()}
    if isinstance(value, str):
        return re.sub(r"(?i)\b[a-z][a-z0-9+.-]*://\S+", "<redacted-url>", value)
    return value



def publish_training(config: TrainConfig, *, distributed: "DistributedTraining | None" = None) -> Path:
    """Train, verify, then publish to a previously unused directory."""
    backend = resolve_backend(config.backend)
    target = Path(config.output_dir).absolute()
    target.parent.mkdir(parents=True, exist_ok=True)
    identifier = run_id()
    with reserve(target, identifier):
        with stage("resolve_inputs"):
            config = pin_training_inputs(config)
            resolved = _redact_locations(config.model_dump(mode="json"))
            extras = ("deepspeed",) if distributed is not None and distributed.config.strategy == "deepspeed" else ()
            dependency_versions = _dependencies((*backend.dependencies, *extras))
            compatibility = {k: v for k, v in resolved.items() if k not in {"output_dir", "resume_from"}}
            if config.backend == "trl":
                compatibility.pop("backend")
                compatibility.pop("backend_python")
            if config.dataset_subset is None:
                compatibility.pop("dataset_subset")
            if config.dataset_split == "train":
                compatibility.pop("dataset_split")
            if config.pretraining is None:
                compatibility.pop("pretraining")
            if config.precision == "float32":
                compatibility.pop("precision")
            if config.teacher is not None and config.teacher.dtype == "float32":
                compatibility["teacher"] = {k: v for k, v in resolved["teacher"].items() if k != "dtype"}
            manifest = {
                "schema_version": 2,
                "run_id": identifier,
                "status": "running",
                "started_at": _timestamp(),
                "config": resolved,
                "compatibility": compatibility,
                "dataset_sha256": fingerprint(Path(config.dataset)),
                "local_model_digests": {
                    "model": model_fingerprint(config.model),
                    "teacher": model_fingerprint(config.teacher.model) if config.teacher else None,
                },
                "python": platform.python_version(),
                "dependencies": dependency_versions,
                "requested_device": "cpu" if config.use_cpu else "auto",
                "host_architecture": platform.machine(),
                "artifact_kind": backend.artifact_kind(config),
                "backend": config.backend,
                "backend_implementation": backend.implementation,
            }
            if distributed is not None:
                manifest["distributed"] = distributed.metadata
            expected_device = None
            if config.resume_from:
                step, expected_device = validate_resume(Path(config.resume_from), manifest)
                manifest["resumed_from_step"] = step
        staging = Path(mkdtemp(prefix=f".{target.name}.{identifier}.", dir=target.parent))
        try:
            write_manifest(staging, manifest)
            with stage("train"):
                def record_device(device: str) -> None:
                    if not isinstance(device, str) or not device.strip():
                        raise ValueError("The backend must report a nonempty device name.")
                    if expected_device is not None and device != expected_device:
                        raise ValueError(f"Checkpoint device {expected_device} does not match {device}.")
                    manifest["device"] = device
                    write_manifest(staging, manifest)

                staged = config.model_copy(update={"output_dir": str(staging)})
                if distributed is not None:
                    distributed.train_primary(staged, record_device)
                else:
                    trainer = backend.create_trainer(staged)
                    if config.backend != "trl" and not isinstance(trainer, BaseTrainer):
                        raise ValueError("A training backend must return a BaseTrainer instance.")
                    trainer.on_device = record_device
                    trainer.train()
                if config.backend != "trl" or distributed is not None:
                    if not manifest.get("device"):
                        raise ValueError("The backend did not report its device.")
                    is_adapter = (staging / "adapter_config.json").is_file()
                    if is_adapter != (manifest["artifact_kind"] == "peft_adapter"):
                        raise ValueError("The backend output does not match the declared artifact kind.")
            with stage("reload"):
                if config.modality == "vision":
                    from .extended import verify_vision_artifact

                    verify_vision_artifact(staging)
                else:
                    strict = (config.backend != "trl" or distributed is not None) and manifest["artifact_kind"] == "model"
                    options = {"strict_weights": True} if strict else {}
                    engine = TransformersEngine(GenerationConfig(model=str(staging), max_new_tokens=1), **options)
                    engine.generate("Hello")
                    del engine
            with stage("publish"):
                manifest.update(status="completed", finished_at=_timestamp(), reload_check="passed")
                write_manifest(staging, manifest)
                if target.exists() or target.is_symlink():
                    raise FileExistsError(f"Training output appeared during publication: {target}")
                staging.rename(target)
        except (Exception, KeyboardInterrupt) as exc:
            manifest.pop("reload_check", None)
            status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            manifest.update(status=status, finished_at=_timestamp(), error_type=type(exc).__name__)
            try:
                write_manifest(staging, manifest)
            except OSError:
                pass
            if isinstance(exc, KeyboardInterrupt):
                raise
            raise RuntimeError(f"Training run failed. Staged files at {staging}. {exc}") from exc
    return target
