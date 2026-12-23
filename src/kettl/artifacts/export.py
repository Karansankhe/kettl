import gc
import json
import re
import shutil
import sys
from pathlib import Path
from subprocess import STDOUT, CalledProcessError, TimeoutExpired, run as run_process
from time import perf_counter

from ..config.artifacts import ExportConfig
from ..patches.checkpoint import checkpoint_fingerprint
from ..trainers.provenance import fingerprint, model_fingerprint
from .checkpoint_export import stage_full_checkpoint
from .files import publish_bundle

FORMATS = {"Q4_K_M", "Q5_K_M", "Q8_0"}


def _executable(value: str) -> Path:
    resolved = shutil.which(value)
    if resolved is None:
        raise FileNotFoundError(f"Executable not found: {value}")
    path = Path(resolved).absolute()
    if path.suffix.lower() in {".bat", ".cmd"}:
        raise ValueError("Provide a native executable or use converter_python for the Python converter.")
    return path


def _base(adapter: Path, requested_revision: str | None) -> tuple[str, str | None]:
    metadata = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("peft_type") != "LORA":
        raise ValueError("Export requires a saved PEFT LoRA adapter.")
    model = metadata.get("base_model_name_or_path")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("The adapter is missing its base model.")
    revision = metadata.get("revision")
    if Path(model).is_dir():
        if requested_revision is not None:
            raise ValueError("A local base checkpoint does not use a Hub revision.")
        return str(Path(model).resolve()), None
    if revision and requested_revision and requested_revision.casefold() != str(revision).casefold():
        raise ValueError("base_revision disagrees with the saved adapter revision.")
    revision = requested_revision or revision
    if not isinstance(revision, str) or not re.fullmatch(r"[a-fA-F0-9]{40}", revision):
        raise ValueError("A Hub base requires an immutable commit SHA in the adapter or base_revision.")
    return model, revision.lower()


def _merge(adapter: Path, model_id: str, revision: str | None, target: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float32)
    source = PeftModel.from_pretrained(base, adapter)
    merged = source.merge_and_unload(safe_merge=True)
    merged.to(dtype=torch.float16).save_pretrained(target, safe_serialization=True)
    tokenizer = (AutoTokenizer.from_pretrained(adapter) if (adapter / "tokenizer_config.json").is_file()
                 else AutoTokenizer.from_pretrained(model_id, revision=revision))
    tokenizer.save_pretrained(target)


def _tool(command: list[str], log_path: Path, timeout: int) -> None:
    try:
        with log_path.open("wb") as log:
            run_process(command, stdout=log, stderr=STDOUT, check=True, timeout=timeout)
    except (CalledProcessError, TimeoutExpired) as exc:
        with log_path.open("rb") as log:
            log.seek(max(0, log_path.stat().st_size - 2048))
            details = log.read().decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"{Path(command[0]).name} failed: {exc}. {details}") from exc


def verify_gguf(path: Path) -> None:
    with path.open("rb") as stream:
        if stream.read(4) != b"GGUF" or path.stat().st_size <= 24:
            raise ValueError(f"Invalid GGUF artifact: {path}")


def export_artifact(config: ExportConfig) -> dict:
    started = perf_counter()
    converter = Path(config.converter).resolve(strict=True)
    if not converter.is_file() or not converter.suffix.lower() == ".py":
        raise ValueError("converter must point to llama.cpp's Python conversion script.")
    python = _executable(config.converter_python or sys.executable)
    quantizer = _executable(config.quantizer)
    with publish_bundle(config.output_dir) as bundle:
        merged = bundle / "merged"
        f16 = bundle / "model-f16.gguf"
        quantized = bundle / f"model-{config.quantization}.gguf"
        adapter_digest = None
        if config.adapter is None:
            base_metadata, source_metadata, merged_digest = stage_full_checkpoint(config, merged)
            merged_metadata = {"sha256": merged_digest, "digest_kind": "patch_checkpoint_v1"}
        else:
            adapter = Path(config.adapter).resolve(strict=True)
            base, revision = _base(adapter, config.base_revision)
            base_digest, adapter_digest = model_fingerprint(base), model_fingerprint(str(adapter))
            _merge(adapter, base, revision, merged)
            gc.collect()
            if base_digest != model_fingerprint(base) or adapter_digest != model_fingerprint(str(adapter)):
                raise ValueError("The base checkpoint or adapter changed during export.")
            base_metadata = {"model": base, "revision": revision, "sha256": base_digest}
            source_metadata = {"kind": "peft_adapter", "sha256": adapter_digest}
            merged_metadata = {"sha256": model_fingerprint(str(merged))}
        _tool([str(python), str(converter), str(merged), "--outfile", str(f16), "--outtype", "f16"],
              bundle / "convert.log", config.timeout_seconds)
        verify_gguf(f16)
        _tool([str(quantizer), str(f16), str(quantized), config.quantization],
              bundle / "quantize.log", config.timeout_seconds)
        verify_gguf(quantized)
        digest = (checkpoint_fingerprint(merged) if config.checkpoint is not None else model_fingerprint(str(merged)))
        if digest != merged_metadata["sha256"]:
            raise ValueError("The floating-point checkpoint changed during conversion.")
        manifest = {
            "version": 1, "base": base_metadata, "source": source_metadata,
            "adapter_sha256": adapter_digest, "quantization": config.quantization,
            "artifacts": {
                "merged": merged_metadata,
                "gguf_f16": {"sha256": fingerprint(f16)},
                "gguf_quantized": {"sha256": fingerprint(quantized)},
            },
            "tools": {"converter_sha256": fingerprint(converter), "quantizer_sha256": fingerprint(quantizer)},
            "elapsed_seconds": perf_counter() - started,
        }
        (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"output_dir": config.output_dir, **manifest}
