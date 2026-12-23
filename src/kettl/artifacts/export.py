import gc
import json
import re
import shutil
import sys
from pathlib import Path
from subprocess import STDOUT, CalledProcessError, TimeoutExpired, run as run_process

from ..config.artifacts import ExportConfig
from ..trainers.provenance import fingerprint, model_fingerprint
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
    adapter = Path(config.adapter).resolve(strict=True)
    converter = Path(config.converter).resolve(strict=True)
    if not converter.is_file() or not converter.suffix.lower() == ".py":
        raise ValueError("converter must point to llama.cpp's Python conversion script.")
    python = _executable(config.converter_python or sys.executable)
    quantizer = _executable(config.quantizer)
    base, revision = _base(adapter, config.base_revision)
    base_digest, adapter_digest = model_fingerprint(base), model_fingerprint(str(adapter))
    with publish_bundle(config.output_dir) as bundle:
        merged = bundle / "merged"
        f16 = bundle / "model-f16.gguf"
        quantized = bundle / f"model-{config.quantization}.gguf"
        _merge(adapter, base, revision, merged)
        gc.collect()
        if base_digest != model_fingerprint(base) or adapter_digest != model_fingerprint(str(adapter)):
            raise ValueError("The base checkpoint or adapter changed during export.")
        _tool([str(python), str(converter), str(merged), "--outfile", str(f16), "--outtype", "f16"],
              bundle / "convert.log", config.timeout_seconds)
        verify_gguf(f16)
        _tool([str(quantizer), str(f16), str(quantized), config.quantization],
              bundle / "quantize.log", config.timeout_seconds)
        verify_gguf(quantized)
        manifest = {
            "version": 1, "base": {"model": base, "revision": revision, "sha256": base_digest},
            "adapter_sha256": adapter_digest, "quantization": config.quantization,
            "artifacts": {
                "merged": {"sha256": model_fingerprint(str(merged))},
                "gguf_f16": {"sha256": fingerprint(f16)},
                "gguf_quantized": {"sha256": fingerprint(quantized)},
            },
            "tools": {"converter_sha256": fingerprint(converter), "quantizer_sha256": fingerprint(quantizer)},
        }
        (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"output_dir": config.output_dir, **manifest}
