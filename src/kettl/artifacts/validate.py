import csv
import gc
import json
import math
import platform
import re
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from jsonschema.validators import validator_for

from ..config.artifacts import ValidateArtifactsConfig
from ..config.schemas import EvalConfig, GenerationConfig
from ..core import BaseInferenceEngine
from ..evals.runner import EvaluationRunner
from ..inference.gguf import GGUFEngine
from ..inference.local import TransformersEngine
from ..trainers.provenance import fingerprint, model_fingerprint
from .export import FORMATS, verify_gguf
from .files import publish_bundle
from .suite import normalized_label, prepare_suite


class _TimedEngine(BaseInferenceEngine):
    def __init__(self, engine: BaseInferenceEngine, labels: set[str]) -> None:
        self.engine = engine
        self.labels = labels
        self.latencies: list[float] = []
        self.invalid = 0

    def generate(self, prompt: str) -> str:
        before = perf_counter()
        output = self.engine.generate(prompt)
        self.latencies.append((perf_counter() - before) * 1000)
        self.invalid += int(bool(self.labels) and normalized_label(output) not in self.labels)
        return output


def _suite_metrics(config: ValidateArtifactsConfig, work: Path) -> tuple[str, dict]:
    if config.metric == "label_exact_match":
        def score_label(row: dict) -> float:
            return float(normalized_label(row["prediction"]) == normalized_label(row["reference"]))

        return "label_exact_match", {"label_exact_match": score_label}
    if config.metric == "json_schema":
        schema = json.loads((work / "schema.json").read_text(encoding="utf-8"))
        if not isinstance(schema, (dict, bool)):
            raise ValueError("Expected a JSON Schema object or boolean.")
        validator_type = validator_for(schema)
        validator_type.check_schema(schema)
        validator = validator_type(schema)

        def finite_number(text: str) -> float:
            value = float(text)
            if not math.isfinite(value):
                raise ValueError("Nonfinite JSON number.")
            return value

        def score_json(row: dict) -> float:
            try:
                value = json.loads(row["prediction"], parse_constant=finite_number, parse_float=finite_number)
            except ValueError:
                return 0.0
            return float(validator.is_valid(value))

        return "artifact_json_schema", {"artifact_json_schema": score_json}
    return "exact_match", {}


def _artifacts(bundle: Path) -> tuple[dict, dict[str, Path]]:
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
    model_id, revision, digest = base.get("model"), base.get("revision"), base.get("sha256")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("Export manifest is missing the base model.")
    if digest is None:
        if not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}", revision) or Path(model_id).exists():
            raise ValueError("Expected a pinned Hub base model.")
    elif revision is not None or not Path(model_id).is_dir() or model_fingerprint(model_id) != digest:
        raise ValueError("The local base checkpoint no longer matches the export manifest.")
    for name, path in files.items():
        if name != "merged":
            verify_gguf(path)
        observed = model_fingerprint(str(path)) if name == "merged" else fingerprint(path)
        entry = artifacts.get(name)
        if observed is None or not isinstance(entry, dict) or observed != entry.get("sha256"):
            raise ValueError(f"Artifact digest mismatch: {name}.")
    return manifest, files


@contextmanager
def _engine(name: str, manifest: dict, files: dict[str, Path],
            config: ValidateArtifactsConfig) -> Iterator[BaseInferenceEngine]:
    if name.startswith("gguf_"):
        engine = GGUFEngine(files[name], config)
        try:
            yield engine
        finally:
            engine.close()
        return
    model = manifest["base"]["model"] if name == "base" else str(files["merged"])
    revision = manifest["base"]["revision"] if name == "base" else None
    yield TransformersEngine(GenerationConfig(
        model=model, revision=revision, device=config.transformers_device,
        dtype="float16" if config.transformers_device == "cuda" else "float32",
        max_new_tokens=config.max_new_tokens, max_input_chars=config.max_input_chars,
        max_input_tokens=config.context_size - config.max_new_tokens,
    ))


def _measure(name: str, config: ValidateArtifactsConfig, work: Path, output: Path,
             manifest: dict, files: dict, labels: set[str], metric: str, metrics: dict) -> dict:
    started = perf_counter()
    with _engine(name, manifest, files, config) as engine:
        load_seconds = perf_counter() - started
        timed = _TimedEngine(engine, labels)
        evaluator = EvaluationRunner(EvalConfig(
            task="eval", dataset=str(work / "suite.jsonl"), metric=metric,
            max_records=config.max_records, predictions_file=str(output / f"{name}.jsonl"),
        ), metrics, prediction_engine=timed)
        result = evaluator.evaluate()
        latencies, invalid = timed.latencies, timed.invalid
        del evaluator, timed
    del engine
    gc.collect()
    warm = sorted(latencies[1:])
    invalid_rate = (invalid / len(latencies) if labels else
                    1 - result["score"] if config.metric == "json_schema" else None)
    return {"backend": "llama.cpp" if name.startswith("gguf_") else "transformers",
            "artifact_bytes": (sum(file.stat().st_size for file in files[name].iterdir() if file.is_file())
                               if name == "merged" else files[name].stat().st_size if name in files else None),
            "rows": result["count"], "score": result["score"], "invalid_rate": invalid_rate,
            "load_seconds": load_seconds, "first_prediction_ms": latencies[0],
            "p95_prediction_ms": warm[math.ceil(0.95 * len(warm)) - 1] if warm else None,
            "prediction_seconds": sum(latencies) / 1000}


def validate_artifacts(config: ValidateArtifactsConfig) -> dict:
    import torch

    source = Path(config.bundle)
    manifest_digest = fingerprint(source / "manifest.json")
    manifest, files = _artifacts(source)
    original_threads = torch.get_num_threads()
    torch.set_num_threads(config.threads)
    try:
        with publish_bundle(config.output_dir) as output, TemporaryDirectory() as temporary:
            work = Path(temporary)
            suite, labels = prepare_suite(config, work)
            metric, metrics = _suite_metrics(config, work)
            results = {}
            for name in ("base", *files):
                results[name] = _measure(name, config, work, output, manifest, files, labels, metric, metrics)
                if config.transformers_device == "cuda":
                    torch.cuda.empty_cache()
            if fingerprint(source / "manifest.json") != manifest_digest:
                raise ValueError("Export manifest changed during validation.")
            _artifacts(source)
            for result in results.values():
                result["score_delta_vs_merged"] = result["score"] - results["merged"]["score"]
                result["score_delta_vs_gguf_f16"] = result["score"] - results["gguf_f16"]["score"]
            report = {
                "protocol": "artifact-validation-v1", "suite": suite, "metric": config.metric,
                "export_manifest_sha256": manifest_digest,
                "quantization": manifest["quantization"], "results": results,
                "runtime": {"host": platform.platform(), "cpu": platform.processor(),
                            "threads": config.threads, "transformers_device": config.transformers_device,
                            "llama_gpu_layers": config.llama_gpu_layers, "context_size": config.context_size,
                            "max_new_tokens": config.max_new_tokens, "max_input_chars": config.max_input_chars,
                            "torch": torch.__version__, "transformers": version("transformers"),
                            "llama_cpp_python": version("llama-cpp-python")},
            }
            (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            with (output / "results.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["artifact", *results["base"]])
                writer.writeheader()
                writer.writerows({"artifact": name, **metrics} for name, metrics in results.items())
    finally:
        torch.set_num_threads(original_threads)
    return {"output_dir": config.output_dir, **report}
