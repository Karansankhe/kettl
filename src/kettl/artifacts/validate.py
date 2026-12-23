import csv
import gc
import json
import math
import platform
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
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
from ..inference.remote import CompletionEndpointEngine
from ..trainers.provenance import fingerprint
from .inspection import inspect_artifacts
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


@contextmanager
def _engine(name: str, manifest: dict, files: dict[str, Path],
            config: ValidateArtifactsConfig) -> Iterator[BaseInferenceEngine]:
    if name == "served":
        assert config.endpoint is not None
        yield CompletionEndpointEngine(config.endpoint, max_tokens=config.max_new_tokens,
                                       max_input_chars=config.max_input_chars)
        return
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
    backend = {"served": "http_completions", "gguf_f16": "llama.cpp", "gguf_quantized": "llama.cpp"}
    return {"backend": backend.get(name, "transformers"),
            "artifact_bytes": (sum(file.stat().st_size for file in files[name].iterdir() if file.is_file())
                               if name == "merged" else files[name].stat().st_size if name in files else None),
            "rows": result["count"], "score": result["score"], "invalid_rate": invalid_rate,
            "load_seconds": None if name == "served" else load_seconds, "first_prediction_ms": latencies[0],
            "p95_prediction_ms": warm[math.ceil(0.95 * len(warm)) - 1] if warm else None,
            "prediction_seconds": sum(latencies) / 1000}


@contextmanager
def _runtime(config: ValidateArtifactsConfig):
    runtime = {"max_new_tokens": config.max_new_tokens, "max_input_chars": config.max_input_chars}
    if config.endpoint_only:
        yield runtime, None
        return
    import torch

    try:
        llama_version = version("llama-cpp-python")
    except PackageNotFoundError as exc:
        raise RuntimeError("Install llama-cpp-python to validate local GGUF artifacts.") from exc
    original_threads = torch.get_num_threads()
    torch.set_num_threads(config.threads)
    try:
        runtime.update(host=platform.platform(), cpu=platform.processor(), threads=config.threads,
                       transformers_device=config.transformers_device, llama_gpu_layers=config.llama_gpu_layers,
                       context_size=config.context_size, torch=torch.__version__, transformers=version("transformers"),
                       llama_cpp_python=llama_version)
        yield runtime, torch.cuda.empty_cache if config.transformers_device == "cuda" else None
    finally:
        torch.set_num_threads(original_threads)


def validate_artifacts(config: ValidateArtifactsConfig) -> dict:
    source = Path(config.bundle)
    manifest_digest = fingerprint(source / "manifest.json")
    selected = config.endpoint.artifact if config.endpoint_only and config.endpoint is not None else None
    manifest, files = inspect_artifacts(source, selected)
    with _runtime(config) as (runtime, clear_cache):
        with publish_bundle(config.output_dir) as output, TemporaryDirectory() as temporary:
            work = Path(temporary)
            suite, labels = prepare_suite(config, work)
            metric, metrics = _suite_metrics(config, work)
            results = {}
            names = [] if config.endpoint_only else ["base", *files]
            if config.endpoint is not None:
                names.append("served")
            for name in names:
                results[name] = _measure(name, config, work, output, manifest, files, labels, metric, metrics)
                if clear_cache is not None:
                    clear_cache()
            if fingerprint(source / "manifest.json") != manifest_digest:
                raise ValueError("Export manifest changed during validation.")
            inspect_artifacts(source, selected)
            for name, result in results.items():
                for reference in ("merged", "gguf_f16"):
                    result[f"score_delta_vs_{reference}"] = (result["score"] - results[reference]["score"]
                                                              if reference in results else None)
                reference = config.endpoint.artifact if name == "served" and config.endpoint else None
                result["score_delta_vs_endpoint_artifact"] = (result["score"] - results[reference]["score"]
                                                               if reference in results else None)
            report = {
                "protocol": "artifact-validation-v1", "suite": suite, "metric": config.metric,
                "export_manifest_sha256": manifest_digest,
                "quantization": manifest["quantization"], "results": results, "runtime": runtime,
            }
            if config.endpoint is not None:
                report["endpoint"] = {
                    "model": config.endpoint.model, "reported_model": config.endpoint.reported_model or config.endpoint.model,
                    "expected_artifact": config.endpoint.artifact,
                    "expected_artifact_sha256": manifest["artifacts"][config.endpoint.artifact]["sha256"],
                    "runtime_profile": config.endpoint.runtime_profile,
                }
            (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            with (output / "results.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["artifact", *next(iter(results.values()))])
                writer.writeheader()
                writer.writerows({"artifact": name, **metrics} for name, metrics in results.items())
    return {"output_dir": config.output_dir, **report}
