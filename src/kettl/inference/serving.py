import os
import shutil
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi, InferenceEndpointType
from huggingface_hub.errors import HfHubHTTPError, InferenceEndpointError, InferenceEndpointTimeoutError

from ..config.schemas import DeployConfig, ServeConfig


def serving_command(config: ServeConfig) -> list[str]:
    if config.engine == "vllm":
        command = os.environ.get("OPEN_STACK_VLLM_EXECUTABLE", "vllm")
        arguments = ["serve", config.model]
    elif config.engine == "sglang":
        command = os.environ.get("OPEN_STACK_SGLANG_PYTHON", sys.executable)
        arguments = ["-m", "sglang.launch_server", "--model-path", config.model]
    else:
        from ..artifacts.export import verify_gguf
        from ..trainers.provenance import fingerprint

        model = Path(config.model).resolve(strict=True)
        verify_gguf(model)
        if config.gguf_sha256 is not None and fingerprint(model) != config.gguf_sha256:
            raise ValueError("GGUF digest does not match the approved model.")
        command = os.environ.get("KETTL_LLAMA_SERVER_EXECUTABLE", "llama-server")
        assert config.alias is not None
        arguments = ["--model", str(model), "--alias", config.alias, "--parallel", "1",
                     "--ctx-size", str(config.context_size or 2048),
                     "--n-gpu-layers", str(config.gpu_layers if config.gpu_layers is not None else 0)]
    executable = shutil.which(command)
    if executable is None:
        raise FileNotFoundError(f"Serving executable unavailable for {config.engine}. Install that engine first.")
    if os.name == "nt" and executable.lower().endswith((".bat", ".cmd")):
        raise ValueError("Use a native serving executable on Windows.")
    arguments += ["--host", "127.0.0.1", "--port", str(config.port)]
    return [executable, *arguments]


def serve(config: ServeConfig) -> int:
    """Run an installed serving engine in the foreground on loopback."""
    returncode = subprocess.run(serving_command(config), check=False).returncode
    return returncode if returncode >= 0 else 128 - returncode


def deploy(config: DeployConfig) -> dict[str, str | None]:
    """Submit a managed Inference Endpoint using the configured Hub credentials."""
    try:
        endpoint = HfApi().create_inference_endpoint(
            name=config.name,
            repository=config.model,
            revision=config.revision,
            framework="pytorch",
            task="text-generation",
            accelerator=config.accelerator,
            instance_type=config.instance_type,
            instance_size=config.instance_size,
            region=config.region,
            vendor=config.vendor,
            namespace=config.namespace,
            min_replica=config.min_replica,
            max_replica=config.max_replica,
            type=InferenceEndpointType.PROTECTED,
            token=True,
        )
    except HfHubHTTPError as exc:
        raise RuntimeError(f"Managed endpoint creation failed (HTTP {exc.response.status_code}).") from None
    if config.wait_timeout_seconds is not None:
        try:
            endpoint = endpoint.wait(timeout=config.wait_timeout_seconds)
        except InferenceEndpointTimeoutError:
            raise RuntimeError(f"Managed endpoint {config.name!r} was created but did not become ready in time.") from None
        except InferenceEndpointError:
            raise RuntimeError(f"Managed endpoint {config.name!r} was created but failed to deploy.") from None
        except HfHubHTTPError as exc:
            raise RuntimeError(
                f"Managed endpoint {config.name!r} was created but readiness polling returned HTTP {exc.response.status_code}."
            ) from None
    return {"name": endpoint.name, "status": endpoint.status, "url": endpoint.url}
