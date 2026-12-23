import os
import shutil
import subprocess
import sys

from huggingface_hub import HfApi, InferenceEndpointType
from huggingface_hub.errors import HfHubHTTPError

from ..config.schemas import DeployConfig, ServeConfig


def serve(config: ServeConfig) -> int:
    """Run an installed serving engine in the foreground on loopback."""
    if config.engine == "vllm":
        command = os.environ.get("OPEN_STACK_VLLM_EXECUTABLE", "vllm")
        arguments = ["serve", config.model]
    else:
        command = os.environ.get("OPEN_STACK_SGLANG_PYTHON", sys.executable)
        arguments = ["-m", "sglang.launch_server", "--model-path", config.model]
    executable = shutil.which(command)
    if executable is None:
        raise FileNotFoundError(f"Serving executable unavailable for {config.engine}. Install that engine first.")
    if os.name == "nt" and executable.lower().endswith((".bat", ".cmd")):
        raise ValueError("Use a native serving executable on Windows.")
    arguments += ["--host", "127.0.0.1", "--port", str(config.port)]
    returncode = subprocess.run([executable, *arguments], check=False).returncode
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
    return {"name": endpoint.name, "status": endpoint.status, "url": endpoint.url}
