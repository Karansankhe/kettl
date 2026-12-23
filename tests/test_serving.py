import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
import yaml
from typer.testing import CliRunner

from kettl.cli import app
from kettl.config.endpoints import ValidationEndpointConfig
from kettl.config.schemas import ChatEndpointConfig, DeployConfig, InferConfig, ServeConfig
from kettl.inference import serving
from kettl.inference.remote import ChatEndpointEngine, CompletionEndpointEngine

runner = CliRunner()


def test_hosted_chat_completion_cli(tmp_path, monkeypatch):
    config = tmp_path / "infer.yaml"
    config.write_text(yaml.safe_dump({
        "task": "infer", "model": "example-model", "prompt": "Hello",
        "endpoint": {
            "base_url": "https://provider.example/v1", "api_key_env": "TEST_KEY",
            "token_limit_field": "max_completion_tokens", "send_temperature": False,
        },
    }), encoding="utf-8")
    monkeypatch.setenv("TEST_KEY", "test-only")
    request = httpx.Request("POST", "https://provider.example/v1/chat/completions")
    post = Mock(return_value=httpx.Response(
        200, request=request, json={"choices": [{"message": {"content": "Hi"}}]},
    ))
    monkeypatch.setattr("kettl.inference.remote.httpx.post", post)

    assert runner.invoke(app, ["infer", "-c", str(config), "--dry-run"]).exit_code == 0
    post.assert_not_called()
    result = runner.invoke(app, ["infer", "-c", str(config)])
    assert result.exit_code == 0, result.output
    assert result.output.strip() == "Hi"
    post.assert_called_once_with(
        str(request.url),
        json={"model": "example-model", "messages": [{"role": "user", "content": "Hello"}],
              "max_completion_tokens": 64},
        headers={"Authorization": "Bearer test-only"}, timeout=60.0, follow_redirects=False,
    )


@pytest.mark.parametrize("base_url", [
    "http://remote.example/v1", "https://key@provider.example/v1",
    "https://provider.example/v1?key=test",
])
def test_disallow_unsafe_config_urls(base_url):
    with pytest.raises(ValueError):
        ChatEndpointConfig(base_url=base_url)


def test_endpoint_error_does_not_expose_response_body(monkeypatch):
    request = httpx.Request("POST", "http://127.0.0.1:8000/v1/chat/completions")
    monkeypatch.setattr("kettl.inference.remote.httpx.post", Mock(return_value=
        httpx.Response(401, request=request, text="secret response"),
    ))
    config = InferConfig(
        task="infer", model="tiny", prompt="Hello",
        endpoint=ChatEndpointConfig(base_url="http://127.0.0.1:8000/v1"),
    )
    with pytest.raises(RuntimeError, match=r"^Inference endpoint returned HTTP 401\.$"):
        ChatEndpointEngine(config).generate("Hello")


@pytest.mark.parametrize("engine,expected", [
    ("vllm", ["serve", "org/model"]),
    ("sglang", ["-m", "sglang.launch_server", "--model-path", "org/model"]),
])
def test_serving_commands(tmp_path, monkeypatch, engine, expected):
    config = tmp_path / "serve.yaml"
    config.write_text(f"task: serve\nengine: {engine}\nmodel: org/model\nport: 9000\n",
                      encoding="utf-8")
    monkeypatch.setattr(serving.shutil, "which", Mock(return_value="engine"))
    process = Mock(return_value=SimpleNamespace(returncode=7))
    monkeypatch.setattr(serving.subprocess, "run", process)
    assert runner.invoke(app, ["serve", "-c", str(config), "--dry-run"]).exit_code == 0
    process.assert_not_called()
    result = runner.invoke(app, ["serve", "-c", str(config)])
    assert result.exit_code == 7, result.output
    process.assert_called_once_with(
        ["engine", *expected, "--host", "127.0.0.1", "--port", "9000"], check=False,
    )


def test_managed_deploy_requires_execution_and_uses_protected_endpoint(tmp_path, monkeypatch):
    config = tmp_path / "deploy.yaml"
    config.write_text(yaml.safe_dump({
        "task": "deploy", "name": "example", "model": "org/model", "accelerator": "gpu",
        "instance_type": "example-type", "instance_size": "x1", "vendor": "aws", "region": "us-east-1",
    }), encoding="utf-8")
    api = Mock()
    api.create_inference_endpoint.return_value = SimpleNamespace(
        name="example", status="pending", url=None,
    )
    factory = Mock(return_value=api)
    monkeypatch.setattr(serving, "HfApi", factory)
    assert runner.invoke(app, ["deploy", "-c", str(config), "--dry-run"]).exit_code == 0
    factory.assert_not_called()
    result = runner.invoke(app, ["deploy", "-c", str(config)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {"name": "example", "status": "pending", "url": None}
    options = api.create_inference_endpoint.call_args.kwargs
    assert options["type"] == serving.InferenceEndpointType.PROTECTED
    assert options["token"] is True


def test_llama_cpp_serves_verified_gguf_on_loopback(tmp_path, monkeypatch):
    from hashlib import sha256

    model = tmp_path / "model.gguf"
    data = b"GGUF" + bytes(32)
    model.write_bytes(data)
    config = ServeConfig(task="serve", engine="llama.cpp", model=str(model), alias="candidate",
                         gguf_sha256=sha256(data).hexdigest(), gpu_layers=0)
    monkeypatch.setattr(serving.shutil, "which", Mock(return_value="llama-server"))
    assert serving.serving_command(config) == [
        "llama-server", "--model", str(model), "--alias", "candidate", "--parallel", "1",
        "--ctx-size", "2048", "--n-gpu-layers", "0", "--host", "127.0.0.1", "--port", "8000",
    ]
    model.write_bytes(data + b"different")
    with pytest.raises(ValueError, match="digest does not match"):
        serving.serving_command(config)


def test_managed_endpoint_can_wait_for_readiness(monkeypatch):
    from huggingface_hub.errors import InferenceEndpointTimeoutError

    pending = Mock()
    pending.wait.return_value = SimpleNamespace(name="example", status="running", url="https://endpoint.example")
    api = Mock()
    api.create_inference_endpoint.return_value = pending
    monkeypatch.setattr(serving, "HfApi", lambda: api)
    config = DeployConfig(task="deploy", name="example", model="org/model", accelerator="gpu",
                          instance_type="type", instance_size="size", region="region", vendor="aws",
                          wait_timeout_seconds=30)
    assert serving.deploy(config)["status"] == "running"
    pending.wait.assert_called_once_with(timeout=30)
    pending.wait.side_effect = InferenceEndpointTimeoutError("secret detail")
    with pytest.raises(RuntimeError, match="was created but did not become ready in time"):
        serving.deploy(config)


def test_raw_completion_uses_a_real_loopback_http_connection():
    calls = []

    class Server(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, request))
            response = b'{"model":"candidate","choices":[{"text":" pass"}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    with HTTPServer(("127.0.0.1", 0), Server) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            endpoint = ValidationEndpointConfig(
                base_url=f"http://127.0.0.1:{server.server_port}/v1", model="candidate",
            )
            engine = CompletionEndpointEngine(endpoint, max_tokens=4, max_input_chars=100)
            assert engine.generate("classification prompt") == " pass"
        finally:
            server.shutdown()
            worker.join(timeout=5)
    assert calls == [("/v1/completions", {
        "model": "candidate", "prompt": "classification prompt",
        "max_tokens": 4, "temperature": 0, "stream": False,
    })]
