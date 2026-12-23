import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
import yaml
from typer.testing import CliRunner

from open_stack_llm.cli import app
from open_stack_llm.config.schemas import ChatEndpointConfig, InferConfig
from open_stack_llm.inference import serving
from open_stack_llm.inference.remote import ChatEndpointEngine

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
    monkeypatch.setattr("open_stack_llm.inference.remote.httpx.post", post)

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
    monkeypatch.setattr("open_stack_llm.inference.remote.httpx.post", Mock(return_value=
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
