# Inference servers and managed endpoints

Open Stack can run local Transformers inference, launch an installed
serving engine, or send a prompt to an OpenAI-compatible chat endpoint.

## vLLM and SGLang

Install the selected engine according to its upstream requirements. GPU
serving is typically run on Linux in an environment dedicated to the
engine. If that environment is separate, set
`OPEN_STACK_VLLM_EXECUTABLE` to its vLLM executable or
`OPEN_STACK_SGLANG_PYTHON` to its Python executable.

```sh
open-stack-llm serve -c configs/serve-vllm.yaml --dry-run
open-stack-llm serve -c configs/serve-vllm.yaml
```

To launch SGLang instead, use `configs/serve-sglang.yaml`. Both sample
configs bind to 127.0.0.1:8000. Stop the foreground server with Ctrl+C.
In another terminal, run:

```sh
open-stack-llm infer -c configs/infer-endpoint.yaml
```

The inference model ID must match the server's advertised model name.
The sample uses an instruction-tuned model with a chat template. See the
[vLLM server docs](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/)
and [SGLang deployment example](https://github.com/QwenLM/Qwen3/blob/main/docs/source/deployment/sglang.md).

## Hosted Chat Completions

Use the provider's API base URL with the version prefix, such as `/v1`.
Open Stack appends `/chat/completions`. Put the bearer token in the
environment variable named by `endpoint.api_key_env`. Never put it in
YAML. Remote URLs require HTTPS. Open Stack does not follow redirects.

The OpenAI example uses `configs/infer-openai.yaml` and
`OPENAI_API_KEY`. For models that reject a temperature parameter, set
`endpoint.send_temperature: false`. Use `--interactive` for successive
independent requests. The adapter supports plain text Chat Completions.
Provider-specific tool calls, streams, and non-compatible APIs require
separate adapters. See the
[Chat Completions API](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create).

## Managed Hugging Face deployment

```sh
open-stack-llm deploy -c configs/deploy-hf.yaml --dry-run
open-stack-llm deploy -c configs/deploy-hf.yaml
```

Dry run validates YAML without contacting Hugging Face. Execution submits
creation of a protected endpoint for an existing Hub model and can incur
charges. Use your Hub credentials and verify available hardware, region,
and permissions before execution. The command returns the endpoint name,
status, and URL when available. Endpoint provisioning is asynchronous.
Manage the endpoint in the provider console. It can be configured for
Open Stack remote chat inference if the deployed container exposes an
OpenAI-compatible Chat Completions route.

See [Hugging Face Inference Endpoints](https://huggingface.co/docs/huggingface_hub/guides/inference_endpoints).
Open Stack tests validate command dispatch and HTTP request shaping using
mocks. They do not provision hardware or make paid requests.
