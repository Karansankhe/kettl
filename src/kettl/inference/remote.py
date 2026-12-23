import os

import httpx

from ..config.endpoints import EndpointConfig, ValidationEndpointConfig
from ..config.schemas import InferConfig
from ..core import BaseInferenceEngine
from ..limits import enforce_limit


class _EndpointEngine(BaseInferenceEngine):
    def __init__(self, endpoint: EndpointConfig) -> None:
        self.endpoint = endpoint
        self.headers: dict[str, str] = {}
        if endpoint.api_key_env:
            token = os.environ.get(endpoint.api_key_env)
            if not token:
                raise ValueError(f"Set the {endpoint.api_key_env} environment variable before inference.")
            self.headers["Authorization"] = f"Bearer {token}"

    def _post(self, route: str, payload: dict):
        try:
            response = httpx.post(
                self.endpoint.base_url.rstrip("/") + route,
                json=payload,
                headers=self.headers,
                timeout=self.endpoint.timeout,
                follow_redirects=False,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(f"Inference endpoint returned HTTP {exc.response.status_code}.") from None
        except httpx.RequestError as exc:
            raise RuntimeError(f"Inference endpoint request failed ({type(exc).__name__}).") from None
        return response


class ChatEndpointEngine(_EndpointEngine):
    """Generate text using an OpenAI-compatible Chat Completions endpoint."""

    def __init__(self, config: InferConfig) -> None:
        if config.endpoint is None:
            raise ValueError("An endpoint config is required.")
        super().__init__(config.endpoint)
        self.config = config

    def generate(self, prompt: str) -> str:
        enforce_limit("Prompt characters", len(prompt), self.config.max_input_chars)
        endpoint = self.config.endpoint
        assert endpoint is not None
        payload = {
            "model": self.config.model,
            "messages": [{"role": "user", "content": prompt}],
            endpoint.token_limit_field: self.config.max_new_tokens,
        }
        if endpoint.send_temperature:
            payload["temperature"] = self.config.temperature
        response = self._post("/chat/completions", payload)

        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, TypeError, KeyError, IndexError):
            raise RuntimeError("Inference endpoint returned an invalid chat completion.") from None
        if not isinstance(content, str):
            raise RuntimeError("Inference endpoint returned no text completion.")
        return content


class CompletionEndpointEngine(_EndpointEngine):
    """Evaluate server output without applying a chat template to suite prompts."""

    def __init__(self, endpoint: ValidationEndpointConfig, *, max_tokens: int, max_input_chars: int) -> None:
        super().__init__(endpoint)
        self.target = endpoint
        self.max_tokens = max_tokens
        self.max_input_chars = max_input_chars

    def generate(self, prompt: str) -> str:
        enforce_limit("Prompt characters", len(prompt), self.max_input_chars)
        response = self._post("/completions", {
            "model": self.target.model, "prompt": prompt,
            "max_tokens": self.max_tokens, "temperature": 0, "stream": False,
        })
        try:
            body = response.json()
            model = body["model"]
            content = body["choices"][0]["text"]
        except (ValueError, TypeError, KeyError, IndexError):
            raise RuntimeError("Inference endpoint returned an invalid text completion.") from None
        if model != (self.target.reported_model or self.target.model):
            raise RuntimeError("Inference endpoint reported a different model than configured.")
        if not isinstance(content, str):
            raise RuntimeError("Inference endpoint returned no text completion.")
        return content

