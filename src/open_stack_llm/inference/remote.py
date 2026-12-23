import os

import httpx

from ..config.schemas import InferConfig
from ..core import BaseInferenceEngine
from ..limits import enforce_limit


class ChatEndpointEngine(BaseInferenceEngine):
    """Generate text using an OpenAI-compatible Chat Completions endpoint."""

    def __init__(self, config: InferConfig) -> None:
        endpoint = config.endpoint
        if endpoint is None:
            raise ValueError("An endpoint config is required.")
        self.endpoint = endpoint
        self.config = config
        self.headers: dict[str, str] = {}
        if endpoint.api_key_env:
            token = os.environ.get(endpoint.api_key_env)
            if not token:
                raise ValueError(f"Set the {endpoint.api_key_env} environment variable before inference.")
            self.headers["Authorization"] = f"Bearer {token}"

    def generate(self, prompt: str) -> str:
        enforce_limit("Prompt characters", len(prompt), self.config.max_input_chars)
        endpoint = self.endpoint
        payload = {
            "model": self.config.model,
            "messages": [{"role": "user", "content": prompt}],
            endpoint.token_limit_field: self.config.max_new_tokens,
        }
        if endpoint.send_temperature:
            payload["temperature"] = self.config.temperature

        try:
            response = httpx.post(
                endpoint.base_url.rstrip("/") + "/chat/completions",
                json=payload,
                headers=self.headers,
                timeout=endpoint.timeout,
                follow_redirects=False,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(f"Inference endpoint returned HTTP {exc.response.status_code}.") from None
        except httpx.RequestError as exc:
            raise RuntimeError(f"Inference endpoint request failed ({type(exc).__name__}).") from None

        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, TypeError, KeyError, IndexError):
            raise RuntimeError("Inference endpoint returned an invalid chat completion.") from None
        if not isinstance(content, str):
            raise RuntimeError("Inference endpoint returned no text completion.")
        return content

