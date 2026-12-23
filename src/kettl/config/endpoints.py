from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, PositiveFloat, model_validator

from .base import Config


class EndpointConfig(Config):
    base_url: str
    api_key_env: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    timeout: PositiveFloat = 60.0

    @model_validator(mode="after")
    def validate_url(self) -> "EndpointConfig":
        if any(character.isspace() or ord(character) < 32 for character in self.base_url):
            raise ValueError("Endpoint base_url contains whitespace or control characters.")
        url = urlsplit(self.base_url)
        if url.port == 0:
            raise ValueError("Endpoint port must be greater than zero.")
        loopback = url.hostname in {"localhost", "127.0.0.1", "::1"}
        if not url.hostname or url.username is not None or url.password is not None:
            raise ValueError("Use an endpoint URL with a hostname and no embedded credentials.")
        if url.scheme != "https" and not (url.scheme == "http" and loopback):
            raise ValueError("Use HTTPS for remote endpoints. HTTP is available on loopback.")
        if url.query or url.fragment:
            raise ValueError("Endpoint base_url cannot have a query or fragment.")
        return self


class ChatEndpointConfig(EndpointConfig):
    token_limit_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    send_temperature: bool = True


class ValidationEndpointConfig(EndpointConfig):
    model: str
    reported_model: str | None = None
    artifact: Literal["merged", "gguf_f16", "gguf_quantized"] = "gguf_quantized"
    runtime_profile: str | None = None
