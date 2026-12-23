from pathlib import Path

from ..config.artifacts import ValidateArtifactsConfig
from ..core import BaseInferenceEngine
from ..limits import enforce_limit


class GGUFEngine(BaseInferenceEngine):
    def __init__(self, path: Path, config: ValidateArtifactsConfig) -> None:
        try:
            from llama_cpp import Llama, llama_supports_gpu_offload
        except ImportError as exc:
            raise RuntimeError("Install llama-cpp-python to validate GGUF artifacts.") from exc
        if config.llama_gpu_layers and not llama_supports_gpu_offload():
            raise RuntimeError("The installed llama-cpp-python build cannot offload GPU layers.")
        self.config = config
        self.model = Llama(model_path=str(path), n_ctx=config.context_size, n_threads=config.threads,
                           n_threads_batch=config.threads, n_gpu_layers=config.llama_gpu_layers,
                           seed=0, verbose=False)

    def generate(self, prompt: str) -> str:
        enforce_limit("Prompt characters", len(prompt), self.config.max_input_chars)
        tokens = self.model.tokenize(prompt.encode("utf-8"), special=True)
        enforce_limit("GGUF prompt tokens", len(tokens), self.config.context_size - self.config.max_new_tokens)
        self.model.reset()
        result = self.model.create_completion(
            prompt=tokens, temperature=0.0, max_tokens=self.config.max_new_tokens,
        )
        return result["choices"][0]["text"]

    def close(self) -> None:
        self.model.close()
