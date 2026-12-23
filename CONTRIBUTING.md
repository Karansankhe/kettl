# Contributing

Use Python 3.11 for development, matching the CI environment.

```sh
uv sync --locked
uv run --no-sync pytest -q
uv build
```

Run the real CPU lifecycle test when changing training, artifact handling,
or inference. It builds a tiny checkpoint locally. Use the offline unit tests for quick checks. GPU checks require a supported CUDA environment.

Keep user-facing changes, configuration examples, and tests in the same
pull request. Describe the behavior change and the commands you used to
verify it. Update the [changelog](CHANGELOG.md) for user-visible changes.

Follow the [code of conduct](CODE_OF_CONDUCT.md). Report vulnerabilities
using the [security guidance](SECURITY.md).
