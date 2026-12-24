# Contributing

Use Python 3.11 for development, matching the CI environment.

```sh
uv sync --locked --extra full
uv run --offline --no-sync pytest -q
uv build
```

Run the real CPU lifecycle test when changing training, artifact handling,
or inference. It builds a tiny checkpoint locally. Use the offline unit tests for quick checks. GPU checks require a supported CUDA environment.

## Add a recipe or backend

1. Add a YAML example under `configs/`. Put model-specific training recipes
   under `configs/recipes/<family>/` so the catalog test discovers them.
   Use a small local fixture or pin Hub inputs, and document the runtime.
2. Dry-run the recipe from the repository root. For example, run
   `uv run --offline --no-sync kettl train -c configs/train.yaml --dry-run`.
3. Put a training backend adapter in its own package and register the
   entry point described in the [backend guide](docs/training-backends.md).
   Use mocked runtime calls to verify routing, provenance, and artifact
   publication without GPU hardware.
4. Run the focused checks after the initial dependency sync.

```sh
uv run --offline --no-sync pytest -q tests/test_model_recipes.py tests/test_training_backends.py tests/test_gates.py
uv run --offline --no-sync python scripts/check_lean_install.py --allow-installed
```

The lightweight smoke script blocks heavyweight imports even when run
from a full development environment. Run it without `--allow-installed`
in a base-only environment to check that those packages are absent.

Keep user-facing changes, configuration examples, and tests in the same
pull request. Describe the behavior change and the commands you used to
verify it. Update the [changelog](CHANGELOG.md) for user-visible changes.

Follow the [code of conduct](CODE_OF_CONDUCT.md). Report vulnerabilities
using the [security guidance](SECURITY.md).
