# Build and release Open Stack

## Verify distributions

```sh
uv sync --locked
uv build
uv pip install --reinstall --no-deps dist/open_stack_llm-1.0.0rc1-py3-none-any.whl
uv run --no-sync python scripts/check_installed_package.py
```

Use the wheel matching the current project version. The installed-package
check creates a temporary directory outside the checkout, exercises both
CLI entry points, and runs the real CPU lifecycle against the installed
wheel. It needs the development environment created by `uv sync` for pytest
and the locked backend dependencies.

The CI workflow runs source tests and wheel checks on Windows and Linux.
For a version tag matching `pyproject.toml`, the Linux job uploads the
wheel and source archive as downloadable CI artifacts.

## Container check

```sh
docker build -t open-stack-llm .
docker run --rm --entrypoint /bin/sh open-stack-llm -c "open-stack-llm init quickstart && cd quickstart && open-stack-llm eval -c eval.yaml"
```

The CI container job builds the image and runs this offline evaluation.
The image uses CPU-only PyTorch. The build constrains package versions with the project lockfile and downloads dependencies from the package indexes.

## Publish a release

Update the version and changelog together, update `uv.lock`, then validate
the build under CI before publishing. Download the artifacts from the
matching tag run. Creating a GitHub release or publishing to a package
index requires a repository or index account authorized for the project.
The CI workflow uploads CI artifacts. `.github/workflows/publish.yml` publishes
matching `v*` tag builds to PyPI via Trusted Publishing (using the `pypi`
GitHub environment) and pushes stable non-prerelease tags to
`ghcr.io/karansankhe/open-stack-llm`.
