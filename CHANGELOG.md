# Changelog

## Unreleased

## 1.0.0rc6

- Make the base `kettl` install lean (YAML/CLI/evals/dry-run only) with optional extras: `generate`, `train`, `qlora`, `vision`, and `full` (`scripts/check_lean_install.py`).
- Add Python SDK for kettl workflows and patches (`src/kettl/sdk.py`, `src/kettl/patch.py`, `tests/test_sdk.py`).
- Add Banking77 Python SDK and Kaggle T4 DDP cookbooks (`colab-cookbooks/banking77_python_sdk.ipynb`, `colab-cookbooks/kettl_banking77_kaggle_t4_ddp.ipynb`).
- Add release-gate example workflow, compatibility guide, and features/architecture docs.
- Run two-rank CPU DDP verification and lean-install matrix (Python 3.10–3.12) in CI.

## 1.0.0rc5

- Add weight patch workflows, comparison, and CLI commands (`docs/weight-patches.md`, `configs/patch.yaml`, `configs/weight-patch/`).
- Add checkpoint export and structured evaluation report helpers for artifact validation and release gates.
- Declare `safetensors>=0.4.3,<1` as a direct dependency.
- Extend GGUF smoke test coverage.

## 1.0.0rc4

- Add distributed training launchers for DDP, FSDP, DeepSpeed, and multi-node runs (`docs/distributed-training.md`, `configs/launch-*.yaml`).
- Add curated model recipe catalog for Pythia, Qwen2.5, SmolLM2, SmolVLM, and TinyLlama (`docs/model-recipes.md`, `configs/recipes/`).
- Add served-endpoint validation/gates and GGUF serving with smoke-test CI (`configs/check-served.yaml`, `configs/validate-served.yaml`, `configs/serve-gguf.yaml`, `.github/workflows/gguf-smoke.yml`).
- Refactor artifact inspection/validation and split endpoint and training-data config schemas.

## 1.0.0rc3

- Add artifact export and validation workflows (`configs/export.yaml`, `configs/validate-artifacts.yaml`, `docs/artifact-validation.md`).
- Add evaluation release gates and failure-driven data improvement (`configs/check.yaml`, `configs/improve.yaml`, `docs/release-gates.md`, `docs/failure-driven-data.md`).
- Add multi-backend training adapters for MLX and Unsloth (`configs/train-mlx.yaml`, `configs/train-unsloth.yaml`, `docs/training-backends.md`).
- Add GGUF inference support and dedicated workflow CLI commands.
- Add configurable FP16/float32 training precision, inference dtype, and full-epoch support for the Banking77 Colab benchmark notebook.

## 1.0.0rc2

- Add text pre-training from a checkpoint or random initialization.
- Update SFT, inference, provenance, publication, and config handling.
- Organize Colab notebooks under `colab-cookbooks/` and add the `kettl_vs_direct_banking77_t4` cookbook.
- Upgrade `uv` and `uv_build` to `0.14.0` for POSIX PAX-compliant PyPI source distributions.
- Polish README badges/description and update repository URLs to `kettl`.

## 1.0.0rc1

- Add vision SFT, GRPO, response distillation, benchmark integration, judge agreement, tool-use synthesis, and JSONL curation.
- Ship a wheel-based quickstart with bundled recipes and sample data.
- Add package metadata, a container build, and release artifact checks.
- Add vLLM and SGLang launch commands, compatible hosted inference, and
  managed Hugging Face endpoint creation.
- Add PyPI Trusted Publishing and GHCR release workflow.

## 0.1.0

- Add YAML-driven synthesis, SFT, DPO, inference, and evaluation.
- Support LoRA, CUDA QLoRA, and local model judges.
- Publish verified training artifacts with run manifests.
- Provide an offline CPU lifecycle test.
