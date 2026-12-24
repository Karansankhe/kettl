# Kettl compatibility

## Install profiles

| Install | Intended workloads |
| --- | --- |
| `pip install kettl` | Score existing predictions, check release reports, curate JSONL, use hosted chat endpoints, and run endpoint-only GGUF evaluation. Local model dependencies are optional. |
| `pip install "kettl[generate]"` | Local Transformers and PEFT inference, model-generated evaluations, local synthesis, weight patches, and export. GGUF conversion and local GGUF evaluation also require their documented llama.cpp tools. |
| `pip install "kettl[train]"` | Text training and distributed TRL recipes, plus local generation. |
| `pip install "kettl[vision]"` or `pip install "kettl[full]"` | The text training stack and Pillow for vision-language recipes. |
| `pip install "kettl[qlora]"` | The text training stack and bitsandbytes for CUDA QLoRA. |

The lightweight base applies to builds containing this packaging change.
Existing releases keep their published dependency metadata. A fresh
installation for local training should request the appropriate extra.

## Version matrix

| Component | Declared compatibility | Verification |
| --- | --- | --- |
| Python | 3.10+ | Lightweight CI covers 3.10, 3.11, and 3.12 on Linux. The full CPU lifecycle targets Python 3.11 on Linux and Windows. |
| PyTorch | `>=2.6,<3` | CPU lifecycle exercises the lockfile version. CUDA builds must match the GPU and driver. |
| Transformers | `>=4.56.1,<4.58` | Local inference, training, and reload are checked with the lockfile version. |
| TRL | `>=0.23.1,<0.24` | The CPU lifecycle exercises the lockfile version. |
| PEFT | `>=0.17.1,<0.18` | CPU LoRA save and reload are covered. |
| Datasets | `>=3,<5` | Local fixtures exercise dataset loading. |
| bitsandbytes | `>=0.46.1,<0.49` | CUDA QLoRA requires a compatible runtime. CPU tests mock the quantized loading path. |
| Pillow | `>=10,<13` | The full CI profile includes the vision extra and a tiny image-text smoke test. |
| Unsloth, MLX, DeepSpeed, llama.cpp and other serving tools | Installed independently | Check the relevant backend guide and validate the combination on the target runtime. |

The declared dependency ranges allow compatible versions. CI checks the
specific versions selected by `uv.lock`. See the
[CI matrix](../.github/workflows/cpu-lifecycle.yml) and
[backend guide](training-backends.md) for the matching jobs and limitations.

## Gate a candidate in GitHub Actions

Run the [manual example workflow](../.github/workflows/release-gate-example.yml)
with [the example policy](../configs/check-example.yaml). Its inputs are
small fixture reports. To use it on a real release, configure a path to
your candidate report and a saved, approved baseline. Generate or
download both reports in a preceding CI step and choose match fields
that identify the evaluation suite and runtime. Keep the baseline
versioned independently of the candidate. The gate step preserves the
CLI exit status and uploads the JSON verdict. See the
[release gate reference](release-gates.md).
