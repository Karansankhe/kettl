# Kettl features and architecture

Kettl is an open-source Python library and YAML-driven CLI for developing and releasing small language models and other open-weight models. It connects training, evaluation, artifact export, and deployment checks so teams can make release decisions from versioned recipes and measurable results.

## What you can do

| Area | Commands | What Kettl provides |
| --- | --- | --- |
| Setup | `init` | Create starter YAML and JSONL files from the installed package. Use dry runs to catch invalid settings before starting a job. |
| Data preparation | `synth`, `synth-tools`, `curate` | Generate prompt–completion examples or scripted multi-turn tool conversations. Validate rows against required fields or JSON Schema and remove exact duplicates. |
| Training | `train` | Continue causal text pre-training or initialize from an architecture config. Run SFT, LoRA, CUDA QLoRA, DPO, exact-match GRPO, teacher-response distillation, or full-weight vision-language SFT where supported. |
| Training backends | `train`, `launch` | Use TRL by default, Unsloth for CUDA text LoRA SFT, or MLX for Apple Silicon text LoRA SFT. Installed plugins can register trainers. Distributed launch supports DDP and CUDA full-weight recipes for FSDP and DeepSpeed. |
| Inference and benchmarks | `infer`, `benchmark` | Generate from a local Transformers checkpoint or PEFT adapter, call an OpenAI-compatible chat endpoint, or run standard tasks through LM Evaluation Harness. |
| Evaluation | `eval` | Score JSONL predictions or generate missing predictions. Evaluate exact match, JSON Schema, custom Python metrics, or rubric-based LLM judging. Compare judge verdicts with human labels and export scored predictions. |
| Failure-driven improvement | `improve` | Rank invalid labels and class confusions, mine train-only hard negatives, flag conflicting labels and exact normalized holdout overlaps, and draft synthesis requests or examples for review. |
| Weight-space programming | `patch fingerprint`, `patch inspect`, `patch apply`, `patch compare` | Inspect and apply externally produced tensor edits, preserve the original checkpoint, and compare direct edits with LoRA and optionally a prompt-only intervention. |
| Export and deployment | `export`, `serve`, `deploy` | Export PEFT LoRA or full Transformers checkpoints to F16 and quantized GGUF. Launch installed vLLM, SGLang, or llama.cpp servers on loopback. Request a protected Hugging Face endpoint and optionally wait for readiness. |
| Release control | `validate-artifacts`, `check`, `recover` | Evaluate exported artifacts and served responses. Gate quality and latency against an approved baseline. Release stale training reservations and retain diagnostics for eligible checkpoint recovery. |

See the [model recipe catalog](model-recipes.md), [training backend guide](training-backends.md), and [configuration reference](playbook/configuration.md) for supported combinations and runtime requirements.

## How the pieces fit together

```mermaid
flowchart TD
    YAML["Versioned YAML recipes"] --> CLI["CLI and typed config loader"]
    DATA["Training JSONL or pinned Hub dataset"] --> TRAIN["Training backend"]
    CLI --> TRAIN
    TRAIN --> CAND["Candidate checkpoint or adapter"]
    PATCH["External tensor patch and pinned base"] --> INSPECT["Fingerprint, inspect, and apply"]
    CLI --> INSPECT
    INSPECT --> CAND
    CAND --> EXPORT["Export floating-point and quantized artifacts"]
    EXPORT --> SERVE["Serving engine or compatible endpoint"]
    HOLDOUT["Held-out suite and named slices"] --> EVAL["Artifact and endpoint evaluation"]
    EXPORT --> EVAL
    SERVE --> EVAL
    EVAL --> REPORT["Predictions, JSON report, and CSV"]
    REPORT --> GATE["Release gate and approved baseline"]
    REPORT --> REVIEW["Review failure patterns"]
    REVIEW --> DATA
```

Each CLI invocation runs one task. Recipes connect through files such as JSONL datasets, safetensors checkpoints, GGUF files, and JSON reports. Teams can run those steps independently, retain intermediate evidence, and pass the same evaluation suite from local inference to the deployed endpoint.

### Code and runtime boundaries

| Layer | Source | Responsibility |
| --- | --- | --- |
| Commands and contracts | [CLI](../src/kettl/cli.py), [patch commands](../src/kettl/patch_commands.py), [config loader](../src/kettl/config/__init__.py) | Parse YAML, validate task-specific fields, and dispatch workflows. |
| Training | [backend registry](../src/kettl/trainers/backends.py), [TRL trainer](../src/kettl/trainers/sft.py), [launcher](../src/kettl/trainers/launch.py) | Use established training libraries. Distributed execution uses `torchrun` on machines already allocated by the operator or scheduler. |
| Provenance and publication | [training publication](../src/kettl/trainers/publication.py), [artifact publication](../src/kettl/artifacts/files.py) | Resolve Hub revisions, fingerprint local inputs, reserve destinations, record manifests, and publish completed directories from staging. |
| Weight changes | [checkpoint inventory](../src/kettl/patches/checkpoint.py), [patch workflow](../src/kettl/patches/workflow.py) | Fingerprint the base, check tensor compatibility, calculate the diff, and apply the edit to a staged copy. |
| Inference and deployment | [inference adapters](../src/kettl/inference), [exporter](../src/kettl/artifacts/export.py) | Load checkpoints, wrap llama.cpp conversion and quantization, and dispatch to the selected server or endpoint. |
| Evaluation and release | [evaluation runner](../src/kettl/evals/runner.py), [artifact validation](../src/kettl/artifacts/validate.py), [release gates](../src/kettl/evals/gates.py), [patch comparison](../src/kettl/patches/compare.py) | Apply one scoring policy across candidates, retain per-row predictions, and check absolute and baseline-relative release limits. |

### Files that carry the workflow

| Handoff | What to retain |
| --- | --- |
| Training inputs | YAML recipe, local file digest or immutable Hub revision, selected subset or split, and seed |
| Training output | Full safetensors checkpoint or PEFT adapter, with a manifest recording backend, device, and dependency provenance |
| Weight patch | `manifest.json` with the base and payload digests, editor provenance, and operation, plus `tensors.safetensors` |
| Patched checkpoint | Model and tokenizer assets plus `weight-patch.json` with per-tensor changes and the output digest |
| Export bundle | Transformers checkpoint, F16 GGUF, quantized GGUF, and a manifest with file digests and tool provenance |
| Evaluation and release | Held-out suite fingerprint, optional slice fingerprint, predictions, `report.json`, CI gate verdict, and approved baseline report |

Training reloads the staged model before publication. In distributed mode, all ranks participate in training and rank zero publishes the output. Patch application validates both inputs and checks tensor names, shapes, dtypes, and finite values. It publishes a fresh checkpoint directory. Export and evaluation stage their outputs before publication as well.

## Worked example — a Banking77 weight patch

Suppose a support model repeatedly misclassifies card-arrival queries. Use development failures to describe the problem to an external editor. Before testing candidates, freeze a separate holdout with a **target** slice for card arrival and an **unrelated** slice for other intents. Set quality and latency limits before looking at the results.

1. **Prepare comparable candidates.** Retain the base model. Train a LoRA candidate on the training split and obtain a direct patch from the external editor. Optionally test a prompt change on the same served base artifact.
2. **Inspect and apply.** Review the per-tensor diff, then create a separate checkpoint. The original remains available for rollback.
3. **Export and serve.** Convert to F16 and quantized GGUF. Launch the candidate under a known alias and pin the local GGUF digest.
4. **Score and gate.** Match the held-out rows, labels, runtime profile, and scoring rule. Set limits for target improvement, unrelated regressions, invalid labels, and served p95 latency.
5. **Record the cost of every attempt.** Include editing, training, evaluation, and failed attempts. `patch compare` reports the cumulative time and cost through the first candidate that passes.

```sh
kettl patch inspect -c configs/patch.yaml
kettl patch apply -c configs/patch.yaml
kettl export -c configs/weight-patch/export.yaml
kettl serve -c configs/weight-patch/serve.yaml
# Run the following commands in a second terminal once the server is ready.
kettl validate-artifacts -c configs/weight-patch/validate.yaml
kettl check -c configs/weight-patch/gate.yaml
kettl patch compare -c configs/weight-patch/compare.yaml
```

Use the [weight patch guide](weight-patches.md) to prepare the inputs, approved baseline, and attempt ledger. The sample gate thresholds are policy settings. The measured results come from running the held-out suite on the target deployment.

## Operational boundaries

- **Training support varies by backend.** TRL covers the wider method set. Unsloth and MLX cover specific text LoRA paths. Distributed launch coordinates workers and leaves machine provisioning to the operator or scheduler.
- **Weight edits come from an external editor.** Kettl verifies the patch and measures its behavior. The attempt ledger includes time and cost measured outside Kettl.
- **Local and remote identity checks have different evidence.** A local GGUF launch can verify its file digest. A remote response confirms its reported model name. Verifying remote artifact bytes requires deployment provenance.
- **Verification has several levels.** Dry runs check configuration. Offline tests exercise local contracts. Opt-in integration tests exercise distributed CPU training and real GGUF tooling. Quality and latency measurements require the held-out suite and target runtime.

See [artifact validation](artifact-validation.md), [release gates](release-gates.md), and the [operator playbook](PLAYBOOK.md) for hands-on procedures.
