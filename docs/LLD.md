# Open Stack low-level design

## Module contracts

| Module | Responsibility |
| --- | --- |
| `open_stack_llm.config` | YAML safe-load, discriminate on task, reject unknown keys, enforce cross-field rules. |
| `open_stack_llm.cli` | Verify command and task match, exit after dry-run validation, dispatch the backend, format output. |
| `open_stack_llm.trainers.sft` | Select TRL SFT or DPO, load local JSON or a Hugging Face dataset, configure PEFT, train and save. |
| `open_stack_llm.inference.local` | Load a checkpoint or adapter, place it on the requested device, tokenize and decode generated continuation tokens. |
| `open_stack_llm.synth` | Generate prompt-completion rows and publish staged JSONL. |
| `open_stack_llm.evals` | Read prediction rows, validate or score them, and emit an aggregate report. |

## Artifact reload

1. Resolve `model` relative to the working directory when it is a local path.
2. For a directory containing `adapter_config.json`, read metadata with
   `PeftConfig`. Require a base model reference and use its revision if present.
3. Load tokenizer files from the adapter directory when it contains
   `tokenizer_config.json`. Otherwise load the base tokenizer with the base
   revision. Instantiate the base causal LM and attach weights with
   `PeftModel.from_pretrained`.
4. Move the assembled model to `device` and enter evaluation mode. For other
   model values, use the existing Transformers loader.

Adapter directories must be paired with an accessible base checkpoint.
Inference loads QLoRA adapter weights on the regular base model, so capacity
planning must account for the base model's inference memory. Automatic
adapter detection covers local directories. Remote model IDs follow the
Transformers path.

## Data and failures

| Stage | Input to output | Failure behavior |
| --- | --- | --- |
| Synthesis | One prompt to JSONL rows with prompt and completion | Removes temporary output on error. Existing output survives a failed run. |
| SFT | Text or prompt-completion rows to model or adapter | Backend failure exits nonzero. Partial artifacts stay in staging. |
| DPO | Prompt, chosen and rejected rows to model or adapter | Backend failure exits nonzero. Partial artifacts stay in staging. |
| Inference | One prompt to continuation on stdout | Missing weights or base model fail the command. |
| Evaluation | Prediction rows to metric, count and score | Malformed rows identify the input line. Invalid judge verdicts fail the run. |

## Verification

- Default suite covers config validation, task routing, evaluation and
  synthesis failure behavior with mocked model dependencies.
- Install real training and generation dependencies with
  `uv sync --locked`. Run
  `uv run --no-sync pytest -q tests/test_cpu_lifecycle.py` and require a
  passed result. The test constructs the fixture checkpoint locally and
  verifies synthesis, LoRA training, artifact reload, and JSON Schema evaluation.
  It checks interoperability and artifact handling. It does not measure model quality.

## Planned production contracts

- Add per-task validation checks for input limits and dependency readiness.
  Keep these checks separate from the existing config-only dry run.
- Add row-level judge diagnostics and explicit failure policies before
  running judge evaluations unattended.

## Artifact publication protocol

1. Allocate a run ID and create a staging directory beside the final
   destination so publication stays on one filesystem.
2. Reserve the destination with a sibling lock directory. Write the resolved configuration and persist checkpoints under staging.
   Treat the run as incomplete while training or validation is active.
3. Load the artifact using the normal inference entry point, run a bounded
   one-token health prompt on CPU, and write the terminal manifest.
4. Publish by renaming the staging directory to a unique final directory.
   If publication fails, leave the previous successful artifact available
   and report the staging location for recovery. On restart, quarantine
   abandoned staging directories before cleanup. Remove a stale lock only after verifying that its writer has stopped.

Events should include run ID, stage, elapsed time, record count and error
type. Avoid embedding resolved secrets or raw data. Report generation
counts and invalid judge verdict counts separately from model quality scores.

The adapter loading contract uses the
[PEFT model API](https://huggingface.co/docs/peft/en/package_reference/peft_model).


The version 1 manifest contains a run ID, timestamps, terminal status,
redacted configuration, dependency versions, artifact kind and a SHA-256
fingerprint for a local dataset file. Existing output directories are
rejected. Select a fresh output directory to retry. The lock coordinates
training CLI processes targeting the same directory. Publication assumes
a local filesystem with atomic same-filesystem rename. Reload verification
requires enough host memory for the base model, including for QLoRA.

## Extended workflow boundaries

Vision-language SFT exposes the TRL multimodal data collator for full
fine-tuning and enables Datasets image decoding through the vision extra.
GRPO uses a text exact-match reward, and response distillation uses the
existing SFT path after labeling prompts with teacher outputs.
Benchmark invocation delegates to LM Evaluation Harness. Tool-use
synthesis uses scripted pure tool calls, and curation runs on local JSONL
without model execution. See [advanced workflows](advanced-workflows.md)
for input contracts and example commands.
