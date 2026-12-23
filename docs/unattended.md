# Unattended operation

## Record and pin training inputs

Training resolves Hugging Face model and dataset references to immutable
commit SHAs before loading them. Set `model_revision`, `dataset_revision`,
or `teacher.revision` to a known full SHA to avoid a revision lookup. The
referenced files still need to be cached or accessible. The resolved
commits are passed to the corresponding model, tokenizer, or dataset
loader. PEFT adapters record the pinned base model revision.

The version 2 `run-manifest.json` records the resolved config, seed,
runtime dependency versions, requested and effective device, and host
architecture. It records a SHA-256 digest for the local JSON/JSONL
training file and a digest of top-level checkpoint files for local
models and teachers. Keep the inputs unchanged while training. Image
files referenced by dataset rows are not covered by the JSONL digest.
Use immutable storage or verify those files separately for vision runs.

## Interrupt and resume

Set `save_steps` to suit your recovery budget. Open Stack resumes from the
last complete checkpoint an operator selects. A hard process termination
cannot guarantee a checkpoint at the interruption point.

```sh
open-stack-llm --events train -c configs/train-unattended.yaml
open-stack-llm recover outputs/unattended
```

Run `recover` on the training host after an unclean exit leaves a
reservation behind. It checks the recorded PID and process creation
time, refuses live or unverifiable owners, and marks matching staging
artifacts interrupted. A normal exit or Ctrl+C releases the reservation
automatically. Keep the staging directory if you plan to resume.

For resume, set `resume_from` to the surviving staging directory's
`checkpoint-N` subdirectory and choose a fresh `output_dir`. Keep all
other training settings the same, including the seed, schedule,
dependencies, pinned revisions, local input digests, and execution
device. Use the full model or adapter checkpoint with Trainer state,
optimizer, scheduler, and RNG state. An already completed schedule
cannot be extended via this resume path. Resume reads a trusted local
checkpoint and publishes into a fresh destination after verification.
The old checkpoint and any already published artifact are preserved.

Locks coordinate Open Stack processes on the same host and local
filesystem. Legacy reservations without verifiable owner metadata
need manual inspection. Never remove a reservation while its owner may
still be writing.

## Diagnostics

Pass `--events` before the subcommand. Each structured event is a JSON
line on stderr with a run ID, task, stage, and outcome. Completed and
failed stage events carry elapsed milliseconds. Training stages cover
input resolution, training, reload, and publication. Run IDs match the
training manifest. Events contain error types and row numbers, without
prompts, verdict text, or credentials. Backend or human-readable lines
may also appear on stderr. Filter for events carrying a run ID.

Evaluation with `error_policy: skip` reports failed rows. Judge
evaluations also report invalid verdicts and their rate. This is a
subset of failed rows and does not turn invalid outputs into negative
human labels. With `error_policy: fail`, the job exits on the first
invalid row and emits its reason category when events are enabled.

## Work limits

| Workload | Optional settings |
| --- | --- |
| Training | `max_records` caps dataset rows before training. `max_steps` caps optimizer steps. A positive step cap uses TRL's step-based schedule. |
| Local generation | `max_input_chars` and `max_input_tokens` cap individual prompts. `max_new_tokens` caps decoded output. |
| Hosted generation | `max_input_chars` bounds local input. `max_new_tokens` and endpoint timeout bound the request. The server owns tokenization and context limits. |
| Evaluation and curation | `max_records` counts all nonblank source rows, including rows that fail validation. |
| Synthesis | `max_records` caps requested prompt-completion rows. Tool synthesis uses `max_generations` to cap total requested turn generations. |
| Benchmarking | `limit` caps examples per upstream benchmark task. |

Set explicit limits in unattended configs. Hard limit breaches abort
dataset jobs even with skip policies. Synthesis and curation leave an
existing destination intact on a hard failure. Training's row limit is
checked after dataset loading. It does not bound downloads or the
dataset parser's memory. Use a Datasets cache path without braces for
large runs. Open Stack uses in-memory datasets for brace-containing cache
paths because Datasets can misparse them during checkpoint recovery. Process-level time, RAM, concurrency and GPU
quotas belong in the host scheduler or container.

## CPU measurement

Install the vision extra before profiling both CPU smoke tests.

```sh
uv sync --locked --extra vision
uv run --no-sync python scripts/profile_cpu_smoke.py
```

The script reports elapsed wall time and the largest sampled process-tree
RSS at a 100 ms interval. It runs tiny local checkpoints and covers
startup, synthesis, training, checkpoint resume, reload, inference,
evaluation, and vision SFT. This is an end-to-end smoke measurement.
Benchmark your own checkpoint, input lengths, devices, and concurrency
before setting production limits.



Measured on the local Windows x86-64 host with 8 logical CPUs, Python
3.11.14, and one OpenMP thread: both offline CPU smoke tests completed
in 39.61 seconds end to end, with 438.3 MiB peak sampled process RSS.
These figures describe one small-fixture run on this host and do not
estimate GPU, hosted inference, or production workload capacity.
