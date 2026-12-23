# Operations and troubleshooting

[Back to the playbook](../PLAYBOOK.md) ? [Workflow recipes](workflows.md)

## Before a job

1. Choose the runtime and install optional extras or engines needed by the recipe.
2. Keep dataset, intended output, and credentials separate. Record the config
   and choose a new training output directory.
3. Run the recipe with `--dry-run`. For unattended jobs, set caps and enable
   events. Budget host memory for the model's CPU reload check.
4. Stage a tiny trial before increasing model size, records, or training steps.
   For a cloud run, verify hardware availability, account access, spending
   limits, and the process for stopping the endpoint.

```sh
open-stack-llm --events train -c configs/train-unattended.yaml --dry-run
open-stack-llm --events train -c configs/train-unattended.yaml
```

## During and after a job

Structured events go to stderr with a run ID, task, stage, outcome, and
elapsed milliseconds for timed stages. Training stages include revision
resolution, training, reload, and publication. Progress and error messages
can also appear on stderr. Filter lines containing the JSON `run_id` field
when ingesting events. Evaluation puts its result document on stdout.

Inspect the published training directory for `run-manifest.json`, a
completed status, and a passed reload check. The manifest includes effective
device, seed, Hub revisions, dependency versions, and local fingerprints
where applicable. Local dataset hashing covers the JSON or JSONL file.
It does not fingerprint image files named by rows.

Record evaluation coverage as well as the score. A report with skipped
rows describes the rows that passed validation and scoring. If a judge is
enabled, inspect invalid verdict counts separately. Use a representative,
held-out human-labeled set for real judge agreement measurements.

## Recover an interrupted training run

1. Look for the staging location printed by the failed training command.
   A regular exit or Ctrl+C normally releases the reservation and preserves
   staged files. If a process died without cleanup, run `recover` on the
   same host after the process exits:

   ```sh
   open-stack-llm --events recover outputs/unattended
   ```

2. Inspect the staging manifest and select a complete `checkpoint-N`.
   It needs model or adapter weights, trainer state, optimizer and
   scheduler state, and RNG state. A hard termination can leave a partial
   checkpoint. Select the last complete one.
3. Copy the original training YAML. Set `resume_from` to that checkpoint and
   choose a fresh `output_dir`. Preserve all other settings, input contents,
   pinned revisions, dependency versions, and the effective device.
4. Validate, then run the new YAML with `train`. The source checkpoint
   remains available and the new destination publishes after verification.

If the reservation owner is still running, on another host, or unverifiable,
`recover` refuses to release it. Inspect legacy reservations with the operator
responsible for the host. See the [unattended operation guide](../unattended.md)
for checkpoint compatibility rules and hard limits.

## Serving and managed endpoints

Use two terminals for local serving. In the first, run
`open-stack-llm serve -c configs/serve-vllm.yaml`. In the second, run
`open-stack-llm infer -c configs/infer-endpoint.yaml`. Choose the SGLang
recipe for that runtime. The sample binds to `127.0.0.1:8000`. Both
configs must agree on the port and the server's model name.

For a hosted API, configure the credential environment variable outside YAML.
Use `open-stack-llm infer -c configs/infer-openai.yaml` after setting the
token and choosing an available model. For a managed service, validate
`configs/deploy-hf.yaml` with the deploy dry run. Execution requires billing
authorization and requests a protected endpoint for a Hub checkpoint. Check
readiness and stop or remove the endpoint through the provider console when
you are finished. See [Serving and managed endpoints](../serving.md).

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Unknown YAML field or incorrect task | Match the subcommand to `task` and check the [configuration chapter](configuration.md). A path must be relative to the working directory or absolute. |
| Dataset not found or cannot be loaded | Check the dataset path, expected row schema, and earliest failing row. Use a Datasets cache path without braces for large jobs. |
| Cannot resolve a Hub revision | Check repo ID, access, and network. A known full commit can avoid revision lookup, but required files must still be cached or accessible. |
| Training output already exists | Choose a new output directory. Use the manifest to identify the completed artifact. |
| Output is reserved | Verify the old process has exited, then use `recover` on the original host. |
| Checkpoint rejected on resume | Check completeness, selected step, input fingerprints, the original schedule, dependencies, and execution device. |
| Adapter cannot load | Make its base model and recorded revision available. Ensure the process has enough RAM for the base model. |
| Judge response is invalid | Verify the rubric asks for a binary verdict and allows enough output tokens. Inspect invalid-verdict count before interpreting agreement. |
| Endpoint returns 401, 404, or times out | Check the credential variable, base path, served model ID, port, and endpoint readiness. |
| Benchmark command is unavailable | Install LM Evaluation Harness and configure PATH or `OPEN_STACK_LM_EVAL_EXECUTABLE`. |
| A prompt or record cap aborts work | Reduce input size or count. Increase a limit after measuring the target device and checking resource budgets. |

## Verification and production rollout

```sh
uv sync --locked --extra vision
uv run --no-sync pytest -q
uv build
uv run --no-sync python scripts/profile_cpu_smoke.py
```

The CPU smoke profiler measures wall time and sampled process RSS on tiny
fixtures. Use the same methodology with relevant input sizes, models, and
hardware before setting operational budgets. Source and wheel CI are
configured for Windows and Linux. Docker and external runtime validation
depend on the environment running those checks.

The [release guide](../releases.md) covers the installed-wheel check,
container evaluation, release artifacts, and publication prerequisites.
A production acceptance check should verify the actual GPU or service
being used, including real DPO and QLoRA if those workflows are in scope,
held-out judge quality if evaluations drive decisions, and a serving
request followed by provider cleanup.
