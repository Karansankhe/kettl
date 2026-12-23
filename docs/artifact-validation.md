# Export and validate a production artifact

Kettl exports causal text PEFT LoRA adapters and local full checkpoints to
a Transformers checkpoint, an F16 GGUF reference, and a quantized GGUF
deployment candidate. Full-checkpoint export uses `checkpoint` and an
explicit `base_model`. See [the weight patch workflow](weight-patches.md)
for a patched checkpoint and a sliced release gate.
Use a pinned [llama.cpp checkout](https://github.com/ggml-org/llama.cpp),
its Python converter with its dependencies installed, and the corresponding
[llama-quantize executable](https://github.com/ggml-org/llama.cpp/tree/master/tools/quantize).
Set `converter_python` to the converter's interpreter if it uses a separate
environment. Install a compatible [llama-cpp-python build](https://llama-cpp-python.readthedocs.io/en/latest/)
in Kettl's environment to run validation. Export performs the merge and
quantization on CPU, so allow RAM and disk space for both intermediate and
final checkpoints.

```sh
kettl export -c configs/export.yaml
kettl validate-artifacts -c configs/validate-artifacts.yaml
```

Set the adapter and tool paths before running. Hub bases must have an
immutable revision in the adapter metadata or the export recipe's
`base_revision`. For a local base, keep the directory accessible on the
validation machine. Both commands require fresh output directories. A
failed tool invocation or evaluation leaves no published bundle.

## One held-out suite across four artifacts

Use a JSONL suite with a `prompt` and a string `reference` or `completion`
for exact match. The optional `id` must be unique. Do not include existing
predictions. Pin `dataset_sha256` to require the same suite in later runs.

- `exact_match` compares the full generated string to the reference.
- `label_exact_match` trims whitespace and case-folds the strings, and
  reports how often the full generated answer falls outside the supplied
  labels. It accepts the Banking77 notebook's runtime `test.jsonl` and
  `labels.json`.
- `json_schema` parses generated JSON and checks it against `schema_file`.
  Invalid JSON or schema failures count as errors.

The same prompts and greedy generation limits run on the base, merged
Transformers model, F16 GGUF, and quantized GGUF. Put any required chat
formatting directly in the shared prompts. The comparison uses raw
completion mode on both backends. The F16 GGUF row lets you compare
quantization within llama.cpp independently of the Transformers-to-llama.cpp
runtime change. The CPU comparison uses Transformers FP32 compute on the
merged F16 checkpoint. For supported GPU builds, set
`transformers_device: cuda` and configure `llama_gpu_layers` explicitly.

The validation bundle contains `results.csv`, per-artifact predictions,
and a gate-compatible `report.json`. It records score, invalid rate when
available, model load time, first-query latency, p95 over subsequent queries,
and export sizes. A one-row suite has no p95. For meaningful latency
comparisons, pre-cache the base model and keep the device, thread count,
prompt set, and generation limits fixed. The tool does not measure VRAM in
this workflow.

## Use the report in CI

Point `kettl check` at the approved deployment report and the candidate
report. Use metric paths such as `results.gguf_quantized.score`,
`results.gguf_quantized.invalid_rate`, and
`results.gguf_quantized.p95_prediction_ms`. Match the suite digests,
metric, and runtime configuration in the gate recipe. Add a `min` rule on
`results.gguf_quantized.score_delta_vs_gguf_f16` with a limit of `-0.01`
to allow up to one percentage point of degradation from quantization within
the same report.

## Validate the artifact through its serving endpoint

Start the [GGUF serving recipe](../configs/serve-gguf.yaml) in a separate
terminal. It uses an installed `llama-server` on loopback. Set
`KETTL_LLAMA_SERVER_EXECUTABLE` if the executable is outside PATH. Pin
`gguf_sha256` to the selected model file's digest from the export manifest
to reject any different file at launch.

```sh
kettl serve -c configs/serve-gguf.yaml
kettl validate-artifacts -c configs/validate-served.yaml
kettl check -c configs/check-served.yaml
```

Point the validation recipe at the same held-out inputs and use
`endpoint_only: false` to include the locally loaded artifacts in the
same report. The endpoint-only mode requires neither local inference
backend. It sends raw prompts to `/v1/completions`, uses greedy decoding,
and checks the model name returned by the server. Set `reported_model`
explicitly if the deployment returns a different stable identifier for
the requested alias. This mode works with services that expose the raw
Completions API. Use a token environment variable for an authenticated
endpoint and HTTPS for remote hosts.

The report records the digest of the expected local artifact, the
reported model name, and first-query and p95 request latency. A remote
response identifies its model by name. To verify the bytes served, pin
the GGUF digest at local launch or use deployment provenance from your
provider. Use the same device, context size, server version, and request
settings when comparing timings. Set a stable `runtime_profile` and match it
in the CI gate. The profile records your deployment settings by convention.

The [GGUF release smoke workflow](../.github/workflows/gguf-smoke.yml)
builds pinned llama.cpp CPU tools and runs the real merge, conversion,
quantization, two local servers, and release gate on a small public model.
Run it manually from GitHub Actions. Its short prompts test interoperability
and report generation. Use your held-out dataset for a release benchmark.
