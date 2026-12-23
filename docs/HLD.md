# Open Stack high-level design

## Scope and status

Open Stack is a local, YAML-driven CLI for text-model synthesis, SFT, DPO,
evaluation, and inference. Current components run within one process per
invocation and write to the local filesystem. This design targets reliable
single-host model development. Optional serving adapters start an installed
vLLM or SGLang process, call compatible hosted endpoints, or submit
Hugging Face endpoint creation. Distributed training orchestration stays
outside the single-host release target.

## Components and data flow

```mermaid
flowchart LR
    YAML[YAML config] --> CLI[Typer CLI and Pydantic validation]
    CLI --> S[Synthesis]
    CLI --> T[TRL training]
    CLI --> I[Transformers inference]
    CLI --> E[Evaluation]
    S --> D[JSONL dataset]
    D --> T
    T --> A[Model or PEFT adapter]
    A --> I
    I -. operator collects predictions .-> P[Prediction JSONL]
    P --> E
    E --> R[JSON report]
    E --> J[Optional local judge]
```

| Boundary | Contract |
| --- | --- |
| CLI to configuration | Task discriminator selects a strict schema. Dry runs validate configuration without opening model or dataset resources. |
| Training to inference | A Transformers checkpoint or PEFT adapter directory. Adapter metadata resolves the base checkpoint. |
| Generation to evaluation | Evaluation consumes prediction JSONL. A caller currently builds this file from inference output. |
| Storage | Local files. Synthesis stages output and replaces the destination only after successful generation. Training stages checkpoints, verifies reload on CPU, and publishes a new directory with a run manifest. |

## Production target

Training pins remote inputs and records seed and device provenance.
Operators can resume compatible checkpoints from failed or interrupted
runs into a fresh destination. Optional JSON events and workload limits
support unattended CLI jobs. The host still owns process isolation,
memory quotas and deployment capacity. See [unattended operation](unattended.md).
## Release gates

1. A clean installation runs the real CPU lifecycle smoke test and reloads
   the emitted artifact.
2. Real DPO on CPU and QLoRA on a supported CUDA device each save a reloadable
   adapter. Record backend versions and the tested device.
3. A labeled judge fixture reports agreement and invalid-verdict rate.
4. CI is configured for Windows and Linux. Require both jobs to pass and review interrupted
   write behavior. Review artifact provenance and failure diagnostics before
   accepting unattended workloads.

See [LLD](LLD.md) for interfaces, artifact resolution, and test coverage.

## Operating model

The deployment unit is a locked Python environment and one CLI worker
per job. A scheduler may launch workers, with one output directory per
job and GPU assignment managed outside the CLI. The worker owns local
temporary files. An operator owns artifact retention and promotion.

On failure, preserve the input configuration and diagnostics, quarantine
partial output, and restart in a new run directory unless checkpoint
compatibility has been verified. Promote only artifacts that pass reload
and task-specific evaluation. Roll back by pointing the consumer at the
previous verified artifact. Throughput, retention, and recovery objectives
require measurements from the target host before a production rollout.
