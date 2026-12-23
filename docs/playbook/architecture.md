# Architecture and data flow

[Back to the playbook](../PLAYBOOK.md)

## System overview

```mermaid
flowchart LR
    O[Operator] --> CLI[Typer CLI]
    YAML[YAML recipe] --> CLI
    CLI --> C[Pydantic task validation]
    C --> S[Synthesis or tool synthesis]
    S --> D[JSONL dataset]
    D --> F[Optional curation]
    F --> T[TRL training]
    D --> T
    C --> T
    T --> V[Staged checkpoint and reload check]
    V --> A[Published model or PEFT adapter]
    A --> I[Local Transformers inference]
    C --> I
    C --> H[Optional HTTP endpoint inference]
    I --> P[Predictions]
    H --> P
    P --> E[Evaluation over JSONL]
    C --> E
    E --> R[JSON scores and diagnostics]
    C --> B[Optional LM Evaluation Harness]
    C --> X[Optional server launch or endpoint creation]
```

Each invocation runs one task. Recipes compose through files or model
references. When evaluation uses `prediction_model`, the evaluator fills
missing predictions directly from the prompt rows without a separate
inference command. Benchmarking runs as its own command through LM
Evaluation Harness.

## Component map

| Component | Source | Responsibility |
| --- | --- | --- |
| CLI | [cli.py](../../src/open_stack_llm/cli.py) | Command dispatch, YAML dry runs, interactive inference, JSON reports, and stale-reservation recovery |
| Config | [config loader](../../src/open_stack_llm/config/__init__.py), [schemas](../../src/open_stack_llm/config/schemas.py), [workflow schemas](../../src/open_stack_llm/config/workflows.py) | Safe YAML loading, task discrimination, defaults, and strict input validation |
| Interfaces | [core](../../src/open_stack_llm/core/__init__.py) | Trainer, evaluator, and inference engine contracts |
| Training | [TRL trainer](../../src/open_stack_llm/trainers/sft.py), [extended training](../../src/open_stack_llm/trainers/extended.py) | Dataset loading, TRL trainer selection, PEFT adapters, vision preprocessing, and teacher responses |
| Publication | [publication](../../src/open_stack_llm/trainers/publication.py), [provenance](../../src/open_stack_llm/trainers/provenance.py), [recovery](../../src/open_stack_llm/trainers/recovery.py) | Input pinning, run locks and manifests, checkpoint compatibility, and publication after reload |
| Inference | [local engine](../../src/open_stack_llm/inference/local.py), [HTTP client](../../src/open_stack_llm/inference/remote.py), [serving](../../src/open_stack_llm/inference/serving.py) | Transformers checkpoints, PEFT reload, remote Chat Completions, server launch, and managed endpoint creation |
| Evaluation | [runner](../../src/open_stack_llm/evals/runner.py), [judge](../../src/open_stack_llm/evals/judge.py), [benchmark adapter](../../src/open_stack_llm/evals/benchmark.py) | Deterministic scoring, rubric verdicts, agreement with human labels, and benchmark execution |
| Data | [synthesis](../../src/open_stack_llm/synth.py), [data workflows](../../src/open_stack_llm/data_workflows.py) | Prompt-completion rows, scripted tool transcripts, schema filtering, and deduplication |
| Diagnostics | [diagnostics](../../src/open_stack_llm/diagnostics.py), [limits](../../src/open_stack_llm/limits.py) | Structured events on stderr and optional hard workload limits |

## Training artifact lifecycle

```mermaid
sequenceDiagram
    actor Operator
    participant CLI
    participant Stage as Staging directory
    participant Trainer as TRL trainer
    participant Target as Output directory
    Operator->>CLI: Train with YAML
    CLI->>CLI: Reserve destination and pin inputs
    CLI->>Stage: Write running manifest
    CLI->>Trainer: Train with staged output
    Trainer->>Stage: Save model or adapter and checkpoints
    CLI->>Stage: Verify artifact reload
    alt training and reload succeed
        CLI->>Stage: Mark manifest completed
        CLI->>Target: Publish by same-filesystem rename
    else error or interruption
        CLI->>Stage: Keep diagnostic files and available checkpoints
    end
```

For text training, verification loads the output on CPU and requests a
one-token continuation. For vision SFT, verification reloads the saved
processor and image-text model. A PEFT adapter needs the base checkpoint
listed in its metadata. A full model can be loaded from its own directory.

## Handoffs and system boundaries

| Producer | Output | Consumer |
| --- | --- | --- |
| `synth` | Prompt and completion JSONL | Text SFT or curation |
| `synth-tools` | Conversation and tool definitions JSONL | Curation or a compatible tool-use chat template |
| `curate` | Accepted JSONL rows | Training or evaluation with a matching row format |
| `train` | Model or adapter directory, optional checkpoints, and manifest | Local inference or a separate deployment workflow |
| `infer` | Text printed to stdout | Operator or caller that writes prediction JSONL if needed |
| `eval` | JSON report printed to stdout | Operator, CI, or reporting pipeline |
| `benchmark` | Files from the evaluation harness | Benchmark analysis or CI |
| `deploy` | Creation status and an endpoint URL when available | Operator and compatible HTTP inference client |

Training coordinates a single host and local filesystem. Cloud job scheduling,
process quotas, endpoint credential management, and teardown sit outside the
training worker. Serving launches an installed engine on loopback. Managed
deployment submits an endpoint creation request for an existing Hub model.
Review the [HLD](../HLD.md) and [LLD](../LLD.md) for more detail.
