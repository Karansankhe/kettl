# Weight patches

Kettl can import an externally produced tensor patch, inspect its effects
on a local checkpoint, and publish a separate patched checkpoint.

```sh
kettl patch fingerprint outputs/base-model
kettl patch inspect -c configs/patch.yaml
kettl patch apply -c configs/patch.yaml --dry-run
kettl patch apply -c configs/patch.yaml
```

An inspection validates the base and payload digests, tensor names, shapes,
and dtypes. It reports the number of changed values and the maximum absolute
change per tensor. The apply command writes a new directory, preserving
the source and untouched shards. The result includes `weight-patch.json`
with the patch provenance, full diff summary, and output digest.

## Version 1 format

Put `manifest.json` and `tensors.safetensors` together in the directory
selected by `patch` in the YAML recipe. The manifest contains:

| Field | Value |
| --- | --- |
| `schema_version` | `1` |
| `base_sha256` | Output from `kettl patch fingerprint BASE` |
| `tensors_sha256` | SHA-256 of the exact `tensors.safetensors` file bytes |
| `operation` | `replace` for full replacement tensors or `add` for additive deltas |
| `provenance` | Object with an `editor`, an `objective`, and an optional `editor_version` |

Use the exact parameter names in the base safetensors checkpoint. A
payload may contain any subset of existing parameters. Each patch tensor
must match the corresponding base shape and floating-point dtype. Kettl
adds deltas in the base dtype, so a small delta can round to zero.
Nonfinite inputs or results fail validation.

For an editor that already produced a safetensors payload, create the
manifest with:

```python
import json
from pathlib import Path

from kettl.patches.checkpoint import checkpoint_fingerprint
from kettl.trainers.provenance import fingerprint

patch_dir = Path("patches/candidate-01")
manifest = {
    "schema_version": 1,
    "base_sha256": checkpoint_fingerprint("outputs/base-model"),
    "tensors_sha256": fingerprint(patch_dir / "tensors.safetensors"),
    "operation": "replace",
    "provenance": {"editor": "my-editor", "objective": "describe the intended behavior change"},
}
(patch_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
```

The base fingerprint hashes the
selected checkpoint files in relative-path order. Each entry includes
its UTF-8 relative path, a zero byte, and its binary SHA-256 hash. The
fingerprint covers model weights, configuration, tokenizer text assets,
and named chat templates. Kettl run metadata is excluded so writing a new
patch receipt does not change the output digest.

## Scope and rollout

Use a local, unquantized Transformers checkpoint with either a single
`model.safetensors` file or an indexed set of safetensors shards. Disk usage
includes a complete second checkpoint, and apply rewrites every shard
containing an edited tensor. Kettl reads patch payloads as safetensors data.

Point a Kettl inference or evaluation recipe at the resulting checkpoint
to test its behavior. Evaluate on an untouched holdout before promotion.
This optional workflow accepts edits from an external editor.

## Compare a patch with LoRA on Banking77

Use the [Banking77 cookbook](../colab-cookbooks/kettl_vs_direct_banking77_t4.ipynb)
to prepare the split. Put `test.jsonl` and `labels.json` under
`data/banking77/`. Find the failure you're targeting using training or
diagnostic examples. Before testing a candidate, partition the untouched
test IDs into `target` and `unrelated` in `data/banking77/slices.json`.
For example, select all held-out rows with the label `card_arrival` for a
patch that targets that intent. Both groups must be nonempty.

```python
import json
from pathlib import Path

root = Path("data/banking77")
slices = {"target": [], "unrelated": []}
for number, line in enumerate((root / "test.jsonl").read_text(encoding="utf-8").splitlines(), 1):
    if line.strip():
        row = json.loads(line)
        label = row.get("reference", row.get("completion")).strip().casefold()
        group = "target" if label == "card_arrival" else "unrelated"
        slices[group].append(row.get("id", str(number)))
(root / "slices.json").write_text(json.dumps(slices, indent=2) + "\n", encoding="utf-8")
```

Use the same unquantized local base at `outputs/base-model` for every arm.
The [export recipe](../configs/weight-patch/export.yaml) verifies that the
patch receipt identifies that original base and matches the patched bytes.

| Arm | How to prepare it | Validation report directory |
| --- | --- | --- |
| Base | Export the original checkpoint using the same path for `checkpoint` and `base_model`. | `outputs/weight-patch/served-base` |
| Prompt | Reuse the base export. Set `prompt_prefix` in the validation YAML to test a prompt-only intervention on the same held-out inputs. | `outputs/weight-patch/served-prompt` |
| LoRA | Train on the local base and export the resulting PEFT adapter. | `outputs/weight-patch/served-lora` |
| Weight patch | Apply the external edit and use the full-checkpoint export recipe. | `outputs/weight-patch/served-patch` |

For the patched candidate:

```sh
kettl export -c configs/weight-patch/export.yaml
kettl serve -c configs/weight-patch/serve.yaml
# In a second terminal after the server is ready
kettl validate-artifacts -c configs/weight-patch/validate.yaml
kettl check -c configs/weight-patch/gate.yaml
kettl patch compare -c configs/weight-patch/compare.yaml
```

For the other arms, copy the serving and validation recipes and change
the bundle, GGUF path, model alias, and output directory. Reuse the
same quantization, runtime profile, labels, split, and slices. Run the
servers separately if reusing the port. Record actual attempt durations
and costs in [the comparison recipe](../configs/weight-patch/compare.yaml).
Include editor requests, training, export, evaluation, and failed attempts
under one cost convention. Export and validation reports include their own
elapsed time. External editor time and costs come from your attempt records.
For attempts that produce no report, supply a `failure` description.

The comparison reports target improvement, changes on unrelated rows,
invalid output rate, served p95 latency, and cumulative time and cost
through the first passing attempt for each arm. The gate returns an
independent pass/fail for the selected candidate. The example policy requires
a three-percentage-point target gain, allows up to a two-point drop on
unrelated rows, and also checks invalid output rate and p95. Adjust the
policy for your task before testing candidates. Use enough holdout rows in
each group to resolve the size of change you care about.
