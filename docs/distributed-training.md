# Distributed training

`kettl launch` wraps [PyTorch torchrun](https://docs.pytorch.org/docs/stable/elastic/run.html)
and passes strategy settings to TRL and Transformers. The launch recipe
selects the topology and points to a normal training recipe. It resolves
that recipe path relative to the launch YAML. Dataset, checkpoint, and
output paths in the training recipe resolve from the working directory.

| Strategy | Runtime | Training scope |
| --- | --- | --- |
| DDP | CPU with Gloo or CUDA with NCCL | Text SFT and causal pre-training. Full weights or LoRA. |
| FSDP | CUDA with NCCL | Full-weight text SFT and causal pre-training, with a decoder layer class and a full checkpoint at the end. |
| DeepSpeed ZeRO-2 or ZeRO-3 | CUDA with NCCL and DeepSpeed installed in the same environment | Full-weight text SFT and causal pre-training, with gathered weights at the end. |

```sh
kettl launch -c configs/launch-ddp-cpu.yaml --dry-run
kettl launch -c configs/launch-ddp-cpu.yaml
kettl launch -c configs/launch-fsdp.yaml --dry-run
kettl launch -c configs/launch-deepspeed.yaml --dry-run
```

The CPU example uses a small Hub fixture checkpoint. The CUDA examples
use Qwen2.5 and small bundled inputs. Set `processes_per_node` to the
number of GPUs visible to this job. In the training YAML, `batch_size` is
per process. With the default gradient accumulation, the global batch is
`batch_size × nodes × processes_per_node`. Review the step budget when
changing topology.

## Launch on multiple provisioned nodes

Use identical working directories on a shared filesystem so that local
input paths and the staging output are visible to all workers. Install
the same software on each node. Use an address and port reachable only
by trusted members of the training job.

```yaml
task: launch
recipe: recipes/qwen25/sft-full-cuda.yaml
strategy: ddp
nodes: 2
processes_per_node: 2
master_addr: trainer-0.internal
master_port: 29500
node_rank_env: SLURM_NODEID
```

Set the cluster hostname in [the multi-node recipe](../configs/launch-multinode.yaml).
On Slurm, allocate one task per node and have each task invoke
`kettl launch -c configs/launch-multinode.yaml`.
For manually provisioned or cloud scheduler nodes, set `node_rank` to a
different index in each node's launch YAML, or supply a scheduler-provided
`node_rank_env`. The rendezvous address must be the rank-zero node.
Kettl starts and supervises worker processes on already allocated nodes.
The cloud provider or scheduler provisions the machines.

## Artifact publication and verification

Rank zero pins Hub references, reserves the target, and sends the resolved
recipe and staging path to all ranks. All ranks participate in training
and any final weight gathering. Rank zero releases the process group before it verifies the completed model or
adapter before publishing it, and the run manifest records topology and
strategy. A launch failure preserves the staging diagnostics. Use
`kettl recover` for a stale reservation on its owning host.

This launch path saves the final artifact. Distributed intermediate
checkpoint save and resume, vision, QLoRA, and other training methods
are outside this initial support. The offline integration test exercises
a two-rank CPU DDP launch. GPU and multi-node combinations require validation
on the target infrastructure.

Upstream strategy settings are documented in the
[Transformers FSDP guide](https://huggingface.co/docs/transformers/v4.57.1/en/fsdp)
and [Transformers DeepSpeed guide](https://huggingface.co/docs/transformers/main/en/deepspeed).
