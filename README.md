# RL examples on AWS Neuron

This repository provides examples for running reinforcement learning on AWS
Neuron with verl. The examples share an environment built around Neuron
TorchTitan for training, vLLM-Neuron for rollout generation, and
`upstream-to-verl-hardware-plugin` for integration with verl.

GSM8K is a typical starting example: it demonstrates GRPO training for math
reasoning with Qwen3-0.6B. Example-specific models, datasets, configurations,
launch instructions, and results live in their respective directories.

## Shared environment and development

The [Docker guide](docker/README.md) describes the shared RL environment, host
requirements, source checkout setup, and development workflow. Choose your own
unique base image name on the shared cluster, then build and open a development
shell from the repository root.

```bash
export BASE_IMAGE=alice-neuron-rl:base  # Replace alice with your own identifier.
docker build --platform linux/amd64 -t "$BASE_IMAGE" .
export VERL_DEV_IMAGE="$BASE_IMAGE"
bash docker/dev.sh
```

Each example below builds its own image with `FROM ${BASE_IMAGE}`. For a
development shell, `VERL_DEV_IMAGE` selects the image and determines the
default container name (`alice-neuron-rl-base` above).

The development launcher mounts the sibling `torchtitan-neuron`, `vllm-neuron`,
and `upstream-to-verl-hardware-plugin` Git checkouts at their editable-install
paths. Code edits, branches, and commits persist in the host repositories.

The controller, training actors, and rollout workers share one Python environment
in the SDK 2.34 image. It pins `transformers==5.17.0`, which satisfies vLLM
0.32.0 and vLLM-Neuron but conflicts with verl 0.9.1's declared `transformers<5.11`
upper bound. We tested this combination end to end on Trainium2 with dense
Qwen3-8B and Qwen3.8-27B, each with context parallelism disabled and enabled
(CP1 and CP2). [Dependency details](docker/README.md#python-dependency-compatibility)

## Examples

| Example | Model | Method | What it demonstrates |
| --- | --- | --- | --- |
| [GSM8K](gsm8k/README.md) | Qwen3-0.6B | GRPO | Math reasoning with generation, rule-based rewards, training, and actor-to-rollout weight synchronization |
| [Qwen3.8-27B on SDK 2.34.0](qwen3_8/README.md) | Qwen3.8-27B text | GRPO | Three training steps with a full 27B actor and four V2 rollout replicas on one Trn2 |
| [GPU baseline: Qwen3-8B](accuracy/gsm8k/README.md#qwen3-8b) | Qwen3-8B | GRPO | CUDA reference (one 8×H100 node): GSM8K at 4,096 tokens, 50 steps with thinking on and off, held-out evaluation |
| [GPU baseline: Qwen3.8-27B](accuracy/gsm8k/README.md#qwen38-27b) | Qwen3.8-27B text | GRPO | CUDA reference (two 8×H100 nodes) of the same recipe |
| [MemAgent on HotpotQA](memagent/README.md) | Qwen3-8B | GRPO | Multi-turn agentic RL through uni-agent: chunked long-context reading with a carried memory on a fixed compiled frame |

The GSM8K guide includes a two-step smoke run to verify the environment and
instructions for a longer run with evaluation.

The standalone text-training benchmark compares TP, CP and DP sharding on 64 logical NeuronCores. [Qwen3.8 benchmark](benchmarks/training/README.md)

The NKIRL benchmark runs the NKIRL recipe with per-call tracing, per-node telemetry and optional NRT profiles, and reports step time, OTPS, MFU and MBU of training and rollout. [NKIRL benchmark](benchmarks/nki-rl/README.md)

## Repository layout

- [Dockerfile](Dockerfile) and [docker/](docker/README.md): shared environment,
  editable development launcher, and container documentation.
- [gsm8k/](gsm8k/README.md): the GSM8K example, including its configuration,
  preprocessing, and validation results.
- [accuracy/](accuracy/README.md): CUDA references organized by task, with both model
  baselines in `gsm8k/` and the shared image and execution helpers in `common/`.
