# MemAgent on HotpotQA: multi-turn GRPO with Qwen3-8B

MemAgent reads a long context in token-bounded chunks. Each chunk is a **fresh** model context of
`[template + question + memory + one chunk]`, the reply becomes the memory carried into the next
chunk, and a final call answers from the last memory in `\boxed{}`. The context never grows, so the
per-call prompt is bounded by the chunk and memory budgets rather than by the number of turns, which
is what lets a multi-turn agent run inside Trainium's fixed compiled frame.

The multi-turn loop is [uni-agent](https://github.com/verl-project/uni-agent)'s, the only component
this example adds to the shared image. It is verl-native: its gateway calls
`LLMServerClient.generate(prompt_ids=...)`, which the Neuron rollout replica already implements.

One `trn2.48xlarge` runs 32 logical cores for the TorchTitan actor (TP4 x FSDP8) and 32 for four
vLLM rollout replicas (TP8 each), with NIXL weight streaming.

## Run

From this directory on an exclusive Trn2 host:

```bash
./prepare_env.sh
./prepare_inputs.sh
out="${WORK_PATH:-$(git rev-parse --show-toplevel)/.docker-data}/runs/memagent-$(date -u +%Y%m%dT%H%M%S)"
./run_local.sh --run-dir "$out"
./evaluate.sh --run-dir "$out"
```

The image installs pinned uni-agent v0.1.1 using [the application dependency hook](../../deps/install.sh). Preparation downloads Qwen3-8B and the pinned HotpotQA train and dev files. Set `WORK_PATH` for writable storage, or set `MODEL_PATH` and `DATA_PATH` to reuse prepared inputs. The dataset adapter tokenizes and chunks each example at access time. The default recipe validates before training and every ten steps.

For a short hardware smoke run, use:

```bash
./run_local.sh trainer.total_training_steps=2 trainer.val_before_train=false trainer.test_freq=-1
```

The run directory contains step metrics in `train.log` and per-episode prompts and rewards in `agent_logs/`. Evaluation reads the logged metrics. [Historical two-step baseline](RESULTS.md)
