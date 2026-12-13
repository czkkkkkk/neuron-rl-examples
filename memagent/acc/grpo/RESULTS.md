# Validation: 2026-11-30

The pinned `memagent` image completed the two-step Qwen3-8B / HotpotQA MemAgent GRPO run on a
`trn2.48xlarge` with no errors, through `run_container.sh` with no host source mounts.

Image ID:
`sha256:261121a5936709a5c1ca7de1c0866858537c98aafc93efa8348d4e074f7e422c`

| Source | Commit |
| --- | --- |
| `verl-project/uni-agent` | `1fd09f8d8efb66cc3404c688d80b87b4f8fef085` |
| `czkkkkkk/torchtitan-neuron` | `f7a0ca1e6999d9c08901535729f57b769a9f488d` |
| `czkkkkkk/vllm-neuron` | `330691a3545685c36d4edf62882c0de052dd3e4d` |
| `amazon-contributing/upstream-to-verl-hardware-plugin` | `3a248edcf93c39a77e8e47b72322909f17985212` |

Frame 8192 (prompt 6144 + response 2048), `seq_buckets: auto` resolving to
`(1024, 2048, 4096, 8192)`, `log_prob_chunk_size: 1024`. Actor TP4 x FSDP8 on 32 logical cores, four
vLLM rollout replicas at TP8 on the other 32.

| Step | Mean reward | Gradient norm | Mean prompt | Step time |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.1042 | 0.2101 | 3509 | 1655.0 s |
| 2 | 0.2431 | 0.2481 | 3543 | 612.1 s |

Step 1 carries the one-time compilation of every `seq_buckets` rung and rollout token bucket; step 2
is the steady-state cost of 128 episodes (`train_batch_size` 16 x `rollout.n` 8). Within step 2,
`update_actor` is 412.8 s and the reference log-probs 92.0 s. `timing_s/gen` reads 0.02 s because
`separate_async` had already prefetched the batch; generation cost is visible in `agent_logs/`
instead. All 31 weight buckets reached each of the 32 rollout workers on all three transfers, taking
4.56 s once the caches were warm.

`prompt_length/mean` near 3500 is the evidence that 4096-token context chunks reached the prompts; it
sits below one chunk because the final answering call carries none. Mean response length was 158.9
tokens. `perf/mfu/actor` reports 0.0 because verl's device table has no Trainium entry.

These two steps validate execution, not model quality or converged throughput.
