# Copyright (c) 2026 BAAI. All rights reserved.
# Licensed under the Apache License, Version 2.0.
"""Measure one rollout replica's prefill and decode at fixed shapes, with the recipe's engine settings.

    python -m nkirl_bench.rollout_bench --config-dir /workspace/nkirl/perf/grpo \\
        --config-name config --input-lens 1024,8192 --batches 1,8 --output-len 256 \\
        --out rollout_bench.json runtime=trn2_8node_27b [hydra overrides...]

The replica is built as the plugin builds a rollout server: the process environment of
``serving_environment()``, verl's engine arguments from ``actor_rollout_ref.rollout`` of the composed config,
then the plugin's ``_preprocess_engine_kwargs``. It runs on the cores in ``--cores`` (default: the first
``tensor_model_parallel_size`` cores) as an offline ``vllm.LLM``.

For each input length and batch size, the tool sends ``batch`` requests of random token ids, twice:

* ``max_tokens=1``: the time is the prefill of the batch plus one sampling step (the batch's time to first
  token).
* ``max_tokens=output_len`` with ``ignore_eos``: the time is the prefill plus ``output_len - 1`` decode steps.

The difference divided by ``output_len - 1`` is the decode step time, which is the time per output token of
each request (TPOT). The tool also reports the output tokens per second (OTPS) of the batch, and the MFU and
MBU of prefill and decode from ``model_cost.py``. ``--profile neuron`` (or ``neuron_device``) then captures an
NRT profile of one more call per batch size, mostly decode: ``--profile-input-len`` tokens and
``--profile-output-len`` output tokens, for the smallest and the largest batch. The device trace buffer fills
in about 2 s, so a long prefill would hide the decode steps. Summarize the profile with ``nkirl_bench.neuron_profile``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import socket
import sys
import time

_SERVING = "NKIRL_BENCH_SERVING_ENV"


def _parse() -> tuple[argparse.Namespace, list[str]]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-dir", required=True)
    ap.add_argument("--config-name", required=True)
    ap.add_argument("--input-lens", default="1024,8192")
    ap.add_argument("--batches", default="1,8", help="concurrent requests; at most max_num_seqs")
    ap.add_argument("--output-len", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=2, help="timed calls per shape; the fastest counts")
    ap.add_argument("--cores", default="", help="NeuronCores of the replica, for example 0-7 (default: 0..TP-1)")
    ap.add_argument("--load-format", default="auto", help="auto loads the weights; dummy skips them")
    ap.add_argument("--chip", default="trn2")
    ap.add_argument("--profile", choices=["none", "neuron", "neuron_device"], default="none")
    ap.add_argument("--profile-input-len", type=int, default=128)
    ap.add_argument("--profile-output-len", type=int, default=64)
    ap.add_argument("--out", required=True, help="result JSON; profiles go to <out without .json>_profile/")
    return ap.parse_known_args()


def _reexec_in_serving_environment() -> None:
    """Restart once with the rollout server's environment, which vLLM and the plugin read at import time."""
    if os.environ.get(_SERVING) == "1":
        return
    from verl_hardware_plugin.accelerators.neuron.rollout.vllm_neuron import serving_environment

    env = {**os.environ, **serving_environment(), _SERVING: "1"}
    os.execve(sys.executable, [sys.executable, "-m", "nkirl_bench.rollout_bench", *sys.argv[1:]], env)


def _cores(spec: str, tp: int) -> str:
    if not spec:
        return ",".join(str(i) for i in range(tp))
    cores = []
    for part in spec.split(","):
        low, _, high = part.partition("-")
        cores += range(int(low), int(high or low) + 1)
    return ",".join(str(c) for c in cores)


def _config(args, overrides):
    from hydra import compose, initialize_config_dir
    from verl.utils.config import omega_conf_to_dataclass

    with initialize_config_dir(config_dir=os.path.abspath(args.config_dir), version_base=None):
        cfg = compose(config_name=args.config_name, overrides=overrides).actor_rollout_ref
    return omega_conf_to_dataclass(cfg.rollout), omega_conf_to_dataclass(cfg.model)


def _engine_args(rollout, model, load_format: str, profile_dir: str | None, kind: str) -> dict:
    """verl's ``vLLMHttpServer.launch_server`` arguments, then the plugin's preprocessing."""
    from verl_hardware_plugin.accelerators.neuron.rollout.vllm_neuron import NeuronVLLMHttpServer

    server = object.__new__(NeuronVLLMHttpServer)
    server.config, server.model_config, server.replica_rank = rollout, model, 0
    engine_kwargs = rollout.get("engine_kwargs", {}).get("vllm", {}) or {}
    engine_kwargs = {k: v for k, v in engine_kwargs.items() if v is not None}
    server._preprocess_engine_kwargs(engine_kwargs)
    compilation = engine_kwargs.pop("compilation_config", None) or {}
    if isinstance(compilation, str):
        compilation = json.loads(compilation)
    args = {
        "model": model.local_path or model.path,
        "dtype": rollout.dtype,
        "load_format": load_format,
        "skip_tokenizer_init": False,
        "trust_remote_code": model.trust_remote_code,
        "max_model_len": rollout.max_model_len,
        "max_num_seqs": rollout.max_num_seqs,
        "enable_chunked_prefill": rollout.enable_chunked_prefill,
        "max_num_batched_tokens": rollout.max_num_batched_tokens,
        "enforce_eager": rollout.enforce_eager,
        "gpu_memory_utilization": rollout.gpu_memory_utilization,
        "tensor_parallel_size": rollout.tensor_model_parallel_size,
        "seed": rollout.seed,
        "scheduling_policy": rollout.scheduling_policy,
        "worker_extension_cls": server._get_worker_extension_cls(),
        "compilation_config": compilation,
        **engine_kwargs,
    }
    if kind != "none":
        from verl_hardware_plugin.accelerators.neuron.profilers import rollout_profiler_config

        tool = argparse.Namespace(contents=[kind])
        args.setdefault("additional_config", {})["neuron_profiler"] = rollout_profiler_config(tool, profile_dir)
        args["profiler_config"] = {"profiler": "cuda"}
    return args


def _timed(llm, prompts, params) -> tuple[float, list]:
    started = time.perf_counter()
    outputs = llm.generate(prompts, params, use_tqdm=False)
    return time.perf_counter() - started, outputs


def main() -> int:
    args, overrides = _parse()
    _reexec_in_serving_environment()
    rollout, model = _config(args, overrides)
    tp = rollout.tensor_model_parallel_size
    cores = _cores(args.cores, tp)
    os.environ.update(NEURON_RT_VISIBLE_CORES=cores, NEURON_VISIBLE_DEVICES=cores)
    profile_dir = os.path.abspath(args.out.removesuffix(".json") + "_profile") if args.profile != "none" else None
    engine_args = _engine_args(rollout, model, args.load_format, profile_dir, args.profile)

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    from nkirl_bench import hardware, model_cost
    from nkirl_bench.neuron_profile import find_sessions

    cost = model_cost.from_model_dir(model.local_path or model.path)
    peak_flops, peak_bytes = hardware.chip(args.chip).per_core(tp)
    started = time.perf_counter()
    llm = LLM(**engine_args)
    startup_s = time.perf_counter() - started
    vocab = len(llm.get_tokenizer())
    rng = random.Random(0)
    sampling = {"temperature": rollout.temperature, "top_k": rollout.top_k, "top_p": rollout.top_p}
    one = SamplingParams(max_tokens=1, ignore_eos=True, **sampling)
    full = SamplingParams(max_tokens=args.output_len, ignore_eos=True, **sampling)
    shapes = [
        (n, b)
        for n in (int(x) for x in args.input_lens.split(",") if x)
        for b in (int(x) for x in args.batches.split(",") if x)
        if n + args.output_len <= rollout.max_model_len and b <= rollout.max_num_seqs
    ]
    result = {
        "host": socket.gethostname(),
        "model": cost.name,
        "tp": tp,
        "cores": cores,
        "max_num_seqs": rollout.max_num_seqs,
        "max_model_len": rollout.max_model_len,
        "output_len": args.output_len,
        "load_format": args.load_format,
        "overrides": overrides,
        "startup_s": startup_s,
        "peak_tflops": peak_flops / 1e12,
        "peak_hbm_tb_per_s": peak_bytes / 1e12,
        "runs": [],
        "profile_dir": profile_dir,
    }
    print(json.dumps({"startup_s": round(startup_s, 1), "shapes": shapes}), flush=True)
    for input_len, batch in shapes:
        prompts = [
            TokensPrompt(prompt_token_ids=[rng.randrange(1000, vocab - 1) for _ in range(input_len)])
            for _ in range(batch)
        ]
        _timed(llm, prompts, one)
        prefill_s = min(_timed(llm, prompts, one)[0] for _ in range(args.repeats))
        full_s, outputs = min((_timed(llm, prompts, full) for _ in range(args.repeats)), key=lambda x: x[0])
        produced = sum(len(o.outputs[0].token_ids) for o in outputs)
        step_s = max(full_s - prefill_s, 1e-9) / max(args.output_len - 1, 1)
        context = input_len + args.output_len / 2
        decode_bytes = cost.weight_bytes + batch * (
            cost.kv_bytes_per_token * context + 2 * cost.state_bytes_per_sequence
        )
        run = {
            "input_len": input_len,
            "batch": batch,
            "ttft_s": prefill_s,
            "prefill_tokens_per_s": batch * input_len / prefill_s,
            "prefill_mfu": batch * cost.forward_flops(input_len) / (prefill_s * peak_flops),
            "tpot_ms": 1e3 * step_s,
            "decode_otps": batch / step_s,
            "decode_mfu": batch * cost.decode_flops(context) / (step_s * peak_flops),
            "decode_mbu": decode_bytes / (step_s * peak_bytes),
            "end_to_end_otps": produced / full_s,
            "full_s": full_s,
            "output_tokens": produced,
        }
        result["runs"].append(run)
        print("ROLLOUT_BENCH " + json.dumps(run), flush=True)
    if args.profile != "none" and shapes:
        result["profiled_calls"] = []
        params = SamplingParams(max_tokens=args.profile_output_len, ignore_eos=True, **sampling)
        for batch in sorted({min(b for _, b in shapes), max(b for _, b in shapes)}):
            prompts = [
                TokensPrompt(prompt_token_ids=[rng.randrange(1000, vocab - 1) for _ in range(args.profile_input_len)])
                for _ in range(batch)
            ]
            _timed(llm, prompts, params)
            before = set(find_sessions(profile_dir))
            llm.start_profile()
            profiled_s = _timed(llm, prompts, params)[0]
            llm.stop_profile()
            sessions = sorted(set(find_sessions(profile_dir)) - before)
            result["profiled_calls"].append(
                {
                    "input_len": args.profile_input_len,
                    "output_len": args.profile_output_len,
                    "batch": batch,
                    "seconds": profiled_s,
                    "sessions": [os.path.relpath(x, profile_dir) for x in sessions],
                }
            )
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=1)
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
