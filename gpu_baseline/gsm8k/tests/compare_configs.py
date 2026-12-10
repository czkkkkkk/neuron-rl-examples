"""Run in the GPU image: compare_configs.py <original-config-dir> <new-config-dir> <output-dir>."""

import json
import os
from pathlib import Path
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


def resolve(directory, name, overrides):
    with initialize_config_dir(config_dir=str(directory.resolve()), version_base=None):
        config = compose(config_name=name, overrides=overrides)
        return OmegaConf.to_container(config, resolve=True)


original, current, output = map(Path, sys.argv[1:])
output.mkdir(parents=True, exist_ok=True)
os.environ.update(
    MODEL_DIR="/model", DATA_DIR="/data/gsm8k_4k", RUN_DIR="/runs", EXPERIMENT_NAME="comparison",
)
for name, gpus, dp in (("qwen3_8b", 4, 1), ("qwen38_27b", 8, 2)):
    for think in (False, True):
        for steps in (50, 2):
            overrides = [
                f"data.apply_chat_template_kwargs.enable_thinking={str(think).lower()}",
                f"trainer.total_training_steps={steps}",
            ]
            before = resolve(original, name, overrides)
            after = resolve(current, name, overrides)
            label = f"{name}-think{int(think)}-steps{steps}"
            for suffix, config in (("original", before), ("current", after)):
                (output / f"{label}-{suffix}.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
            assert before == after, f"Resolved config changed: {label}"
            data = after["data"]
            actor_rollout = after["actor_rollout_ref"]
            actor = actor_rollout["actor"]
            rollout = actor_rollout["rollout"]
            assert (data["train_batch_size"], data["max_prompt_length"], data["max_response_length"]) == (16, 512, 3584)
            assert actor["optim"]["lr"] == 1e-6
            assert actor["ppo_mini_batch_size"] == 16 and actor["ppo_micro_batch_size_per_gpu"] == 1
            assert actor["torchtitan"]["tensor_parallel_size"] == 4
            assert actor["torchtitan"]["data_parallel_shard_size"] == dp
            assert after["trainer"]["n_gpus_per_node"] == rollout["n_gpus_per_node"] == gpus
            assert after["trainer"]["nnodes"] == rollout["nnodes"] == 1
            assert rollout["n"] == 4 and rollout["tensor_model_parallel_size"] == 1
            print(f"{label}: complete resolved configs identical")
