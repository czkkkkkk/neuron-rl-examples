"""Verify the components used by the public Neuron 2.34.0 PyTorch 2.13 MemAgent recipe."""

import argparse
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

# uni-agent consumes verl in process: its gateway calls LLMServerClient.generate(prompt_ids=...),
# which the Neuron rollout replica implements. It declares no dependencies, so its release version
# says nothing about the verl it got; check the symbols across the seam instead.
VERL_SEAM = [
    ("verl.workers.rollout.llm_server", "LLMServerClient"),
    ("verl.workers.rollout.replica", "TokenOutput"),
    ("verl.workers.rollout.utils", "run_uvicorn"),
    ("verl.workers.config.model", "HFModelConfig"),
    ("verl.utils.transferqueue_utils", "tq"),
    ("verl.utils.import_utils", "load_class_from_fqn"),
    ("verl.utils.tokenizer.tokenizer", "normalize_token_ids"),
    ("verl.utils.tokenizer.chat_template", "apply_chat_template"),
    ("verl.utils.model", "compute_position_id_with_mask"),
    ("verl.utils.net_utils", "is_valid_ipv6_address"),
]
UNI_AGENT_SEAM = [
    ("uni_agent.framework.entry", "AgentFrameworkRolloutAdapter"),
    ("uni_agent.framework.task_runner", "run_task"),
    ("uni_agent.framework.task_runner", "score_from_runner_result"),
    ("uni_agent.agents.mem_agent.agent", "MemAgent"),
    ("uni_agent.tasks.hotpotqa.preprocess", "split_context_into_token_chunks"),
]


def require(name, actual, expected):
    if actual != expected:
        raise SystemExit(f"{name}: expected {expected}, found {actual}")
    print(f"{name}={actual}")


def require_symbols(seam):
    from importlib import import_module

    for module, symbol in seam:
        try:
            getattr(import_module(module), symbol)
        except (ImportError, AttributeError) as error:
            raise SystemExit(f"missing {module}.{symbol}: {error}") from error
    print(f"resolved {len(seam)} symbols")


def require_task_config(path):
    """Build every task in task_config.yaml, so a schema drift fails here and not mid-rollout.

    uni-agent's configs are `extra="forbid"` pydantic models, and a stale key is otherwise only
    reported once an episode runs -- after the actor and rollout have compiled.
    """
    import yaml

    from uni_agent.tasks.registry import get_task

    for spec in yaml.safe_load(Path(path).read_text()):
        try:
            agent = get_task(spec).config.agent
        except Exception as error:  # pydantic ValidationError, unknown task name
            raise SystemExit(f"{path}: {spec.get('name', '?')}: {error}") from error
        print(f"task {spec['name']}: {type(agent).__name__} {agent.sampling_params_override.sampling_params()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hardware",
        action="store_true",
        help="check the loaded driver and execute a Neuron op instead of resolving imports",
    )
    args = parser.parse_args()
    shared_check = [sys.executable, "/opt/verl/build/check_sdk.py", "both"]
    if args.hardware:
        shared_check.append("--hardware")
    subprocess.run(shared_check, check=True)
    require("uni-agent", version("uni-agent"), "0.1.1")
    if not args.hardware:
        require_symbols(VERL_SEAM)
        require_symbols(UNI_AGENT_SEAM)
        require_task_config(Path(__file__).resolve().parents[2] / "shared/task_config.yaml")
