"""Verify the components used by the public Neuron 2.33.1 PyTorch 2.13 MemAgent recipe."""

import argparse
from importlib.metadata import version
from pathlib import Path
from subprocess import check_output

WHEELS = {
    "torch": "2.13.0+cpu",
    "libtorch-neuronx-lite": "2.13.0.1.0.4089+71ce3449",
    "neuronx-cc": "2.28.7631.0+8f7b0cf5",
    "nki": "0.7.0+37713544100.gfede04bb",
    "torch-neuronx": "2.13.3.0.283+dc70ffa",
    "torchtitan-neuron": "0.2.2+neuron.1",
    "vllm": "0.29.0",
    "vllm-neuron": "0.29.0.1.2.0",
}
APPLICATION = {"transformers": "5.10.4", "verl": "0.9.1", "uni-agent": "0.1.1"}
DEBS = {
    "aws-neuronx-runtime-lib": "2.35.33.0-d2725ccb8",
    "aws-neuronx-collectives": "2.35.49.0-354ad3064",
    "aws-neuronx-tools": "2.33.38.0-f874d5618",
}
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
    for name, expected in WHEELS.items():
        require(name, version(name), expected)
    for name, expected in APPLICATION.items():
        require(name, version(name), expected)
    for name, expected in DEBS.items():
        require(
            name,
            check_output(["dpkg-query", "-W", "-f=${Version}", name], text=True),
            expected,
        )

    if not args.hardware:
        require_symbols(VERL_SEAM)
        require_symbols(UNI_AGENT_SEAM)
        require_task_config(Path(__file__).with_name("task_config.yaml"))
    else:
        require(
            "neuron driver",
            Path("/sys/module/neuron/version").read_text().strip(),
            "2.31.8.0",
        )
        import torch
        import torch_neuronx  # noqa: F401

        actual = (torch.tensor([1.0, 2.0], device="neuron") + 1).cpu()
        torch.testing.assert_close(actual, torch.tensor([2.0, 3.0]))
        print("Neuron tensor addition passed")
