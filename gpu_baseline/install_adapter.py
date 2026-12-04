"""Install the Qwen recipe hooks into the pinned verl 0.9.1 worker sources."""

from importlib.metadata import distribution
from pathlib import Path

verl = distribution("verl")
if verl.version != "0.9.1":
    raise RuntimeError(f"Expected verl 0.9.1, got {verl.version}")
root = Path(verl.locate_file("verl"))


def replace_once(path, old, new):
    path = root / path
    text = path.read_text()
    if text.count(old) != 1:
        raise RuntimeError(f"Unexpected verl source: {path}")
    path.write_text(text.replace(old, new))


# The controller and Ray worker imports both see the same registered trainer.
actor = root / "workers/engine/torchtitan/transformer_impl.py"
with actor.open("a") as f:
    f.write(
        "\nimport sys\nfrom cuda_compat import install\ninstall(sys.modules[__name__])\n"
    )

# Exclude visual placeholders and padding rows from the text rollout.
line = (
    "        sampling_params = SamplingParams(max_tokens=max_tokens, **sampling_params)"
)
replace_once(
    "workers/rollout/vllm_rollout/vllm_async_server.py",
    line,
    # Qwen3.8 only; QWEN38_TOKEN_MASK=0 turns it off for other checkpoints (the 4k GSM8K Qwen3-8B baseline).
    '        if __import__("os").environ.get("QWEN38_TOKEN_MASK", "1") == "1":\n'
    '            sampling_params["logit_bias"] = {i: float("-inf") for i in [248056, 248057, *range(248077, 248320)]}\n'
    + line,
)
# logging.Logger.info has no flush keyword in this release's separate-async branch.
replace_once(
    "trainer/ppo/v1/trainer_separate_async.py", "                flush=True,\n", ""
)
