"""Train-only mode: feed the trainer trajectories recorded by an earlier RL run instead of running agents.

Selected with ``actor_rollout_ref.rollout.custom.agent_framework.framework_class_fqn=replay.ReplayAgentFramework``
(``run.sh train`` sets it). ``REPLAY_DIR`` is the recorded run's ``agent_logs`` directory. Step ``s`` replays the
recorded step ``((s - 1) % recorded_steps) + 1``. Sample ``i``'s rollout ``j`` replays that step's session
``session-sample-<i>-rollout-<j>-*`` (tokens, masks and reward), so the actor trains on real SWE-rebench lengths
while the rollout phase costs only the file read. Weight sync to the rollout pool still runs every step.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from uni_agent.framework.framework import GatewayAgentFramework
from uni_agent.gateway.session.types import Trajectory


def _load(session_dir: Path) -> list[Trajectory]:
    meta = json.loads((session_dir / "trajectory.json").read_text())
    arrays = np.load(session_dir / "trajectory.npz")
    out = []
    for i, info in enumerate(meta["trajectories"]):
        logprobs = arrays.get(f"traj{i}_response_logprobs")
        out.append(
            Trajectory(
                prompt_ids=arrays[f"traj{i}_prompt_ids"].tolist(),
                response_ids=arrays[f"traj{i}_response_ids"].tolist(),
                response_mask=arrays[f"traj{i}_response_mask"].tolist(),
                response_logprobs=None if logprobs is None else logprobs.tolist(),
                finished=info.get("finished"),
                reward_score=info.get("reward_score"),
                reward_metrics=dict(info.get("reward_metrics") or {}),
                num_turns=int(info.get("num_turns") or 0),
            )
        )
    return out


class ReplayAgentFramework(GatewayAgentFramework):
    """GatewayAgentFramework whose episodes are read from a recorded run."""

    def _replay_root(self) -> Path:
        root = Path(os.environ["REPLAY_DIR"])
        steps = sorted(int(p.name.split("_", 1)[1]) for p in root.glob("step_*") if p.name.split("_", 1)[1].isdigit())
        if not steps:
            raise FileNotFoundError(f"no step_* directories under {root}")
        self._replay_steps = steps
        return root

    async def _run_agent_episode(
        self,
        *,
        sample_fields,
        sample_index,
        session_index,
        global_steps,
        runner_name,
        runner_config,
        sampling_params,
    ):
        root = self._replay_root()
        recorded = self._replay_steps[(int(global_steps or 1) - 1) % len(self._replay_steps)]
        matches = sorted((root / f"step_{recorded}").glob(f"session-sample-{sample_index}-rollout-{session_index}-*"))
        matches = [m for m in matches if (m / "trajectory.npz").exists()]
        if not matches:
            raise FileNotFoundError(
                f"no recorded session for step {recorded} sample {sample_index} rollout {session_index}"
            )
        return _load(matches[0]), sample_fields
