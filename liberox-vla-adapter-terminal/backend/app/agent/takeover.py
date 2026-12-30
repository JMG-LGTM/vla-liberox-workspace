"""Connect one restored simulator to one external agent policy."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
from typing import Any, Callable

import eval_pickplace_direct as direct

from ..simulators.agent_view import action_specification, agent_observation, robot_base_pose
from .noise import ActionNoise, ActionNoiseConfig
from .session import AgentSession, AgentSettings


def new_takeover(settings: AgentSettings, noise_seed: int) -> dict[str, Any]:
    """The part of a run record that fixes how its takeover executes."""
    return {"settings": settings.public(),
            "noise": ActionNoiseConfig(seed=noise_seed, enabled=settings.noise).public()}


def private_socket_path(instance: str, run_id: str) -> Path:
    """A per-run path that other users cannot reach."""
    root = Path(os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()) / f"liberox-agent-{instance}"
    root.mkdir(mode=0o700, exist_ok=True)
    owner = root.lstat()
    if root.is_symlink() or owner.st_uid != os.getuid() or owner.st_mode & 0o077:
        raise RuntimeError(f"Agent socket directory is not private: {root}")
    return root / run_id / "agent.sock"


def open_takeover(*, env: Any, recorder: Any, takeover: dict[str, Any], socket_path: Path, run_id: str, task: str,
                  max_steps: int, should_stop: Callable[[], bool]) -> AgentSession:
    """Open the socket for a restored environment. The caller connects, runs and closes it."""
    noise = {key: value for key, value in takeover["noise"].items() if key != "model"}

    def observe(observation: dict[str, Any], step: int, request: Any):
        return agent_observation(env, observation, request, remaining_steps=max_steps - step,
                                 success=bool(recorder.dones and recorder.dones[-1]))

    session = AgentSession(
        socket_path=socket_path,
        settings=AgentSettings(**takeover["settings"]),
        noise=ActionNoise(ActionNoiseConfig(**noise)),
        observe=observe,
        cameras=tuple(direct.VLA_OBSERVATION_CAMERAS),
        should_stop=should_stop,
        welcome={
            "run_id": run_id, "task": task, "control_hz": recorder.control_hz,
            "step": recorder.action_count, "max_steps": max_steps,
            "action": action_specification(env), "robot_base_to_world": robot_base_pose(env),
            "gripper": 1 if recorder.env_actions and recorder.env_actions[-1][6] > 0 else -1,
        },
    )
    session.open()
    return session
