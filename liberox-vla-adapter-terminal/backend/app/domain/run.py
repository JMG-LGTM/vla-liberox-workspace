"""Run and draft state owned by the application domain.

These objects intentionally contain no MuJoCo, FastAPI, database, or filesystem
operations. Adapters add artifact URLs and persistence around them.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


TERMINAL_STATES = frozenset({"COMPLETED", "ERROR"})
ACTIVE_STATES = frozenset({"QUEUED", "LOADING", "READY", "RUNNING", "STOPPING", "POSTPROCESSING"})


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class SimulationSession:
    """One original or branch run and its observable state."""

    id: str
    kind: str
    output_dir: Path
    max_steps: int
    open_loop_steps: int
    seed: int = 0
    init_state_index: int = 0
    disabled_policy_cameras: tuple[str, ...] = ()
    stop_after_success: bool = False
    policy_id: str = "base"
    policy_label: str | None = None
    policy_family: str | None = None
    policy_base_checkpoint: str | None = None
    policy_overlay: str | None = None
    policy_compatibility_sha256: str | None = None
    policy_content_sha256: str | None = None
    work_job_id: str | None = None
    resource_owned: bool = field(default=False, repr=False)
    task_id: str = ""
    task_level: str | None = None
    task_name: str | None = None
    task_prompt: str | None = None
    task_snapshot: str | None = None
    prefix_segments: list[dict[str, Any]] = field(default_factory=list, repr=False)
    handoff_steps: list[int] = field(default_factory=list)
    parent_session_id: str | None = None
    root_session_id: str | None = None
    source_trajectory: str | None = None
    resume_step: int | None = None
    control_mode: str = "policy"
    manual_source: str | None = None
    manual_translation_gain: float | None = None
    manual_rotation_gain: float | None = None
    manual_control_frame: str | None = None
    manual_requested_control_frame: str | None = None
    status: str = "IDLE"
    created_at: str = field(default_factory=utc_now)
    completed_at: str | None = None
    current_step: int = 0
    state_count: int = 0
    action_count: int = 0
    policy_queries: int = 0
    success: bool = False
    # Action index of the first confirming done streak, and the system-wide
    # streak length (success_consecutive_steps) it was evaluated with.
    success_confirmed_step: int | None = None
    success_confirm_steps: int | None = None
    error: str | None = None
    stopped_reason: str | None = None
    measured_control_hz: float | None = None
    simulated_duration_seconds: float = 0.0
    trajectory: str | None = None
    branchable: bool = False
    managed: bool = True
    preparation_phase: str | None = "queued"
    preparation_message: str | None = "等待后台任务"
    countdown_remaining: int | None = None
    preview_ready: bool = False
    preparation_timing: dict[str, float] = field(default_factory=dict)
    stop_event: threading.Event = field(default_factory=threading.Event, repr=False)
    latest_jpeg: bytes | None = field(default=None, repr=False)
    latest_frame_version: int = field(default=0, repr=False)
    thread: threading.Thread | None = field(default=None, repr=False)
    manual_connected: bool = field(default=False, repr=False)
    preview_event: threading.Event = field(default_factory=threading.Event, repr=False)
    preview_error: str | None = field(default=None, repr=False)
    spacemouse_status: str | None = None
    spacemouse_connected: bool | None = None
    spacemouse_stale: bool | None = None
    spacemouse_latency_ms: float | None = None
    spacemouse_deadman_ms: int | None = None
    spacemouse_calibration: dict[str, Any] | None = field(default=None, repr=False)
    spacemouse_diagnostics: dict[str, Any] | None = field(default=None, repr=False)
    spacemouse_samples: list[dict[str, Any]] = field(default_factory=list, repr=False)
    controller_status: str | None = None
    controller_connected: bool | None = None
    controller_stale: bool | None = None
    controller_latency_ms: float | None = None
    controller_deadman_ms: int | None = None
    controller_calibration: dict[str, Any] | None = field(default=None, repr=False)
    controller_diagnostics: dict[str, Any] | None = field(default=None, repr=False)
    # Settings, noise and outcome of an agent takeover; None for every other run.
    agent: dict[str, Any] | None = None
    # Where the external policy connects while the run waits for it.
    agent_socket: str | None = field(default=None, repr=False)

    @property
    def episode_dir(self) -> Path:
        return self.output_dir / "episodes" / "episode_000"

    @property
    def trajectory_segments(self) -> list[dict[str, Any]]:
        segments = [dict(segment) for segment in self.prefix_segments]
        start = int(self.resume_step or 0)
        if self.action_count > start:
            segments.append(dict(start=start, end=self.action_count, origin_run_id=self.id,
                                 open_loop_steps=self.open_loop_steps))
        return segments

    @property
    def training_chunk_count(self) -> int:
        """Lightweight execution-grid count; Prepare adds success/query boundaries."""
        boundaries = {0, self.action_count, *(self.handoff_steps), int(self.resume_step or 0)}
        for segment in self.trajectory_segments:
            boundaries.update((segment["start"], segment["end"]))
        points = sorted(point for point in boundaries if 0 <= point <= self.action_count)
        count = 0
        for start, end in zip(points, points[1:]):
            segment = next((s for s in self.trajectory_segments if s["start"] <= start < s["end"]), {})
            steps = int(segment.get("open_loop_steps", self.open_loop_steps))
            count += (end - start + steps - 1) // steps
        return count

    def public(self, artifacts: dict[str, str] | None = None) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "task_id": self.task_id or None,
            "level": self.task_level,
            "task_name": self.task_name,
            "task": self.task_prompt,
            "task_snapshot": self.task_snapshot,
            "parent_session_id": self.parent_session_id,
            "root_session_id": self.root_session_id,
            "source_trajectory": self.source_trajectory,
            "resume_step": self.resume_step,
            "control_mode": self.control_mode,
            "policy_id": self.policy_id,
            "policy_label": self.policy_label,
            "policy_family": self.policy_family,
            "policy_base_checkpoint": self.policy_base_checkpoint,
            "policy_overlay": self.policy_overlay,
            "policy_compatibility_sha256": self.policy_compatibility_sha256,
            "policy_content_sha256": self.policy_content_sha256,
            "work_job_id": self.work_job_id,
            "manual_source": self.manual_source,
            "controller_id": self.manual_source,
            "controller_status": self.controller_status,
            "controller_connected": self.controller_connected,
            "controller_stale": self.controller_stale,
            "controller_latency_ms": self.controller_latency_ms,
            "controller_deadman_ms": self.controller_deadman_ms,
            "manual_translation_gain": self.manual_translation_gain,
            "manual_rotation_gain": self.manual_rotation_gain,
            "manual_control_frame": self.manual_control_frame,
            "manual_requested_control_frame": self.manual_requested_control_frame,
            "spacemouse_status": self.spacemouse_status,
            "spacemouse_connected": self.spacemouse_connected,
            "spacemouse_stale": self.spacemouse_stale,
            "spacemouse_latency_ms": self.spacemouse_latency_ms,
            "spacemouse_deadman_ms": self.spacemouse_deadman_ms,
            "status": self.status,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "max_steps": self.max_steps,
            "open_loop_steps": self.open_loop_steps,
            "seed": self.seed,
            "init_state_index": self.init_state_index,
            "disabled_policy_cameras": list(self.disabled_policy_cameras),
            "stop_after_success": self.stop_after_success,
            "current_step": self.current_step,
            "state_count": self.state_count,
            "action_count": self.action_count,
            "training_chunk_count": self.training_chunk_count,
            "training_chunk_count_rule": "recorded_execution_v1",
            "policy_queries": self.policy_queries,
            "success": self.success,
            "success_confirmed": self.success_confirmed_step is not None,
            "success_confirmed_step": self.success_confirmed_step,
            "success_confirm_steps": self.success_confirm_steps,
            "error": self.error,
            "stopped_reason": self.stopped_reason,
            "measured_control_hz": self.measured_control_hz,
            "simulated_duration_seconds": self.simulated_duration_seconds,
            "output_dir": str(self.output_dir),
            "trajectory": self.trajectory,
            "branchable": self.branchable and self.status in TERMINAL_STATES,
            "legacy": False,
            "managed": self.managed,
            "preparation_phase": self.preparation_phase,
            "preparation_message": self.preparation_message,
            "countdown_remaining": self.countdown_remaining,
            "preview_ready": self.preview_ready,
            "preparation_timing": dict(self.preparation_timing),
            "artifacts": artifacts or {},
            **({} if self.agent is None else {"agent": dict(self.agent), "agent_socket": self.agent_socket}),
        }


@dataclass
class SimulationDraft:
    """One non-persistent, editable original-run draft."""

    id: str
    task_id: str
    max_steps: int
    open_loop_steps: int
    seed: int = 0
    init_state_index: int = 0
    disabled_policy_cameras: tuple[str, ...] = ()
    stop_after_success: bool = False
    policy_id: str = "base"
    policy_label: str | None = None
    policy_content_sha256: str | None = None
    preview_status: str = "PREPARING"
    preview_revision: int = 1
    error: str | None = None
    latest_jpeg: bytes | None = field(default=None, repr=False)

    def public(self, task: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": self.id,
            "task_id": self.task_id,
            "max_steps": self.max_steps,
            "open_loop_steps": self.open_loop_steps,
            "seed": self.seed,
            "init_state_index": self.init_state_index,
            "disabled_policy_cameras": list(self.disabled_policy_cameras),
            "stop_after_success": self.stop_after_success,
            "policy_id": self.policy_id,
            "policy_label": self.policy_label,
            "preview_status": self.preview_status,
            "preview_revision": self.preview_revision,
            "preview_ready": self.preview_status == "READY",
            "preview_available": self.latest_jpeg is not None,
            "error": self.error,
            "task": task,
        }


def summarize_runs(runs: list[dict[str, Any]], project_id: str | None = None) -> dict[str, Any]:
    """Run counts for the dataset overview; successes are confirmed successes.

    A run view's ``success`` is the instantaneous "done at least once" flag;
    the overview counts ``success_confirmed`` so it agrees with run lists and
    dataset classification.
    """
    def confirmed(run: dict[str, Any]) -> bool:
        return run.get("status") != "ERROR" and bool(run.get("success_confirmed"))

    tasks: dict[tuple[Any, Any, Any], list[dict[str, Any]]] = {}
    for run in runs:
        tasks.setdefault((run.get("task_id"), run.get("task_name"), run.get("level")), []).append(run)
    successes = sum(confirmed(run) for run in runs)
    rows = [
        {"task_id": task_id, "task_name": task_name, "level": level, "runs": len(items),
         "successes": sum(confirmed(run) for run in items),
         "success_rate": sum(confirmed(run) for run in items) / len(items)}
        for (task_id, task_name, level), items in tasks.items()
    ]
    rows.sort(key=lambda row: (-row["runs"], str(row["task_name"] or "")))
    return {
        "project_id": project_id,
        "runs": len(runs),
        "completed": sum(run.get("status") == "COMPLETED" for run in runs),
        "errors": sum(run.get("status") == "ERROR" for run in runs),
        "successes": successes,
        "success_rate": successes / len(runs) if runs else 0.0,
        "tasks": rows,
    }
