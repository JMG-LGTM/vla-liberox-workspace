"""Atomic persistence and read-only indexing of UI and legacy trajectories."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable

from .paths import storage_path

from simulation_core import confirmed_success_step, success_confirm_steps
from trajectory_utils import load_trajectory
import yaml


def atomic_write_csv(
    path: Path,
    fieldnames: list[str],
    rows: Iterable[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def atomic_write_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def atomic_write_yaml(path: Path, value: Any) -> None:
    payload = yaml.safe_dump(value, allow_unicode=True, sort_keys=False).encode("utf-8")
    atomic_write_bytes(path, payload)


def safe_artifacts(directory: Path) -> dict[str, str]:
    if not directory.is_dir():
        return {}
    artifacts: dict[str, str] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and not path.name.startswith("."):
            name = path.relative_to(directory).as_posix()
            artifacts[name] = str(path.resolve())
    return artifacts


def legacy_session_id(path: Path) -> str:
    digest = hashlib.sha1(str(storage_path(path.resolve(), original=True)).encode("utf-8")).hexdigest()[:16]
    return f"legacy-{digest}"


def recorded_policy_family(directory: Path, metadata: dict) -> str | None:
    """Old runs saved their family in the small config, not in run.json."""
    if isinstance(metadata.get("policy_family"), str) and metadata["policy_family"].strip():
        return metadata["policy_family"]
    try:
        raw = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
        policy = raw.get("policy") or {}
        for key in ("policy_id", "content_sha256"):
            recorded = metadata.get("policy_content_sha256" if key == "content_sha256" else key)
            if recorded and policy.get(key) and recorded != policy[key]:
                return None
        family = policy.get("family") or policy.get("provider")
        return family if isinstance(family, str) and family.strip() else None
    except (OSError, ValueError, AttributeError, yaml.YAMLError):
        return None


def scan_trajectories(roots: Iterable[Path]) -> list[dict[str, Any]]:
    """Return valid trajectories without changing legacy directories."""
    found: dict[Path, dict[str, Any]] = {}
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*.npz"):
            if path.name.endswith("_observations.npz") or path.name == "source_trajectory.npz":
                continue
            resolved = path.resolve()
            if resolved in found:
                continue
            try:
                trajectory, metadata = load_trajectory(resolved)
            except Exception:
                continue
            parent_id = metadata.get("parent_session_id")
            source = metadata.get("source_trajectory")
            is_branch = bool(parent_id or source)
            session_id = str(metadata.get("session_id") or legacy_session_id(resolved))
            run_directory = resolved.parent
            for candidate in resolved.parents:
                if (candidate / "run.json").is_file() or (candidate / "session.json").is_file():
                    run_directory = candidate
                    break
            found[resolved] = {
                "id": session_id,
                "kind": "branch" if is_branch else "original",
                "task_id": metadata.get("task_id"),
                "task_snapshot": metadata.get("task_snapshot"),
                "parent_session_id": parent_id,
                "root_session_id": metadata.get("root_session_id"),
                "source_trajectory": source,
                "resume_step": metadata.get("source_resume_step"),
                "control_mode": metadata.get("control_mode", "policy"),
                **({"agent": metadata["agent"]} if metadata.get("agent") else {}),
                "policy_id": metadata.get("policy_id") or "",
                "policy_label": metadata.get("policy_label"),
                "policy_family": recorded_policy_family(run_directory, metadata),
                "policy_base_checkpoint": metadata.get(
                    "policy_base_checkpoint", metadata.get("checkpoint")
                ),
                "policy_overlay": metadata.get("policy_overlay"),
                "policy_content_sha256": metadata.get("policy_content_sha256"),
                "policy_compatibility_sha256": metadata.get(
                    "policy_compatibility_sha256"
                ),
                "disabled_policy_cameras": list(metadata.get("disabled_policy_cameras") or []),
                "manual_source": metadata.get("manual_source"),
                "manual_translation_gain": metadata.get("manual_translation_gain"),
                "manual_rotation_gain": metadata.get("manual_rotation_gain"),
                "manual_control_frame": (metadata.get("manual_control_frame") or "world")
                if metadata.get("manual_source") == "spacemouse" else None,
                "manual_requested_control_frame": metadata.get("manual_requested_control_frame"),
                "spacemouse_connected": None,
                "spacemouse_stale": None,
                "spacemouse_latency_ms": None,
                "spacemouse_status": None,
                "spacemouse_deadman_ms": metadata.get("spacemouse_deadman_ms"),
                "status": "ERROR" if metadata.get("error") else "COMPLETED",
                "created_at": metadata.get("created_at"),
                "completed_at": metadata.get("completed_at"),
                "task": metadata.get("task"),
                "task_name": metadata.get("task_name"),
                "level": metadata.get("level"),
                "checkpoint": metadata.get("checkpoint"),
                "max_steps": int(metadata.get("target_total_steps", len(trajectory["env_action"]))),
                "open_loop_steps": metadata.get("open_loop_steps"),
                "stop_after_success": bool(metadata.get("stop_after_success", False)),
                "current_step": len(trajectory["env_action"]),
                "state_count": len(trajectory["sim_state"]),
                "action_count": len(trajectory["env_action"]),
                "training_chunk_count": metadata.get("training_chunk_count"),
                "policy_queries": int(metadata.get("policy_queries", len(trajectory.get("inference_query_step", [])))),
                "success": bool(metadata.get("success", bool(trajectory["done"].any()))),
                "success_confirmed": confirmed_success_step(trajectory["done"]) is not None,
                "success_confirmed_step": confirmed_success_step(trajectory["done"]),
                "success_confirm_steps": success_confirm_steps(),
                "error": metadata.get("error"),
                "stopped_reason": metadata.get("stopped_reason", "legacy"),
                "measured_control_hz": metadata.get("measured_control_hz"),
                "simulated_duration_seconds": metadata.get(
                    "simulated_duration_seconds",
                    len(trajectory["env_action"]) / float(metadata.get("control_hz", 20)),
                ),
                "output_dir": str(run_directory),
                "trajectory": str(resolved),
                "artifacts": safe_artifacts(run_directory),
                "branchable": not is_branch,
                "legacy": True,
                "managed": False,
            }
    return sorted(
        found.values(),
        key=lambda item: (item.get("created_at") or "", item["id"]),
        reverse=True,
    )
