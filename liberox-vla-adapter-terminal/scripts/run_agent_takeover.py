#!/usr/bin/env python3
"""Replay a recorded state and let one external policy take over, without the Web UI.

For developing and checking policies: it uses the platform's own restore, control
loop, noise and session code, but writes only a trajectory, two videos and a
result file. Recordings for training are made on the platform.

``--policy FILE`` starts a trusted policy file directly. For generated code use
``--socket PATH`` and start ``python -m agent_client`` inside the sandbox.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np

import eval_pickplace_direct as direct
from simulation_core import confirmed_success_step, run_control_loop, success_confirm_steps
from trajectory_utils import TrajectoryRecorder, load_trajectory, save_trajectory_bundle


def run_takeover(*, source: Path, resume_step: int, output: Path, settings: Any, noise_seed: int | None = None,
                 max_steps: int | None = None, socket_path: Path | None = None, policy: Path | None = None,
                 videos: bool = True) -> dict[str, Any]:
    from backend.app.agent.noise import derive_noise_seed
    from backend.app.agent.takeover import new_takeover, open_takeover
    from backend.app.simulators.libero_x import LiberoXSimulator

    arrays, metadata = load_trajectory(source)
    if not 0 <= resume_step < len(arrays["sim_state"]):
        raise ValueError(f"resume_step must be in [0, {len(arrays['sim_state']) - 1}]")
    horizon = int(metadata["target_total_steps"]) if max_steps is None else max_steps
    if horizon <= resume_step:
        raise ValueError("max_steps must exceed resume_step")
    seed, control_hz = int(metadata["seed"]), float(metadata["control_hz"])
    if noise_seed is None:
        noise_seed = derive_noise_seed(metadata["task_id"], seed, int(metadata["init_state_index"]),
                                       resume_step, settings.attempt)
    takeover = new_takeover(settings, noise_seed)
    config = replace(direct.load_config(direct.DEFAULT_CONFIG_PATH.resolve()), max_steps=horizon, trials=1,
                     headless=True, seed=seed)
    output.mkdir(parents=True)
    simulator = LiberoXSimulator(direct.load_runtime())
    recorder = TrajectoryRecorder.from_prefix(arrays, resume_step, control_hz)
    env = session = process = None
    connected = False

    def should_stop() -> bool:
        if process is not None and not connected and process.poll() is not None:
            raise RuntimeError("The policy exited before connecting; see its output above")
        return False

    result, error, stopped_reason = None, None, "error"
    with tempfile.TemporaryDirectory(prefix="agent-takeover-") as private:
        try:
            initial_state = arrays["sim_state"][resume_step]
            simulator.prewarm(Path(metadata["bddl"]), initial_state, config)
            env = simulator.create(Path(metadata["bddl"]), config, max_steps=horizon, seed=seed)
            observation = simulator.observations(env, simulator.restore(env, initial_state))
            simulator.restore_control_state(env, recorder.env_actions, control_hz, reanchor_nullspace=False)
            if np.max(np.abs(np.asarray(env.get_sim_state()) - initial_state)) > 1e-9:
                raise RuntimeError("MuJoCo state restoration mismatch")
            session = open_takeover(
                env=env, recorder=recorder, takeover=takeover, run_id=output.name, task=str(metadata["task"]),
                socket_path=socket_path or Path(private) / "run" / "agent.sock",
                max_steps=horizon, should_stop=should_stop)
            print(f"waiting for the policy on {session.socket_path}", flush=True)
            if policy is not None:
                process = subprocess.Popen(
                    [sys.executable, "-m", "agent_client", str(policy.resolve()), "--socket",
                     str(session.socket_path)],
                    cwd=PROJECT_ROOT, env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)})
            session.connect()
            connected = True
            result = run_control_loop(
                env=env, recorder=recorder, initial_observation=observation, target_action_count=horizon,
                rate_limiter=direct.RealTimeControlLimiter(control_hz, settings.realtime), action_source="agent",
                agent_query=session.query, agent_action_transform=session.execute,
                stop_after_success=bool(metadata.get("stop_after_success", False)), horizon_reason="max_steps")
            stopped_reason = result.stopped_reason
            session.end(stopped_reason)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            if session is not None:
                session.close()
            if process is not None:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
        try:
            executed = recorder.action_count - resume_step
            if executed and env is not None:
                direct.postprocess_recorded_trajectory(
                    runtime=simulator.runtime, env=env, recorder=recorder, save_observations=False,
                    combined_path=output / "vla_views.mp4" if videos else None,
                    main_view_path=output / "agentview.mp4" if videos else None,
                    fps=config.video_fps, video_camera=config.video_camera, video_width=config.video_width,
                    video_height=config.video_height, main_view_width=config.main_view_video_width,
                    main_view_height=config.main_view_video_height)
        finally:
            if env is not None:
                simulator.close(env)
    required = success_confirm_steps()
    confirmed = confirmed_success_step(recorder.dones, required)
    report = {
        "source_trajectory": str(source), "resume_step": resume_step, "max_steps": horizon,
        "executed_steps": recorder.action_count - resume_step, "stopped_reason": stopped_reason, "error": error,
        "success": any(recorder.dones), "success_confirmed": confirmed is not None,
        "success_confirmed_step": confirmed, "success_confirm_steps": required,
        "agent": {**takeover, **({} if session is None else session.report())},
    }
    inherited = ("task_id", "task", "seed", "init_state_index", "bddl", "control_hz", "stop_after_success")
    save_trajectory_bundle(
        recorder, output / "trajectory",
        {**{key: metadata[key] for key in inherited if key in metadata}, **report, "session_id": output.name,
         "control_mode": "agent", "source_resume_step": resume_step, "target_total_steps": horizon},
        save_observations=False, create_plot=False, save_metadata_json=False)
    (output / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trajectory", type=Path, required=True, help="recorded trajectory.npz to resume from")
    parser.add_argument("--resume-step", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory for the results")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--policy", type=Path, help="trusted policy file; runs without a sandbox")
    target.add_argument("--socket", type=Path, help="wait for an external policy; the parent directory must not exist")
    parser.add_argument("--max-steps", type=int, help="total steps including the prefix (default: as recorded)")
    parser.add_argument("--no-noise", action="store_true", help="debug only")
    parser.add_argument("--noise-seed", type=int)
    parser.add_argument("--attempt", type=int, default=0)
    parser.add_argument("--privileged", action="store_true", help="let the policy ask for simulator ground truth")
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args(argv)
    from backend.app.agent.session import AgentSettings
    settings = AgentSettings(noise=not args.no_noise, noise_seed=args.noise_seed, attempt=args.attempt,
                             privileged=args.privileged, realtime=args.realtime)
    report = run_takeover(source=args.trajectory, resume_step=args.resume_step, output=args.output,
                          settings=settings, noise_seed=args.noise_seed, max_steps=args.max_steps,
                          socket_path=args.socket, policy=args.policy, videos=not args.no_video)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if report["error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
