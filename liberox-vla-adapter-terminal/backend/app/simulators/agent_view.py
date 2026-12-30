"""What an external agent policy may see of the LIBERO-X simulator.

Robot state and camera data are what a real robot would provide. Simulator ground
truth is a separate, explicitly requested group: robosuite's raw observation
already contains object poses, so nothing is forwarded unless it is listed here.
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np

ROBOT_STATE = {
    "eef_pos": "robot0_eef_pos",
    "eef_quat_xyzw": "robot0_eef_quat",
    "gripper_qpos": "robot0_gripper_qpos",
    "joint_pos": "robot0_joint_pos",
}
ROBOT_PREFIXES = ("robot0", "gripper0", "mount0")


def _base(env: Any) -> Any:
    return getattr(env, "env", env)


def _pose(position: Any, rotation: Any) -> list[list[float]]:
    pose = np.eye(4)
    pose[:3, :3] = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    pose[:3, 3] = np.asarray(position, dtype=np.float64)
    return pose.tolist()


def _xyzw(wxyz: Any) -> list[float]:
    w, x, y, z = (float(value) for value in wxyz)
    return [x, y, z, w]


def robot_state(observation: dict[str, Any]) -> dict[str, list[float]]:
    return {name: np.asarray(observation[key], dtype=np.float64).tolist() for name, key in ROBOT_STATE.items()}


def action_specification(env: Any) -> dict[str, Any]:
    """Physical meaning of one normalized action, read from the live controller."""
    controller = _base(env).robots[0].controller
    low, high = np.asarray(controller.output_min), np.asarray(controller.output_max)
    if (not controller.use_delta or controller.control_dim != 6
            or not np.allclose(low, -high) or len(set(high[:3])) != 1 or len(set(high[3:])) != 1):
        raise RuntimeError("Agent takeover requires a symmetric 6-DoF delta OSC_POSE controller")
    return {
        "type": "delta_eef_pose", "frame": "world", "rotation": "axis_angle",
        "translation_m": float(high[0]), "rotation_rad": float(high[3]),
        "gripper_open": -1, "gripper_close": 1,
    }


def robot_base_pose(env: Any) -> list[list[float]]:
    sim = _base(env).sim
    body = sim.model.body_name2id("robot0_base")
    return _pose(sim.data.body_xpos[body], sim.data.body_xmat[body])


def camera_frames(env: Any, cameras: Iterable[str], size: int, depth: bool,
                  ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Upright images with OpenCV calibration (x right, y down, z forward).

    MuJoCo renders bottom row first. Integer pixel coordinates are pixel centres.
    Rendering reads the simulator without advancing or refreshing it.
    """
    sim = _base(env).sim
    metadata, arrays = {}, {}
    near = float(sim.model.vis.map.znear * sim.model.stat.extent)
    far = float(sim.model.vis.map.zfar * sim.model.stat.extent)
    for camera in cameras:
        index = sim.model.camera_name2id(camera)
        rendered = sim.render(width=size, height=size, camera_name=camera, depth=depth)
        color, buffer = rendered if depth else (rendered, None)
        arrays[f"{camera}.rgb"] = np.asarray(color, dtype=np.uint8)[::-1]
        if buffer is not None:
            distance = near / (1.0 - np.asarray(buffer, dtype=np.float64) * (1.0 - near / far))
            arrays[f"{camera}.depth"] = distance[::-1].astype(np.float32)
        focal = 0.5 * size / np.tan(np.deg2rad(float(sim.model.cam_fovy[index])) / 2.0)
        centre = (size - 1) / 2.0
        metadata[camera] = {
            "intrinsics": [[focal, 0.0, centre], [0.0, focal, centre], [0.0, 0.0, 1.0]],
            "camera_to_world": _pose(sim.data.cam_xpos[index],
                                     np.asarray(sim.data.cam_xmat[index]).reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])),
        }
    return metadata, arrays


def ground_truth(env: Any, observation: dict[str, Any], groups: Iterable[str], *, success: bool) -> dict[str, Any]:
    """Simulator state no real robot has. Only for runs marked privileged."""
    sim = _base(env).sim
    model, data = sim.model, sim.data
    result: dict[str, Any] = {}

    def is_scene(name: str | None) -> bool:
        return bool(name) and not name.startswith(ROBOT_PREFIXES) and name != "world"

    for group in groups:
        if group == "success":
            result["success"] = bool(success)
        elif group == "objects":
            result["objects"] = {
                key[:-4]: {"position": np.asarray(value, dtype=np.float64).tolist(),
                           "quaternion_xyzw": np.asarray(observation[f"{key[:-4]}_quat"], dtype=np.float64).tolist()}
                for key, value in observation.items()
                if key.endswith("_pos") and "_to_" not in key and not key.startswith(ROBOT_PREFIXES)
                and f"{key[:-4]}_quat" in observation
            }
        elif group == "bodies":
            result["bodies"] = {
                name: {"position": data.body_xpos[index].tolist(), "quaternion_xyzw": _xyzw(data.body_xquat[index])}
                for index, name in ((i, model.body_id2name(i)) for i in range(model.nbody)) if is_scene(name)
            }
        elif group == "joints":
            result["joints"] = {}
            for name in model.joint_names:
                address = model.get_joint_qpos_addr(name) if is_scene(name) else None
                if isinstance(address, (int, np.integer)):  # Hinges and slides; free bodies are objects.
                    index = model.joint_name2id(name)
                    result["joints"][name] = {"position": float(data.qpos[address]),
                                              "range": model.jnt_range[index].tolist(),
                                              "axis_world": data.xaxis[index].tolist()}
        elif group == "geoms":
            result["geoms"] = [
                {"name": model.geom_id2name(index), "body": body, "type": int(model.geom_type[index]),
                 "collision": bool(model.geom_contype[index] or model.geom_conaffinity[index]),
                 "size": model.geom_size[index].tolist(), "position": data.geom_xpos[index].tolist(),
                 "rotation": np.asarray(data.geom_xmat[index]).reshape(3, 3).tolist()}
                for index, body in ((i, model.body_id2name(int(model.geom_bodyid[i]))) for i in range(model.ngeom))
                if is_scene(body)
            ]
        else:
            raise ValueError(f"Unknown ground truth group: {group}")
    return result


def agent_observation(env: Any, observation: dict[str, Any], request: Any, *, remaining_steps: int,
                      success: bool) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Build one message body: JSON state plus the image arrays that were asked for."""
    state: dict[str, Any] = {"remaining_steps": remaining_steps, "robot": robot_state(observation)}
    arrays: dict[str, np.ndarray] = {}
    if request.cameras:
        state["cameras"], arrays = camera_frames(env, request.cameras, request.size, request.depth)
    if request.privileged:
        state["ground_truth"] = ground_truth(env, observation, request.privileged, success=success)
    return state, arrays
