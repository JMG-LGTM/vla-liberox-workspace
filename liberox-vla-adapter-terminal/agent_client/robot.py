"""Closed-loop robot interface used by generated takeover policies.

Everything reduces to one nominal action per control step. Commands are in metres
and radians; the platform adds its noise after this side has decided, so always
compute the next command from the newest observation. All poses are in the world
frame, quaternions are xyzw, and image rows count from the top.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import socket
from typing import Any, Iterable, Sequence

import numpy as np

from .wire import PROTOCOL_VERSION, Channel, WireError

MAX_OBSERVATION_BYTES = 1 << 26


class EpisodeEnded(Exception):
    """The platform ended the run: success, step limit or a user stop."""


class PolicyStuck(Exception):
    """Raise this from a policy that cannot make progress."""


def quaternion_to_matrix(xyzw: Sequence[float]) -> np.ndarray:
    x, y, z, w = np.asarray(xyzw, dtype=np.float64) / np.linalg.norm(xyzw)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rotation_vector(matrix: np.ndarray) -> np.ndarray:
    """Axis-angle vector of a rotation matrix, stable near 0 and pi."""
    matrix = np.asarray(matrix, dtype=np.float64)
    skew = np.array([matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1]]) / 2.0
    sine, cosine = float(np.linalg.norm(skew)), (float(np.trace(matrix)) - 1.0) / 2.0
    angle = float(np.arctan2(sine, cosine))
    if sine > 1e-6:
        return skew / sine * angle
    if cosine > 0:
        return skew
    axis = np.sqrt(np.maximum((np.diag(matrix) + 1.0) / 2.0, 0.0))
    pivot = int(np.argmax(axis))
    signs = np.where(matrix[pivot] + matrix[:, pivot] < 0, -1.0, 1.0)
    signs[pivot] = 1.0
    return axis * signs * angle


@dataclass(frozen=True)
class Camera:
    rgb: np.ndarray
    intrinsics: np.ndarray
    camera_to_world: np.ndarray
    depth: np.ndarray | None = None

    def deproject(self, column: float, row: float, distance: float | None = None) -> np.ndarray:
        """World position of a pixel, using the depth image unless a distance is given."""
        if distance is None:
            if self.depth is None:
                raise ValueError("This observation has no depth image")
            distance = float(self.depth[int(round(row)), int(round(column))])
        ray = np.linalg.solve(self.intrinsics, [column, row, 1.0]) * distance
        return self.camera_to_world[:3, :3] @ ray + self.camera_to_world[:3, 3]

    def deproject_mask(self, mask: np.ndarray) -> np.ndarray:
        """World positions, shape (N, 3), of every pixel selected by a boolean mask."""
        if self.depth is None:
            raise ValueError("This observation has no depth image")
        rows, columns = np.nonzero(mask)
        rays = np.linalg.solve(self.intrinsics, np.stack([columns, rows, np.ones(len(rows))]))
        points = rays * self.depth[rows, columns]
        return (self.camera_to_world[:3, :3] @ points).T + self.camera_to_world[:3, 3]

    def project(self, point: Sequence[float]) -> tuple[float, float, float]:
        """Column, row and distance of a world position."""
        x, y, z = self.camera_to_world[:3, :3].T @ (np.asarray(point, dtype=np.float64) - self.camera_to_world[:3, 3])
        column, row, _ = self.intrinsics @ [x / z, y / z, 1.0]
        return float(column), float(row), float(z)


@dataclass(frozen=True)
class Observation:
    step: int
    remaining_steps: int
    eef_pos: np.ndarray
    eef_quat: np.ndarray
    gripper_qpos: np.ndarray
    joint_pos: np.ndarray
    last_action: np.ndarray | None
    cameras: dict[str, Camera] = field(default_factory=dict)
    ground_truth: dict[str, Any] | None = None

    @property
    def gripper_width(self) -> float:
        """Distance between the fingers in metres."""
        return float(abs(self.gripper_qpos[0] - self.gripper_qpos[1]))


def _observation(message: dict[str, Any], arrays: dict[str, np.ndarray]) -> Observation:
    robot, action = message["robot"], message.get("last_action")
    return Observation(
        step=message["step"], remaining_steps=message["remaining_steps"],
        eef_pos=np.asarray(robot["eef_pos"]), eef_quat=np.asarray(robot["eef_quat_xyzw"]),
        gripper_qpos=np.asarray(robot["gripper_qpos"]), joint_pos=np.asarray(robot["joint_pos"]),
        last_action=None if action is None else np.asarray(action),
        cameras={name: Camera(arrays[f"{name}.rgb"], np.asarray(value["intrinsics"]),
                              np.asarray(value["camera_to_world"]), arrays.get(f"{name}.depth"))
                 for name, value in message.get("cameras", {}).items()},
        ground_truth=message.get("ground_truth"),
    )


class Robot:
    """One takeover. ``observation`` is always the newest state the platform sent."""

    def __init__(self, channel: Channel, welcome: dict[str, Any], observation: Observation):
        self._channel = channel
        self.info = welcome
        self.task: str = welcome["task"]
        self.observation = observation
        self.finished = False
        self.gripper: int = int(welcome["gripper"])
        self._translation = float(welcome["action"]["translation_m"])
        self._rotation = float(welcome["action"]["rotation_rad"])

    @classmethod
    def connect(cls, path: str, *, client: dict[str, str] | None = None, timeout: float = 60.0) -> "Robot":
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(timeout)
            sock.connect(str(path))
            channel = Channel(sock, max_payload=MAX_OBSERVATION_BYTES)
            channel.send({"type": "hello", "protocol": PROTOCOL_VERSION, "client": client or {}}, timeout=timeout)
            welcome, _ = cls._next(channel, "welcome")
            message, arrays = cls._next(channel, "obs")
        except BaseException:
            sock.close()
            raise
        return cls(channel, welcome, _observation(message, arrays))

    @staticmethod
    def _next(channel: Channel, expected: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        message, arrays = channel.receive()  # The platform owns the timeouts.
        if message["type"] == "end":
            raise EpisodeEnded(message["reason"])
        if message["type"] == "error":
            raise WireError(f"The platform rejected a message: {message['detail']}")
        if message["type"] != expected:
            raise WireError(f"Expected {expected}, received {message['type']}")
        return message, arrays

    def _exchange(self, message: dict[str, Any], want: dict[str, Any]) -> Observation:
        if want:
            message["want"] = {key: list(value) if key in {"cameras", "privileged"} else value
                               for key, value in want.items()}
        self._channel.send(message)
        self.observation = _observation(*self._next(self._channel, "obs"))
        return self.observation

    def look(self, cameras: Iterable[str] = ("agentview", "robot0_eye_in_hand"), *, depth: bool = True,
             size: int = 256, privileged: Iterable[str] = ()) -> Observation:
        """Get images (and ground truth, if this run allows it) without moving."""
        return self._exchange({"type": "observe"},
                              dict(cameras=cameras, depth=depth, size=size, privileged=privileged))

    def act(self, translation: Sequence[float] = (0, 0, 0), rotation: Sequence[float] = (0, 0, 0), *,
            speed: float = 1.0, **want: Any) -> Observation:
        """Execute one control step: a small world-frame motion in metres and radians.

        Commands beyond the per-step limit keep their direction and are shortened.
        ``want`` takes the same options as :meth:`look` for the next observation.
        """
        action = np.zeros(7)
        for part, value, limit in ((slice(0, 3), translation, self._translation),
                                   (slice(3, 6), rotation, self._rotation)):
            command = np.asarray(value, dtype=np.float64) / limit
            action[part] = command * min(1.0, speed / max(float(np.abs(command).max()), 1e-12))
        action[6] = self.gripper
        return self._exchange({"type": "act", "step": self.observation.step,
                               "action": [float(item) for item in action]}, want)

    def hold(self, steps: int = 1) -> Observation:
        for _ in range(steps):
            self.act()
        return self.observation

    def open_gripper(self, steps: int = 12) -> Observation:
        self.gripper = -1
        return self.hold(steps)

    def close_gripper(self, steps: int = 12) -> Observation:
        self.gripper = 1
        return self.hold(steps)

    def pose_error(self, position: Sequence[float] | None, quaternion: Sequence[float] | None,
                   ) -> tuple[np.ndarray, np.ndarray]:
        now = self.observation
        translation = np.zeros(3) if position is None else np.asarray(position, dtype=np.float64) - now.eef_pos
        rotation = np.zeros(3) if quaternion is None else rotation_vector(
            quaternion_to_matrix(quaternion) @ quaternion_to_matrix(now.eef_quat).T)
        return translation, rotation

    def move_to(self, position: Sequence[float] | None = None, quaternion: Sequence[float] | None = None, *,
                tolerance: float = 0.006, rotation_tolerance: float = 0.05, max_steps: int = 120,
                speed: float = 1.0, gain: float = 2.0, patience: int = 12) -> bool:
        """Servo to a gripper pose, re-planning every step. False if it was not reached.

        Gives up early after ``patience`` steps without getting closer, which is what
        contact or an unreachable pose looks like.
        """
        closest, waited = np.inf, 0
        for _ in range(max_steps):
            translation, rotation = self.pose_error(position, quaternion)
            if np.linalg.norm(translation) <= tolerance and np.linalg.norm(rotation) <= rotation_tolerance:
                return True
            # One combined distance: 0.1 rad counts like 1 cm.
            distance = float(np.linalg.norm(translation) + 0.1 * np.linalg.norm(rotation))
            closest, waited = (distance, 0) if distance < closest - 0.001 else (closest, waited + 1)
            if waited >= patience:
                return False
            self.act(gain * translation, gain * rotation, speed=speed)
        translation, rotation = self.pose_error(position, quaternion)
        return bool(np.linalg.norm(translation) <= tolerance and np.linalg.norm(rotation) <= rotation_tolerance)

    def retreat(self, height: float = 0.10, **options: Any) -> bool:
        """Move straight up from the current position."""
        return self.move_to(self.observation.eef_pos + [0.0, 0.0, height], **options)

    def finish(self, reason: str = "subgoal_done", detail: str = "") -> None:
        """End the takeover: ``subgoal_done`` or ``stuck``. The connection closes."""
        self.finished = True
        self._channel.send({"type": "finish", "reason": reason, "detail": detail[:500]})
        try:
            self._next(self._channel, "end")
        except (EpisodeEnded, ConnectionError):
            pass
        finally:
            self.close()

    def close(self) -> None:
        self._channel.close()
