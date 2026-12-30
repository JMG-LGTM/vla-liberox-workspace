"""Platform side of an agent takeover.

The policy runs in its own process and owns no platform resource. It connects to a
per-run Unix socket, receives one observation per control step and answers with
one nominal action. The platform adds the noise, steps the simulator and records.

Shared by the simulation worker and the headless runner, so a policy behaves the
same in both.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import os
from pathlib import Path
import shutil
import socket
import time
from typing import Any, Callable

import numpy as np

from agent_client.wire import PROTOCOL_VERSION, Channel, PeerClosed, WireError
from simulation_core import AgentFinish

from .noise import ActionNoise

FINISH_REASONS = {"subgoal_done": "agent_subgoal_done", "stuck": "agent_stuck"}
PRIVILEGED_GROUPS = ("success", "objects", "bodies", "joints", "geoms")
MIN_IMAGE_SIZE, MAX_IMAGE_SIZE = 64, 512
MAX_AGENT_PAYLOAD = 1 << 16
CLIENT_FIELDS = ("name", "policy_sha256", "failure_mode", "author_model")

Observer = Callable[[dict[str, Any], int, "ObservationRequest"], tuple[dict[str, Any], dict[str, np.ndarray]]]


class AgentError(RuntimeError):
    """The takeover cannot continue; the run must end as ERROR."""


@dataclass(frozen=True)
class AgentSettings:
    """How one agent branch runs. Immutable once the branch exists."""

    noise: bool = True
    noise_seed: int | None = None
    attempt: int = 0
    privileged: bool = False
    realtime: bool = False
    connect_timeout_seconds: float = 60.0
    step_timeout_seconds: float = 60.0

    def __post_init__(self) -> None:
        for name in ("noise", "privileged", "realtime"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"agent.{name} must be a boolean")
        if self.noise_seed is not None and (type(self.noise_seed) is not int or not 0 <= self.noise_seed < 1 << 48):
            raise ValueError("agent.noise_seed must be an integer in [0, 2^48)")
        if type(self.attempt) is not int or self.attempt < 0:
            raise ValueError("agent.attempt must be a non-negative integer")
        for name in ("connect_timeout_seconds", "step_timeout_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 1 <= value <= 600:
                raise ValueError(f"agent.{name} must be in [1, 600]")

    def public(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ObservationRequest:
    """What the policy wants to see besides the robot state."""

    cameras: tuple[str, ...] = ()
    depth: bool = False
    size: int = 256
    privileged: tuple[str, ...] = ()

    @classmethod
    def parse(cls, value: Any, *, cameras: tuple[str, ...], privileged: bool) -> "ObservationRequest":
        if value is None:
            return cls()
        if not isinstance(value, dict) or set(value) - {"cameras", "depth", "size", "privileged"}:
            raise WireError("want accepts only cameras, depth, size and privileged")
        wanted, groups = value.get("cameras", []), value.get("privileged", [])
        for name, items, allowed in (("cameras", wanted, cameras), ("privileged", groups, PRIVILEGED_GROUPS)):
            if (not isinstance(items, list) or any(not isinstance(item, str) for item in items)
                    or len(set(items)) != len(items) or set(items) - set(allowed)):
                raise WireError(f"want.{name} must be a list chosen from {list(allowed)}")
        if groups and not privileged:
            raise WireError("This run does not provide simulator ground truth")
        depth, size = value.get("depth", False), value.get("size", 256)
        if type(depth) is not bool:
            raise WireError("want.depth must be a boolean")
        if type(size) is not int or not MIN_IMAGE_SIZE <= size <= MAX_IMAGE_SIZE:
            raise WireError(f"want.size must be an integer in [{MIN_IMAGE_SIZE}, {MAX_IMAGE_SIZE}]")
        return cls(tuple(wanted), depth, size, tuple(groups))


@dataclass
class AgentSession:
    """Serve exactly one policy connection for exactly one branch."""

    socket_path: Path
    settings: AgentSettings
    noise: ActionNoise
    observe: Observer
    welcome: dict[str, Any]
    cameras: tuple[str, ...]
    should_stop: Callable[[], bool]
    client: dict[str, str] = field(default_factory=dict)
    finish_detail: str | None = None
    clipped_steps: int = 0
    executed_steps: int = 0
    wait_seconds: float = 0.0
    _listener: socket.socket | None = None
    _channel: Channel | None = None
    _want: ObservationRequest = field(default_factory=ObservationRequest)
    _last_action: list[float] | None = None

    def open(self) -> None:
        """Create the private socket. Announce it only after this returns."""
        path = Path(self.socket_path)
        if len(os.fsencode(path)) > 107:
            raise AgentError(f"Agent socket path is too long: {path}")
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=False)
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            listener.bind(str(path))
            path.chmod(0o600)
            listener.listen(1)
            listener.settimeout(0.1)
        except BaseException:
            listener.close()
            shutil.rmtree(path.parent, ignore_errors=True)
            raise
        self._listener = listener

    def connect(self) -> bool:
        """Wait for the policy and greet it. False means the user stopped the run."""
        if self._listener is None:
            raise AgentError("Agent socket is not open")
        deadline = time.monotonic() + self.settings.connect_timeout_seconds
        while True:
            if self.should_stop():
                return False
            try:
                connection, _ = self._listener.accept()
                break
            except TimeoutError:
                if time.monotonic() >= deadline:
                    raise AgentError(
                        f"No agent policy connected within {self.settings.connect_timeout_seconds:g} s") from None
        self._listener.close()  # One policy per branch: a second connection is refused.
        self._listener = None
        self._channel = Channel(connection, max_payload=MAX_AGENT_PAYLOAD)
        received = self._receive()
        if received is None:
            return False
        with self._protocol_errors():
            if received["type"] != "hello":
                raise WireError("The first message must be hello")
            if received.get("protocol") != PROTOCOL_VERSION:
                raise WireError(f"Unsupported protocol {received.get('protocol')!r}; expected {PROTOCOL_VERSION}")
            client = received.get("client", {})
            if (not isinstance(client, dict) or set(client) - set(CLIENT_FIELDS)
                    or any(not isinstance(value, str) or len(value) > 200 for value in client.values())):
                raise WireError(f"client accepts only short strings for {list(CLIENT_FIELDS)}")
            self.client = dict(client)
            self._want = self._parse_want(received.get("want"))
        return self._send({"type": "welcome", "protocol": PROTOCOL_VERSION, **self.welcome,
                           "cameras": list(self.cameras), "privileged": self.settings.privileged,
                           "realtime": self.settings.realtime})

    def query(self, observation: dict[str, Any], step: int) -> np.ndarray | AgentFinish | None:
        """Send the current observation and return the policy's decision for this step."""
        if self._channel is None:
            raise AgentError("The agent policy is not connected")
        while True:
            state, arrays = self.observe(observation, step, self._want)
            if not self._send({"type": "obs", "step": step, "last_action": self._last_action, **state}, arrays):
                return None
            message = self._receive()
            if message is None:
                return None
            with self._protocol_errors():
                kind = message["type"]
                if kind == "observe":
                    self._want = self._parse_want(message.get("want"))
                    continue
                if kind == "finish":
                    return self._finish(message)
                if kind != "act":
                    raise WireError(f"Unexpected message {kind!r}")
                if message.get("step") != step or type(message.get("step")) is not int:
                    raise WireError(f"act is for step {message.get('step')!r}, but the current step is {step}")
                action = self._parse_action(message.get("action"))
                self._want = self._parse_want(message.get("want"))
            self._last_action = [float(value) for value in action]
            return action

    def execute(self, nominal: np.ndarray) -> np.ndarray:
        """Turn the nominal action into the executed one; called once per step."""
        self.executed_steps += 1
        self.clipped_steps += int(np.any(np.abs(np.asarray(nominal)[:6]) > 1.0))
        return self.noise.execute(nominal)

    def end(self, reason: str) -> None:
        """Tell the policy that the run is over; it may already be gone."""
        if self._channel is not None:
            try:
                self._channel.send({"type": "end", "reason": reason}, timeout=1.0)
            except (PeerClosed, TimeoutError):
                pass

    def close(self) -> None:
        for item in (self._channel, self._listener):
            if item is not None:
                item.close()
        self._channel = self._listener = None
        shutil.rmtree(Path(self.socket_path).parent, ignore_errors=True)

    def report(self) -> dict[str, Any]:
        """Facts about this takeover that belong in the run record."""
        return {"client": dict(self.client), "finish_detail": self.finish_detail,
                "executed_steps": self.executed_steps, "nominal_clipped_steps": self.clipped_steps,
                "policy_wait_seconds": round(self.wait_seconds, 3)}

    # -- helpers ---------------------------------------------------------------

    def _finish(self, message: dict[str, Any]) -> AgentFinish:
        reason, detail = message.get("reason"), message.get("detail", "")
        if reason not in FINISH_REASONS:
            raise WireError(f"finish.reason must be one of {list(FINISH_REASONS)}")
        if not isinstance(detail, str):
            raise WireError("finish.detail must be a string")
        if not self.executed_steps:
            raise WireError("The policy finished without executing any action")
        self.finish_detail = detail[:500]
        return AgentFinish(FINISH_REASONS[reason])

    def _parse_want(self, value: Any) -> ObservationRequest:
        return ObservationRequest.parse(value, cameras=self.cameras, privileged=self.settings.privileged)

    @staticmethod
    def _parse_action(value: Any) -> np.ndarray:
        if (not isinstance(value, list) or len(value) != 7
                or any(isinstance(item, bool) or not isinstance(item, (int, float)) for item in value)
                or not all(math.isfinite(item) and abs(item) <= 1e3 for item in value)):
            raise WireError("action must be a list of 7 finite numbers")
        if value[6] not in (-1, 1):
            raise WireError("The gripper command must be -1 (open) or +1 (close)")
        return np.asarray(value, dtype=np.float32)

    def _send(self, message: dict[str, Any], arrays: dict[str, np.ndarray] | None = None) -> bool:
        assert self._channel is not None
        try:
            return self._channel.send(message, arrays, timeout=self.settings.step_timeout_seconds,
                                      should_stop=self.should_stop)
        except TimeoutError:
            raise AgentError(f"The agent policy did not read for {self.settings.step_timeout_seconds:g} s") from None
        except PeerClosed as exc:
            raise AgentError(f"The agent policy disconnected: {exc}") from exc

    def _receive(self) -> dict[str, Any] | None:
        assert self._channel is not None
        started = time.monotonic()
        try:
            with self._protocol_errors():
                received = self._channel.receive(timeout=self.settings.step_timeout_seconds,
                                                 should_stop=self.should_stop)
        except TimeoutError:
            raise AgentError(
                f"The agent policy sent nothing for {self.settings.step_timeout_seconds:g} s") from None
        except PeerClosed as exc:
            raise AgentError(f"The agent policy disconnected: {exc}") from exc
        finally:
            self.wait_seconds += time.monotonic() - started
        return None if received is None else received[0]

    def _protocol_errors(self) -> "_ProtocolErrors":
        return _ProtocolErrors(self)


class _ProtocolErrors:
    """Report a malformed message to the policy, then fail the run."""

    def __init__(self, session: AgentSession):
        self.session = session

    def __enter__(self) -> None:
        return None

    def __exit__(self, kind, error, _traceback) -> bool:
        if kind is None or not issubclass(kind, WireError):
            return False
        channel = self.session._channel
        if channel is not None:
            try:
                channel.send({"type": "error", "detail": str(error)}, timeout=1.0)
            except (PeerClosed, TimeoutError):
                pass
        raise AgentError(f"Invalid message from the agent policy: {error}") from error
