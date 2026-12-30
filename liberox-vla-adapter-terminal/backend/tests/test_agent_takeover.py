"""Agent takeovers: wire format, session, noise, recording and dataset rules. No simulator."""
import hashlib
import json
import socket
import struct
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agent_client import EpisodeEnded, Robot
from agent_client.robot import Camera, quaternion_to_matrix, rotation_vector
from agent_client.wire import Channel, PeerClosed, WireError, encode
from backend.app.agent.noise import ActionNoise, ActionNoiseConfig, derive_noise_seed
from backend.app.agent.session import AgentError, AgentSession, AgentSettings, ObservationRequest
from backend.app.agent.takeover import new_takeover
from backend.app.domain.run import SimulationSession
from backend.app.simulators import agent_view
from simulation_core import AgentFinish, run_control_loop
from trajectory_utils import TrajectoryRecorder, load_trajectory, save_trajectory_bundle

CAMERAS = ("agentview", "robot0_eye_in_hand")
NO_WAIT = SimpleNamespace(wait_before_step=lambda: 0.0)


class FakeEnv:
    """Integrates translation so executed actions are visible in the state."""

    env = SimpleNamespace(control_freq=20)

    def __init__(self, success_at=None):
        self.index, self.position, self.success_at, self.executed = 0, np.zeros(3), success_at, []

    def get_sim_state(self):
        return np.array([self.index, *self.position], dtype=float)

    def obs(self):
        return {"robot0_eef_pos": self.position.copy(), "robot0_eef_quat": np.array([0., 0., 0., 1.]),
                "robot0_gripper_qpos": np.array([.01, -.01]), "robot0_joint_pos": np.zeros(7),
                "bowl_1_pos": np.array([9., 9., 9.]), "bowl_1_quat": np.array([0., 0., 0., 1.]),
                "object-state": np.full(4, 9.)}

    def step(self, action):
        self.executed.append(list(action))
        self.index += 1
        self.position = self.position + 0.05 * np.asarray(action[:3])
        return self.obs(), 0., self.success_at is not None and self.index >= self.success_at, {}


def observe(observation, step, request):
    state = {"remaining_steps": 100 - step, "robot": agent_view.robot_state(observation)}
    images = {f"{name}.rgb": np.zeros((request.size, request.size, 3), np.uint8) for name in request.cameras}
    if request.cameras:
        state["cameras"] = {name: {"intrinsics": np.eye(3).tolist(), "camera_to_world": np.eye(4).tolist()}
                            for name in request.cameras}
    return state, images


@pytest.fixture
def socket_root():
    """Unix socket paths are limited to 107 bytes, which pytest's own directories can exceed."""
    with tempfile.TemporaryDirectory(prefix="agent-") as path:
        yield Path(path)


@pytest.fixture
def session(socket_root):
    created = []

    def make(stop=None, **settings):
        stop = stop or threading.Event()
        noise = settings.pop("noise_config", ActionNoiseConfig(seed=1))
        item = AgentSession(
            socket_path=socket_root / f"r{len(created)}" / "agent.sock", settings=AgentSettings(**settings),
            noise=ActionNoise(noise), observe=observe, cameras=CAMERAS, should_stop=stop.is_set,
            welcome={"run_id": "r", "task": "open the drawer", "control_hz": 20., "step": 0, "max_steps": 100,
                     "gripper": -1, "action": {"translation_m": .05, "rotation_rad": .5}})
        item.open()
        created.append(item)
        return item
    yield make
    for item in created:
        item.close()


def in_thread(function):
    result = {}

    def run():
        try:
            result["value"] = function()
        except BaseException as exc:  # Reported to the test, which decides what is expected.
            result["error"] = exc
    thread = threading.Thread(target=run, daemon=True)
    thread.start()

    def wait():
        thread.join(10)
        assert not thread.is_alive(), "the policy side is stuck"
        return result
    return wait


def take_over(session, policy, *, env=None, recorder=None, target=100, stop=None, **loop):
    """Run a policy function against a session through the real control loop."""
    env = env or FakeEnv()
    if recorder is None:
        recorder = TrajectoryRecorder(capture_images=False)
        recorder.record_initial(env, env.obs())
    wait = in_thread(lambda: policy(Robot.connect(session.socket_path)))
    session.connect()
    try:
        result = run_control_loop(
            env=env, recorder=recorder, initial_observation=env.obs(), target_action_count=target,
            rate_limiter=NO_WAIT, action_source="agent", agent_query=session.query,
            agent_action_transform=session.execute, horizon_reason="max_steps",
            stop_requested=None if stop is None else stop.is_set, **loop)
        session.end(result.stopped_reason)
    finally:
        session.close()
        client = wait()
    return result, recorder, client


# -- wire ----------------------------------------------------------------------

def test_wire_round_trip_and_rejected_frames():
    left, right = (Channel(item, max_payload=64) for item in socket.socketpair())
    arrays = {"a": np.arange(6, dtype=np.float32).reshape(2, 3), "b": np.zeros((0, 3), np.uint8)}
    left.send({"type": "x", "text": "中文"}, arrays)
    message, received = right.receive(timeout=1)
    assert message == {"type": "x", "text": "中文"}
    for name in arrays:
        np.testing.assert_array_equal(received[name], arrays[name])
        assert received[name].dtype == arrays[name].dtype
    with pytest.raises(WireError, match="dtype"):
        encode({"type": "x"}, {"a": np.array([object()])})
    with pytest.raises(ValueError):
        encode({"type": "x", "value": float("nan")})
    with pytest.raises(TimeoutError):
        right.receive(timeout=.05)
    assert right.receive(timeout=5, should_stop=lambda: True) is None


@pytest.mark.parametrize("header,message", [
    (b"not json", "Invalid message header"), (b"[1,2]", "must be a JSON object"), (b'{"a":1}', "with a type"),
    (b'{"type":"x","v":NaN}', "NaN is not allowed"),
    (b'{"type":"x","arrays":[{"name":"a","dtype":"object","shape":[1]}]}', "Invalid array"),
    (b'{"type":"x","arrays":[{"name":"a","dtype":"uint8","shape":[-1]}]}', "Invalid array"),
    (b'{"type":"x","arrays":[{"name":"a","dtype":"uint8","shape":[65]}]}', "payload exceeds"),
])
def test_wire_rejects_hostile_headers(header, message):
    left, right = socket.socketpair()
    channel = Channel(right, max_payload=64)
    left.sendall(struct.pack(">I", len(header)) + header)
    with pytest.raises(WireError, match=message):
        channel.receive(timeout=1)
    left.sendall(struct.pack(">I", 1 << 31))
    with pytest.raises(WireError):
        channel.receive(timeout=1)
    left.close()


def test_wire_reports_a_closed_peer_and_reassembles_split_frames():
    left, right = socket.socketpair()
    channel, frame = Channel(right, max_payload=64), encode({"type": "x"}, {"a": np.ones(4)})
    sender = threading.Thread(target=lambda: [(left.sendall(frame[i:i + 1]), time.sleep(.0005))
                                              for i in range(len(frame))])
    sender.start()
    message, arrays = channel.receive(timeout=5)
    sender.join()
    assert message["type"] == "x" and arrays["a"].tolist() == [1.] * 4
    left.sendall(frame[:5])
    left.close()
    with pytest.raises(PeerClosed):
        channel.receive(timeout=1)


# -- noise ---------------------------------------------------------------------

def test_noise_is_the_stationary_clipped_process_and_leaves_global_randomness_alone():
    before = np.random.get_state()[1].copy()
    wide = ActionNoise(ActionNoiseConfig(seed=3, clip_translation=1., clip_rotation=1.))
    eta = np.stack([wide.execute(np.zeros(7)) for _ in range(40000)])
    np.testing.assert_array_equal(np.random.get_state()[1], before)
    np.testing.assert_allclose(eta[:, :6].std(axis=0), .02, rtol=.08)
    lag = [np.corrcoef(eta[:-1, axis], eta[1:, axis])[0, 1] for axis in range(6)]
    np.testing.assert_allclose(lag, .85, atol=.02)
    assert not eta[:, 6].any()
    # The first sample already has the stationary spread rather than the innovation's.
    first = np.stack([ActionNoise(ActionNoiseConfig(seed=seed)).execute(np.zeros(7))[:6] for seed in range(3000)])
    np.testing.assert_allclose(first.std(), .02, rtol=.05)
    loud = ActionNoise(ActionNoiseConfig(seed=3, sigma=1.))
    eta = np.abs(np.stack([loud.execute(np.zeros(7)) for _ in range(200)]))
    assert eta[:, :3].max() == pytest.approx(.09) and eta[:, 3:6].max() == pytest.approx(.06)


def test_noise_is_reproducible_and_execution_stays_in_range():
    nominal = np.array([1., -1., 3., 0., .5, -9., 1.])
    runs = [np.stack([noise.execute(nominal) for _ in range(20)])
            for noise in (ActionNoise(ActionNoiseConfig(seed=5)) for _ in range(2))]
    np.testing.assert_array_equal(*runs)
    assert np.abs(runs[0]).max() <= 1. and (runs[0][:, 6] == 1.).all()
    assert not np.array_equal(runs[0], np.stack(
        [noise.execute(nominal) for noise in [ActionNoise(ActionNoiseConfig(seed=6))] for _ in range(20)]))
    quiet = ActionNoise(ActionNoiseConfig(seed=5, enabled=False))
    np.testing.assert_allclose(quiet.execute(nominal), [1., -1., 1., 0., .5, -1., 1.])
    seeds = {derive_noise_seed("task", seed, init, 120, attempt)
             for seed in range(3) for init in range(3) for attempt in range(3)}
    assert len(seeds) == 27 and max(seeds) < 1 << 48
    assert derive_noise_seed("task", 1, 2, 3, 0) == derive_noise_seed("task", 1, 2, 3, 0)


# -- session and control loop ----------------------------------------------------

def test_records_the_nominal_action_and_executes_the_noisy_one(session):
    commands = []

    def policy(robot):
        assert robot.task == "open the drawer" and robot.gripper == -1
        for _ in range(5):
            before = robot.observation.eef_pos
            commands.append(np.clip(.02 - before[0], -.05, .05) / .05)
            robot.act([.02 - before[0], 0, 0])
        robot.close_gripper(steps=2)
        robot.finish("subgoal_done", "handle grasped")

    env = FakeEnv()
    item = session()
    result, recorder, client = take_over(item, policy, env=env)
    assert "error" not in client
    assert result.stopped_reason == "agent_subgoal_done" and result.executed_steps == 7
    data = recorder.arrays()
    np.testing.assert_allclose(data["raw_action"][:5, 0], commands, atol=1e-6)
    np.testing.assert_array_equal(data["raw_action"][:, 6], [-1.] * 5 + [1.] * 2)
    np.testing.assert_array_equal(data["env_action"], np.asarray(env.executed, np.float32))
    expected = ActionNoise(ActionNoiseConfig(seed=1))
    np.testing.assert_array_equal(data["env_action"], [expected.execute(row) for row in data["raw_action"]])
    assert np.abs(data["env_action"] - data["raw_action"])[:, :6].max() > 0
    assert set(data["action_source"]) == {"agent"} and item.finish_detail == "handle grasped"
    assert item.report()["executed_steps"] == 7
    assert not item.socket_path.parent.exists()


def test_looking_does_not_advance_the_run_and_images_are_sent_only_on_request(session):
    seen = []

    def policy(robot):
        seen.append(robot.observation.cameras)
        seen.append(robot.look(size=64).cameras["agentview"].rgb.shape)
        assert robot.observation.step == 0
        seen.append(robot.act([0, 0, .01]).cameras)
        seen.append(set(robot.act([0, 0, .01], cameras=["agentview"], size=80).cameras))
        robot.finish("stuck")
    result, recorder, client = take_over(session(), policy)
    assert "error" not in client
    assert seen == [{}, (64, 64, 3), {}, {"agentview"}]
    assert result.stopped_reason == "agent_stuck" and recorder.action_count == 2


def test_move_to_reaches_its_target_and_gives_up_when_blocked(session):
    class Wall(FakeEnv):
        def step(self, action):
            result = super().step(action)
            self.position[0] = min(self.position[0], .1)
            return self.obs(), *result[1:]
    seen = []

    def policy(robot):
        seen.append((robot.move_to([.08, .05, 0], gain=1), robot.observation.step))
        seen.append((robot.move_to([.3, .05, 0], gain=1, max_steps=80), robot.observation.step))
        robot.finish("stuck")
    _, _, client = take_over(session(), policy, env=Wall())
    assert "error" not in client
    assert seen[0][0] is True and seen[0][1] < 10
    assert seen[1][0] is False and seen[1][1] - seen[0][1] < 25


@pytest.mark.parametrize("message,detail", [
    ({"type": "act", "step": 5, "action": [0, 0, 0, 0, 0, 0, 1]}, "current step is 0"),
    ({"type": "act", "step": 0, "action": [0] * 6}, "7 finite numbers"),
    ({"type": "act", "step": 0, "action": [0, 0, 0, 0, 0, 0, True]}, "7 finite numbers"),
    ({"type": "act", "step": 0, "action": [1e9, 0, 0, 0, 0, 0, 1]}, "7 finite numbers"),
    ({"type": "act", "step": 0, "action": [0, 0, 0, 0, 0, 0, .5]}, "gripper command"),
    ({"type": "finish", "reason": "subgoal_done"}, "without executing"),
    ({"type": "finish", "reason": "success"}, "finish.reason"),
    ({"type": "observe", "want": {"privileged": ["objects"]}}, "ground truth"),
    ({"type": "observe", "want": {"cameras": ["birdview"]}}, "want.cameras"),
    ({"type": "observe", "want": {"size": 4096}}, "want.size"),
    ({"type": "reset"}, "Unexpected message"),
])
def test_invalid_messages_end_the_run_as_an_error(session, message, detail):
    replies = []

    def policy(robot):
        robot._channel.send(message)
        replies.append(robot._channel.receive(timeout=5)[0])
    with pytest.raises(AgentError, match=detail):
        take_over(session(), policy)
    assert replies[0]["type"] == "error" and detail in replies[0]["detail"]


def test_silent_missing_and_crashed_policies_are_errors(session):
    with pytest.raises(AgentError, match="No agent policy connected within 1 s"):
        session(connect_timeout_seconds=1).connect()
    with pytest.raises(AgentError, match="sent nothing for 1 s"):
        take_over(session(step_timeout_seconds=1), lambda robot: time.sleep(1.5))
    env, recorder = FakeEnv(), TrajectoryRecorder(capture_images=False)
    recorder.record_initial(env, env.obs())

    def crash(robot):
        robot.hold(3)
        robot.close()
    with pytest.raises(AgentError, match="disconnected"):
        take_over(session(), crash, env=env, recorder=recorder)
    assert recorder.action_count == 3  # What was executed is still recorded.


def test_user_stop_success_and_limit_reach_the_policy(session):
    stop = threading.Event()
    reasons = []

    def forever(robot):
        try:
            while True:
                robot.hold()
                if robot.observation.step == 4 and stopping:
                    stop.set()
        except EpisodeEnded as exc:
            reasons.append(str(exc))
    stopping = True
    result, _, _ = take_over(session(stop=stop), forever, stop=stop)
    stopping = False
    assert result.stopped_reason == "user_stop"
    result, recorder, _ = take_over(session(), forever, env=FakeEnv(success_at=3), stop_after_success=True)
    assert result.success and result.stopped_reason == "success_after_delay" and recorder.action_count == 43
    result, recorder, _ = take_over(session(), forever, target=6)
    assert result.stopped_reason == "max_steps" and recorder.action_count == 6
    assert reasons == ["user_stop", "success_after_delay", "max_steps"]


def test_waiting_for_a_policy_honours_a_stop_and_serves_only_one_client(session):
    stop = threading.Event()
    stop.set()
    assert session(stop=stop).connect() is False
    item = session()
    wait = in_thread(lambda: Robot.connect(item.socket_path))
    assert item.connect() is True
    with pytest.raises(ConnectionRefusedError):
        socket.socket(socket.AF_UNIX).connect(str(item.socket_path))
    assert item.socket_path.stat().st_mode & 0o777 == 0o600
    assert item.socket_path.parent.stat().st_mode & 0o777 == 0o700
    item.close()
    assert isinstance(wait()["error"], ConnectionError)


@pytest.mark.parametrize("settings", [
    dict(noise=1), dict(noise_seed=-1), dict(noise_seed=1 << 48), dict(attempt=True),
    dict(connect_timeout_seconds=0), dict(step_timeout_seconds="60")])
def test_settings_are_strict(settings):
    with pytest.raises(ValueError):
        AgentSettings(**settings)


def test_control_loop_needs_exactly_one_source_and_accepts_a_finish_without_steps():
    env, recorder = FakeEnv(), TrajectoryRecorder(capture_images=False)
    recorder.record_initial(env, env.obs())
    common = dict(env=env, recorder=recorder, initial_observation=env.obs(), target_action_count=5,
                  rate_limiter=NO_WAIT, action_source="agent")
    with pytest.raises(ValueError, match="exactly one"):
        run_control_loop(**common, agent_query=lambda *_: None, manual_query=lambda _: None,
                         agent_action_transform=np.asarray)
    with pytest.raises(ValueError, match="agent_action_transform"):
        run_control_loop(**common, agent_query=lambda *_: None)
    result = run_control_loop(**common, agent_query=lambda *_: AgentFinish("agent_stuck"),
                              agent_action_transform=np.asarray)
    assert result.executed_steps == 0 and result.stopped_reason == "agent_stuck"


# -- what a policy can see -------------------------------------------------------

def test_robot_state_never_contains_simulator_truth():
    state, arrays = agent_view.agent_observation(
        SimpleNamespace(), FakeEnv().obs(), ObservationRequest(), remaining_steps=1, success=True)
    assert set(state) == {"remaining_steps", "robot"} and not arrays
    assert set(state["robot"]) == {"eef_pos", "eef_quat_xyzw", "gripper_qpos", "joint_pos"}
    assert "9.0" not in json.dumps(state)
    with pytest.raises(WireError, match="ground truth"):
        ObservationRequest.parse({"privileged": ["success"]}, cameras=CAMERAS, privileged=False)
    assert ObservationRequest.parse({"privileged": ["success"]}, cameras=CAMERAS,
                                    privileged=True).privileged == ("success",)


def test_client_geometry():
    from scipy.spatial.transform import Rotation
    for angle in (1e-9, .3, 2., np.pi - 1e-9, np.pi):
        vector = angle * np.array([2., -1., .5]) / np.linalg.norm([2., -1., .5])
        rotation = Rotation.from_rotvec(vector)
        np.testing.assert_allclose(quaternion_to_matrix(rotation.as_quat()), rotation.as_matrix(), atol=1e-12)
        back = Rotation.from_rotvec(rotation_vector(rotation.as_matrix())).as_matrix()
        np.testing.assert_allclose(back, rotation.as_matrix(), atol=1e-6)
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = Rotation.from_euler("xyz", [2.8, .2, .4]).as_matrix(), [.1, .2, 1.5]
    camera = Camera(np.zeros((8, 8, 3), np.uint8), np.array([[9., 0, 3.5], [0, 9., 3.5], [0, 0, 1.]]), pose,
                    np.full((8, 8), .7, np.float32))
    point = camera.deproject(6, 2)
    np.testing.assert_allclose(camera.project(point), [6, 2, .7], atol=1e-6)
    mask = np.zeros((8, 8), bool)
    mask[2, 6] = True
    np.testing.assert_allclose(camera.deproject_mask(mask), [point], atol=1e-6)


# -- platform record ---------------------------------------------------------------

def agent_worker(tmp_path, socket_root, monkeypatch, env, **settings):
    """The real session runner with only the simulator, preview and video replaced."""
    import eval_pickplace_direct as direct
    from backend.app.agent import takeover
    from backend.app.recording.episode_recorder import EpisodeRecorderFactory
    from backend.app.workers.simulation_worker import SimulationManager
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(socket_root))
    monkeypatch.setattr(takeover, "action_specification", lambda _: {"translation_m": .05, "rotation_rad": .5})
    monkeypatch.setattr(takeover, "robot_base_pose", lambda _: np.eye(4).tolist())

    def postprocess(**kwargs):
        recorder = kwargs["recorder"]
        recorder.agentview_images = [np.zeros((2, 2, 3), np.uint8) for _ in recorder.sim_states]
        recorder.wrist_images = [image.copy() for image in recorder.agentview_images]
        recorder.capture_images = True
        kwargs["combined_path"].write_bytes(b"paired")
        kwargs["main_view_path"].write_bytes(b"main")
    monkeypatch.setattr(direct, "postprocess_recorded_trajectory", postprocess)
    parent_env = FakeEnv()
    parent = TrajectoryRecorder(capture_images=False)
    parent.record_initial(parent_env, parent_env.obs())
    for _ in range(4):
        action = np.array([.5, 0, 0, 0, 0, 0, 1.])
        observation, reward, done, _ = parent_env.step(action)
        parent.record_transition(parent_env, observation, action, action, reward, done, "policy")
    save_trajectory_bundle(parent, tmp_path / "source", {"seed": 7, "task": "bowl", "session_id": "root"},
                           create_plot=False)
    env.index, env.position = 2, parent.sim_states[2][1:].copy()
    record = SimulationSession(
        id="agent-run", kind="branch", output_dir=tmp_path / "run", max_steps=60, open_loop_steps=8, seed=7,
        resume_step=2, control_mode="agent", source_trajectory=str(tmp_path / "source.npz"), task_prompt="bowl",
        task_id="t", root_session_id="root", parent_session_id="root", stop_after_success=True)
    record.agent = new_takeover(AgentSettings(**settings), 11)
    record.episode_dir.mkdir(parents=True)
    worker = object.__new__(SimulationManager)
    worker.lock, worker.active_session_id = threading.RLock(), record.id
    worker.factr_controller = worker.controller = worker.runtime = None
    worker.eval_config = direct.load_config(direct.DEFAULT_CONFIG_PATH)
    worker.ui_config = SimpleNamespace(port=1)
    worker.evaluator = SimpleNamespace(success=bool)
    worker.recorder_factory = SimpleNamespace(branch=EpisodeRecorderFactory.branch, save=EpisodeRecorderFactory.save,
                                              compare=lambda *a, **kw: {})
    worker.catalog = SimpleNamespace(entry=lambda _: SimpleNamespace(prompt="bowl"),
                                     paths=lambda _: ("bddl", None))
    controls = []
    worker.simulator = SimpleNamespace(
        prewarm=lambda *a: None, create=lambda *a, **kw: env, restore=lambda *a: env.obs(),
        observations=lambda _, observation: observation, close=lambda _: None,
        restore_control_state=lambda *a, **kw: controls.append(kw))
    worker.preview = SimpleNamespace(submit=lambda item, _state: item.preview_event.set())
    statuses = []
    worker._persist_manifest = lambda item: statuses.append((item.status, item.preparation_phase))
    return worker, record, statuses, controls


def connect_when_ready(record, policy):
    def run():
        deadline = time.monotonic() + 10
        while record.agent_socket is None:
            assert time.monotonic() < deadline
            time.sleep(.005)
        return policy(Robot.connect(record.agent_socket))
    return in_thread(run)


def test_worker_records_an_agent_branch_like_any_other(tmp_path, socket_root, monkeypatch):
    env = FakeEnv(success_at=6)
    worker, record, statuses, controls = agent_worker(tmp_path, socket_root, monkeypatch, env)

    def policy(robot):
        assert robot.gripper == 1  # Taken from the last executed action.
        assert robot.observation.step == 2
        try:
            while True:
                robot.act([.01, 0, 0])
        except EpisodeEnded:
            pass
    wait = connect_when_ready(record, policy)
    worker._run_session(record)
    assert "error" not in wait()
    assert record.status == "COMPLETED" and record.stopped_reason == "success_after_delay" and record.success
    assert ("READY", "waiting_agent") in statuses and controls == [{"reanchor_nullspace": False}]
    data, metadata = load_trajectory(record.episode_dir / "trajectory.npz")
    assert data["action_source"].tolist()[:3] == ["policy", "policy", "agent"]
    np.testing.assert_allclose(data["raw_action"][2:, 0], .2, atol=1e-6)
    np.testing.assert_array_equal(data["env_action"][2:], np.asarray(env.executed, np.float32))
    assert metadata["agent"]["noise"]["seed"] == 11 and metadata["agent"]["executed_steps"] == len(env.executed)
    assert metadata["handoff_steps"] == [0, 2] and metadata["realtime_control"] is False
    assert [item["origin_run_id"] for item in metadata["trajectory_segments"]] == ["root", "agent-run"]
    summary = json.loads((record.output_dir / "summary.json").read_text())
    assert summary["agent"]["settings"]["noise"] is True
    public = record.public()
    assert public["agent"]["noise"]["enabled"] is True and public["agent_socket"] is None
    assert not list(socket_root.glob("liberox-agent-1/*"))
    # After a restart the run is read back from its trajectory and must stay usable.
    from backend.app.services.run_continuation import continuation_public
    from backend.app.storage.files import scan_trajectories
    reloaded, = scan_trajectories([record.output_dir])
    assert reloaded["agent"] == record.agent and continuation_public(reloaded | {"output_dir": str(
        record.output_dir)})["can_promote"]


def test_worker_marks_a_crashed_policy_as_an_error_and_keeps_its_steps(tmp_path, socket_root, monkeypatch):
    worker, record, _, _ = agent_worker(tmp_path, socket_root, monkeypatch, FakeEnv())

    def crash(robot):
        robot.hold(3)
        robot.close()
    wait = connect_when_ready(record, crash)
    worker._run_session(record)
    wait()
    assert record.status == "ERROR" and "disconnected" in record.error and record.stopped_reason == "error"
    assert len(load_trajectory(record.episode_dir / "trajectory.npz")[0]["env_action"]) == 5
    assert not list(socket_root.glob("liberox-agent-1/*"))


def test_socket_directory_must_be_private(tmp_path, monkeypatch):
    from backend.app.agent.takeover import private_socket_path
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    assert private_socket_path("1", "run") == tmp_path / "liberox-agent-1" / "run" / "agent.sock"
    (tmp_path / "liberox-agent-1").chmod(0o755)
    with pytest.raises(RuntimeError, match="not private"):
        private_socket_path("1", "run")
    (tmp_path / "liberox-agent-2").symlink_to(tmp_path)
    with pytest.raises(RuntimeError, match="not private"):
        private_socket_path("2", "run")


def test_branch_request_and_creation_rules(tmp_path):
    from pydantic import ValidationError
    from backend.app.api.models import CreateBranchRequest
    from backend.app.workers.simulation_worker import SimulationManager
    from test_ui_config_storage import _write_minimal_trajectory
    body = dict(resume_step=1, control_mode="agent", open_loop_steps=8)
    assert CreateBranchRequest(**body).agent is None
    assert CreateBranchRequest(**body, agent={"attempt": 2}).agent.model_dump()["attempt"] == 2
    for wrong in (dict(body, agent={"sigma": .5}), dict(body, agent={"noise": "yes"}),
                  dict(body, controller_id="spacemouse"), dict(body, control_mode="policy", agent={})):
        with pytest.raises(ValidationError):
            CreateBranchRequest(**wrong)
    # The defaults the API shows are the ones the session uses.
    assert CreateBranchRequest(**body, agent={}).agent.model_dump() == AgentSettings().public()

    trajectory = tmp_path / "trajectory.npz"
    _write_minimal_trajectory(trajectory)
    run = dict(id="root", kind="original", status="COMPLETED", branchable=True, output_dir=str(tmp_path),
               trajectory=str(trajectory), action_count=1, max_steps=5, task_id="task", policy_id="base",
               root_session_id="root")
    manager = object.__new__(SimulationManager)
    manager.get_public, manager.eval_config = lambda _: dict(run), SimpleNamespace(seed=0)
    manager.work_queue, created = object(), []
    manager._new_record = lambda **kwargs: created.append(kwargs) or SimpleNamespace(id="next")
    manager._start_record = lambda record: {"id": record.id}
    manager.create_branch("root", 0, "agent", 8, agent={"attempt": 3})
    assert created[-1]["agent"] == AgentSettings(attempt=3) and created[-1]["control_mode"] == "agent"
    manager.create_branch("root", 0, "agent", 8)
    assert created[-1]["agent"] == AgentSettings()
    manager.create_branch("root", 0, "policy", 8)
    assert "agent" not in created[-1]
    with pytest.raises(ValueError, match="only valid for agent"):
        manager.create_branch("root", 0, "policy", 8, agent={})
    # A run reloaded after a restart has its initial state only in the trajectory.
    arrays, metadata = load_trajectory(trajectory)
    np.savez_compressed(trajectory, **arrays, metadata_json=json.dumps(
        {**metadata, "task": "task", "seed": 103, "init_state_index": 8}))
    manager.create_branch("root", 0, "agent", 8)
    assert (created[-1]["parent"]["seed"], created[-1]["parent"]["init_state_index"]) == (103, 8)
    with pytest.raises(ValueError, match="controller_id"):
        manager.create_branch("root", 0, "agent", 8, controller_id="factr")
    with pytest.raises(ValueError, match="gains"):
        manager.create_branch("root", 0, "agent", 8, translation_gain=.5)


def test_only_noisy_agent_runs_can_become_data(tmp_path):
    from backend.app.services.run_continuation import continuation_public
    from backend.app.services.training_dataset_service import TrainingDatasetService
    from test_ui_config_storage import _write_minimal_trajectory
    trajectory = tmp_path / "trajectory.npz"
    _write_minimal_trajectory(trajectory)
    np.savez(tmp_path / "trajectory_observations.npz", agentview_image=np.zeros(1))
    (tmp_path / "run.json").write_text("{}")
    digest = hashlib.sha256(trajectory.read_bytes()).hexdigest()
    run = dict(id="a", kind="branch", control_mode="agent", status="COMPLETED", output_dir=str(tmp_path),
               trajectory=str(trajectory), action_count=1, success_confirmed=True, root_session_id="root",
               agent=new_takeover(AgentSettings(), 1))
    assert TrainingDatasetService.classify(run) == ("agent", "success", True, None)
    assert continuation_public(run)["can_promote"]
    debug = dict(run, agent=new_takeover(AgentSettings(noise=False), 1))
    source, _, eligible, reason = TrainingDatasetService.classify(debug)
    assert source == "agent" and not eligible and "未加噪声" in reason
    assert not continuation_public(debug)["can_promote"]
    assert TrainingDatasetService.classify(dict(run, agent=None))[2] is False
    assert TrainingDatasetService.classify(dict(run, control_mode="manual", agent=None))[0] == "manual"
    assert hashlib.sha256(trajectory.read_bytes()).hexdigest() == digest
