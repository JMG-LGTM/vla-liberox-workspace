import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  selectMainVideoArtifact,
  stepToVideoTime,
  videoTimeToStep,
} from "../features/simulation-view/controls";
import { api, ApiError } from "../api/client";
import { sessionWebSocket } from "../api/websocket";
import { ACTIVE, TERMINAL, type Bootstrap, type ControllerId, type ControllerStatus, type ControlFrame, type Draft, type FrameState, type PolicyBranchDraft, type PolicyCameraId, type PolicyScope, type Session, type TaskInfo } from "../features/run-control/types";
import { Info, Metric } from "../features/metrics/MetricsPanel";
import { ControllerSettings } from "../features/run-control/ControllerSettings";
import { calibrateController, setControllerGravity, CONTROLLER_LABELS, controllerConnection, getControllers } from "../features/run-control/controller";
import { RunConfigForm } from "../features/run-config/RunConfigForm";
import { RunStatus } from "../features/run-control/RunStatus";
import { SessionMonitor } from "../features/run-control/SessionMonitor";
import { runOutcome } from "../features/run-control/formatters";
import { formatComputeDevice } from "../features/run-control/formatters";
import { TaskFilter } from "../features/run-config/TaskSelector";
import { PolicyFilter } from "../features/run-config/PolicyFilter";
import { ALL_POLICY_SCOPE, filterByPolicyScope, policyOptions, recordedPolicyOptions } from "../features/run-config/policyScope";
import { ALL_TASK_SCOPE, filterByTaskScope, scopeForTask, type TaskScope } from "../features/run-config/taskHierarchy";
import { useSimulationStream } from "../features/simulation-view/useSimulationStream";

function fixed(values: number[] | null, digits = 4): string {
  return values ? values.map((value) => value.toFixed(digits)).join(", ") : "—";
}

type TaskSettings = Pick<Draft, "task_id" | "policy_id" | "max_steps" | "open_loop_steps"
  | "seed" | "init_state_index" | "stop_after_success">;

function CollectPage({ statusTarget = null }: { statusTarget?: HTMLElement | null }) {
  const [bootstrap, setBootstrap] = useState<Bootstrap | null>(null);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [policyBranchDraft, setPolicyBranchDraft] = useState<PolicyBranchDraft | null>(null);
  const [sessions, setSessions] = useState<Session[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [selectedStep, setSelectedStep] = useState(0);
  const [frameState, setFrameState] = useState<FrameState | null>(null);
  const [maxSteps, setMaxSteps] = useState(300);
  const [openLoop, setOpenLoop] = useState(8);
  const [seed, setSeed] = useState(0);
  const [initStateIndex, setInitStateIndex] = useState(0);
  const [disabledPolicyCameras, setDisabledPolicyCameras] = useState<PolicyCameraId[]>([]);
  const [stopAfterSuccess, setStopAfterSuccess] = useState(false);
  const [taskId, setTaskId] = useState("");
  const [policyId, setPolicyId] = useState("base");
  const [beforeTask15, setBeforeTask15] = useState<TaskSettings | null>(null);
  const preset = bootstrap?.task15_collection;
  const presetTasks = useMemo(() => {
    if (!bootstrap?.task15_collection) return [];
    const tasks = new Map(bootstrap.task_catalog.map((task) => [task.task_id, task]));
    return Object.keys(bootstrap.task15_collection.max_steps)
      .map((id) => tasks.get(id)).filter((task): task is TaskInfo => Boolean(task));
  }, [bootstrap]);
  const [sessionTaskFilter, setSessionTaskFilter] = useState<TaskScope>(ALL_TASK_SCOPE);
  const [sessionPolicyFilter, setSessionPolicyFilter] = useState<PolicyScope>(ALL_POLICY_SCOPE);
  const [translationGain, setTranslationGain] = useState(0.5);
  const [rotationGain, setRotationGain] = useState(0.25);
  const [controlFrame, setControlFrame] = useState<ControlFrame>("world");
  const [controller, setController] = useState<ControllerStatus | null>(null);
  const [controllers, setControllers] = useState<ControllerStatus[]>([]);
  const [controllerId, setControllerId] = useState<ControllerId>("spacemouse");
  const [controllerBusy, setControllerBusy] = useState(false);
  const [deleteTarget, setDeleteTarget] = useState<Session | null>(null);
  const [deleteReferences, setDeleteReferences] = useState<Array<{ id: string; name: string }>>([]);
  const [error, setError] = useState("");
  const [warning, setWarning] = useState("");
  const reportFailure = (reason: unknown) => {
    if (reason instanceof ApiError && typeof reason.detail === "object" && reason.detail
        && "severity" in reason.detail && reason.detail.severity === "warning") {
      setWarning(reason.message); setError("");
    } else setError(String(reason));
  };
  const [busy, setBusy] = useState(false);
  const websocket = useRef<WebSocket | null>(null);
  const trajectoryVideo = useRef<HTMLVideoElement | null>(null);
  const latestFrameSelection = useRef({ id: selectedId, step: selectedStep });
  latestFrameSelection.current = { id: selectedId, step: selectedStep };
  const gainRef = useRef({ translationGain, rotationGain });
  const controllerGains = useRef<Record<ControllerId, { translationGain: number; rotationGain: number }>>({
    spacemouse: { translationGain: 0.5, rotationGain: 0.25 },
    factr: { translationGain: 0.25, rotationGain: 0.25 },
  });

  const selected = useMemo(
    () => sessions.find((session) => session.id === selectedId) ?? null,
    [sessions, selectedId],
  );
  const visibleSessions = useMemo(
    () => filterByPolicyScope(filterByTaskScope(sessions, bootstrap?.task_catalog ?? [], sessionTaskFilter), sessionPolicyFilter),
    [sessions, bootstrap, sessionTaskFilter, sessionPolicyFilter],
  );
  const active = sessions.find((session) => ACTIVE.has(session.status)) ?? null;
  const manualSessionActive = Boolean(
    selected?.control_mode === "manual" && ACTIVE.has(selected.status) && !selected.legacy,
  );
  const liveStreamUrl = useSimulationStream(selected && ACTIVE.has(selected.status) ? selected.id : null);
  const timelineReady = Boolean(selected && TERMINAL.has(selected.status) && selected.state_count);
  const mainVideoName = useMemo(
    () => selected && timelineReady ? selectMainVideoArtifact(selected.artifacts) : null,
    [selected, timelineReady],
  );

  const syncVideoToStep = useCallback((step: number) => {
    if (!selected?.action_count || !bootstrap?.config.video_fps || !trajectoryVideo.current) return;
    const target = stepToVideoTime(
      step,
      selected.action_count,
      bootstrap.config.video_fps,
    );
    if (Math.abs(trajectoryVideo.current.currentTime - target)
        > 0.5 / bootstrap.config.video_fps) {
      trajectoryVideo.current.currentTime = target;
    }
  }, [bootstrap?.config.video_fps, selected?.action_count]);

  useEffect(() => {
    api<{ discarded: boolean }>("/api/draft", { method: "DELETE" })
      .catch(() => ({ discarded: false }))
      .then(() => Promise.all([
        api<Bootstrap>("/api/bootstrap"),
        api<Session[]>("/api/sessions"),
        getControllers(),
      ]))
      .then(([boot, history, catalog]) => {
        setBootstrap(boot);
        setControlFrame(boot.config.manual.control_frame ?? "world");
        setSessions(history);
        setMaxSteps(boot.config.max_steps);
        setOpenLoop(boot.policy_catalog.find((item) => item.policy_id === "base")?.inference?.open_loop_steps ?? boot.config.open_loop_steps);
        setSeed(boot.config.seed);
        setInitStateIndex(boot.task.init_state_index_min);
        setDisabledPolicyCameras(boot.config.disabled_policy_cameras);
        setTaskId(boot.task.task_id);
        setPolicyId("base");
        controllerGains.current.spacemouse = {
          translationGain: boot.config.manual.translation_gain,
          rotationGain: boot.config.manual.rotation_gain,
        };
        // Seed each device once from its configured defaults. Later polling
        // must not overwrite the user's slider values or per-device choices.
        const factrStatus = catalog.controllers.find((item) => item.controller_id === "factr");
        controllerGains.current.factr = {
          translationGain: factrStatus?.translation_gain ?? 0.25,
          rotationGain: factrStatus?.rotation_gain ?? 0.25,
        };
        setControllers(catalog.controllers);
        const runningManual = history.find((session) => session.control_mode === "manual"
          && ACTIVE.has(session.status) && !session.legacy);
        const initialId = runningManual
          ? runningManual.manual_source === "factr" ? "factr" : "spacemouse"
          : catalog.controllers.find((item) => item.connected && item.state !== "ERROR")?.controller_id ?? "spacemouse";
        const defaults = controllerGains.current[initialId];
        // Restore a live takeover once on page load. Historical recordings and
        // later branch responses must never reset the operator's preferences.
        const gains = {
          translationGain: runningManual?.manual_translation_gain ?? defaults.translationGain,
          rotationGain: runningManual?.manual_rotation_gain ?? defaults.rotationGain,
        };
        controllerGains.current[initialId] = gains;
        gainRef.current = gains;
        setControllerId(initialId);
        setController(catalog.controllers.find((item) => item.controller_id === initialId) ?? null);
        setTranslationGain(gains.translationGain);
        setRotationGain(gains.rotationGain);
        const initialSession = runningManual ?? history[0];
        if (initialSession) setSelectedId(initialSession.id);
      })
      .catch((reason) => setError(String(reason)));
  }, []);

  useEffect(() => {
    if (!draft || draft.preview_status === "READY" || draft.preview_status === "ERROR") return;
    let cancelled = false;
    const timer = window.setInterval(() => {
      api<Draft | null>("/api/draft")
        .then((value) => {
          // A preview may finish after a task switch or while a number is being edited.
          if (!cancelled && (!value || value.preview_revision >= draft.preview_revision)) setDraft(value);
        })
        .catch((reason) => { if (!cancelled) setError(String(reason)); });
    }, 250);
    return () => { cancelled = true; window.clearInterval(timer); };
  }, [draft?.id, draft?.preview_revision, draft?.preview_status]);

  useEffect(() => {
    if (selected?.control_mode !== "manual") return;
    if (selected.manual_source === "spacemouse") {
      setControlFrame(selected.manual_requested_control_frame ?? selected.manual_control_frame ?? "world");
    }
  }, [selected?.id]);

  useEffect(() => {
    // Reloading or browsing history must not change a running branch's device.
    const id = active?.manual_source;
    if (id !== "factr" && id !== "spacemouse") return;
    setControllerId(id);
  }, [active?.id, active?.manual_source]);

  useEffect(() => {
    let current = true;
    const timer = window.setInterval(() => {
      api<Session[]>("/api/sessions")
        .then((history) => {
          if (!current) return;
          setSessions(history);
          const visible = filterByPolicyScope(filterByTaskScope(history, bootstrap?.task_catalog ?? [], sessionTaskFilter), sessionPolicyFilter);
          if (!visible.some((item) => item.id === selectedId)) {
            setSelectedId(visible[0]?.id ?? ""); setSelectedStep(0); setFrameState(null);
          }
        })
        .catch((reason) => { if (current) setError(String(reason)); });
    }, 1000);
    return () => { current = false; window.clearInterval(timer); };
  }, [selectedId, sessionTaskFilter, sessionPolicyFilter, bootstrap]);

  useEffect(() => {
    let cancelled = false;
    const interval = controller?.state === "ARMED"
      ? 500
      : controller?.state === "CALIBRATING" ? 250 : 1000;
    const refresh = () => getControllers()
      .then(({controllers: values}) => {
        if (!cancelled) {
          setControllers(values);
          setController(values.find((item) => item.controller_id === controllerId) ?? null);
        }
      })
      .catch((reason) => { if (!cancelled) setError(String(reason)); });
    void refresh();
    const timer = window.setInterval(refresh, interval);
    return () => { cancelled = true; window.clearInterval(timer); };
  }, [controllerId, controller?.state]);

  useEffect(() => {
    if (!selectedId) return;
    websocket.current?.close();
    const socket = sessionWebSocket(selectedId);
    websocket.current = socket;
    socket.onopen = () => {
      if (
        selected?.control_mode === "manual"
        && !selected.legacy
        && ACTIVE.has(selected.status)
      ) {
        const gains = gainRef.current;
        socket.send(JSON.stringify({
          type: "manual_settings",
          translation_gain: gains.translationGain,
          rotation_gain: gains.rotationGain,
        }));
      }
    };
    socket.onmessage = (event) => {
      const message = JSON.parse(event.data);
      if (message.type === "session") {
        const session = message.session as Session;
        setSessions((current) => {
          const existing = current.some((value) => value.id === session.id);
          return existing
            ? current.map((value) => (value.id === session.id ? session : value))
            : [session, ...current];
        });
      } else if (message.type === "error") setError(message.detail);
    };
    socket.onerror = () => setError("会话 WebSocket 连接失败");
    return () => socket.close();
  }, [selectedId]);

  useEffect(() => {
    if (!selected || !TERMINAL.has(selected.status) || selected.state_count < 1) {
      setFrameState(null);
      return;
    }
    const safeStep = Math.min(selectedStep, selected.state_count - 1);
    if (safeStep !== selectedStep) setSelectedStep(safeStep);
    let cancelled = false;
    api<FrameState>("/api/sessions/" + selected.id + "/frames/" + safeStep + "/state")
      .then((value) => { if (!cancelled) setFrameState(value); })
      .catch((reason) => setError(String(reason)));
    return () => { cancelled = true; };
  }, [selected?.id, selected?.status, selected?.state_count, selectedStep]);

  useEffect(() => {
    // During an original rollout or branch, the disabled timeline must follow
    // the newest recorded state. Keeping it fixed at resume_step while its max
    // grows makes the thumb appear to move backwards.
    if (selected && ACTIVE.has(selected.status)) {
      setSelectedStep(selected.current_step);
    }
  }, [selected?.id, selected?.status, selected?.current_step]);

  useEffect(() => {
    gainRef.current = { translationGain, rotationGain };
  }, [translationGain, rotationGain]);

  useEffect(() => {
    if (!manualSessionActive) return;
    const socket = websocket.current;
    if (socket?.readyState !== WebSocket.OPEN) return;
    socket.send(JSON.stringify({
      type: "manual_settings",
      translation_gain: translationGain,
      rotation_gain: rotationGain,
    }));
  }, [manualSessionActive, translationGain, rotationGain]);

  const taskSettings: TaskSettings = {
    task_id: taskId, policy_id: policyId, max_steps: maxSteps, open_loop_steps: openLoop,
    seed, init_state_index: initStateIndex, stop_after_success: stopAfterSuccess,
  };
  const draftSettings = { ...taskSettings, disabled_policy_cameras: disabledPolicyCameras };

  const createDraft = async () => {
    setBusy(true);
    setError("");
    try {
      const value = await api<Draft>("/api/draft", {
        method: "POST",
        body: JSON.stringify(draftSettings),
      });
      setDraft(value);
    } catch (reason) {
      setError(String(reason));
    } finally { setBusy(false); }
  };

  const updateDraft = async (patch: Partial<typeof draftSettings>) => {
    if (!draft) return;
    setError("");
    try {
      const value = await api<Draft>("/api/draft", {
        method: "PATCH",
        body: JSON.stringify(patch),
      });
      setDraft((current) => current?.id === value.id && current.preview_revision <= value.preview_revision ? value : current);
      return value;
    } catch (reason) { setError(String(reason)); }
  };

  const changeTask = async (id: string, usePreset = Boolean(beforeTask15)) => {
    let patch: Partial<TaskSettings> = { task_id: id, init_state_index: 0 };
    if (usePreset && preset) {
      const available = presetTasks.filter((task) => task.available !== false);
      const task = available.find((item) => item.task_id === id) ?? available[0];
      if (!task) { setError("没有可用的 Task15 任务"); return; }
      if (!bootstrap?.policy_catalog.some((item) => item.policy_id === preset.policy_id)) {
        setError("找不到 Task15 采集策略 " + preset.policy_id);
        return;
      }
      const [firstSeed, lastSeed] = preset.seed_range;
      // Send the policy and execution length together so the model default cannot replace the preset.
      patch = {
        task_id: task.task_id, policy_id: preset.policy_id, max_steps: preset.max_steps[task.task_id],
        open_loop_steps: preset.open_loop_steps, stop_after_success: preset.stop_after_success,
        seed: seed >= firstSeed && seed <= lastSeed ? seed : firstSeed,
        init_state_index: preset.init_state_range[0],
      };
    } else if (beforeTask15) {
      patch = beforeTask15;
    }
    setBusy(true);
    try {
      const value = await updateDraft(patch);
      if (!value) return;
      setBeforeTask15(usePreset ? beforeTask15 ?? taskSettings : null);
      setTaskId(value.task_id);
      setPolicyId(value.policy_id);
      setMaxSteps(value.max_steps);
      setOpenLoop(value.open_loop_steps);
      setSeed(value.seed);
      setInitStateIndex(value.init_state_index);
      setStopAfterSuccess(value.stop_after_success ?? false);
    } finally { setBusy(false); }
  };

  const changePolicy = (value: string) => {
    if (value === policyId) return;
    setPolicyId(value);
    if (beforeTask15 && preset?.policy_id === value) {
      setOpenLoop(preset.open_loop_steps);
      void updateDraft({ policy_id: value, open_loop_steps: preset.open_loop_steps });
      return;
    }
    const inference = bootstrap?.policy_catalog.find((item) => item.policy_id === value)?.inference;
    if (inference) setOpenLoop(inference.open_loop_steps);
    void updateDraft({ policy_id: value });
  };

  const cancelDraft = async () => {
    setBusy(true);
    setError("");
    try {
      await api<{ discarded: boolean }>("/api/draft", { method: "DELETE" });
      setDraft(null);
    } catch (reason) { setError(String(reason)); }
    finally { setBusy(false); }
  };

  const startDraft = async () => {
    if (!draft) return;
    setBusy(true);
    setError("");
    try {
      const synchronized = await api<Draft>("/api/draft", {
        method: "PATCH",
        body: JSON.stringify(draftSettings),
      });
      setDraft(synchronized);
      if (synchronized.preview_status === "ERROR") return;
      const session = await api<Session>("/api/draft/start", { method: "POST" });
      setDraft(null);
      setSessions((current) => [session, ...current]);
      setSessionTaskFilter(session.task_id ? scopeForTask(bootstrap?.task_catalog ?? [], session.task_id) : ALL_TASK_SCOPE);
      setSessionPolicyFilter(ALL_POLICY_SCOPE);
      setSelectedId(session.id);
      setSelectedStep(0);
    } catch (reason) { reportFailure(reason); }
    finally { setBusy(false); }
  };

  const stop = async () => {
    if (!active) return;
    setError("");
    try {
      const session = await api<Session>("/api/sessions/" + active.id + "/stop", { method: "POST" });
      setSessions((current) => current.map((value) => value.id === session.id ? session : value));
    } catch (reason) { setError(String(reason)); }
  };

  const configurePolicyBranch = async (controlMode: "policy" | "manual") => {
    if (!selected) return;
    setError("");
    trajectoryVideo.current?.pause();
    setBusy(true);
    try {
      await api<FrameState>("/api/sessions/" + selected.id + "/frames/" + selectedStep + "/state");
      if (latestFrameSelection.current.id !== selected.id
          || latestFrameSelection.current.step !== selectedStep) return;
      setPolicyBranchDraft({
        parent_session_id: selected.id,
        control_mode: controlMode,
        task_prompt: selected.task ?? "该历史轨迹没有任务提示词",
        source_episode: "episode_000 · " + selected.id,
        resume_step: selectedStep,
        target_steps: selected.max_steps,
        open_loop_steps: selected.open_loop_steps,
        policy_id: selected.policy_id,
        policy_label: selected.policy_label ?? selected.policy_id,
      });
    } catch (reason) { reportFailure(reason); }
    finally { setBusy(false); }
  };

  const branch = async () => {
    if (!selected || !policyBranchDraft) return;
    const controlMode = policyBranchDraft.control_mode ?? "policy";
    const parentSessionId = policyBranchDraft
      ? policyBranchDraft.parent_session_id
      : selected.id;
    setBusy(true);
    setError("");
    try {
      const session = await api<Session>("/api/sessions/" + parentSessionId + "/branches", {
        method: "POST",
        body: JSON.stringify({
          resume_step: policyBranchDraft
            ? policyBranchDraft.resume_step
            : selectedStep,
          control_mode: controlMode,
          max_steps: policyBranchDraft.target_steps,
          open_loop_steps: policyBranchDraft
            ? policyBranchDraft.open_loop_steps
            : openLoop,
          ...(controlMode === "manual" ? {
            controller_id: controllerId,
            translation_gain: translationGain,
            rotation_gain: rotationGain,
            ...(controllerId === "spacemouse" ? {control_frame: controlFrame} : {}),
          } : {}),
        }),
      });
      setSessions((current) => [session, ...current]);
      setPolicyBranchDraft(null);
      setSelectedId(session.id);
      setSelectedStep(session.current_step);
    } catch (reason) {
      reportFailure(reason);
    } finally { setBusy(false); }
  };

  const promote = async () => {
    if (!selected?.can_promote) return;
    setBusy(true); setError("");
    try {
      const session = await api<Session>("/api/sessions/" + selected.id + "/promote", {method: "POST"});
      setSessions((current) => current.map((item) => item.id === session.id ? session : item));
    } catch (reason) { reportFailure(reason); }
    finally { setBusy(false); }
  };

  const selectControlFrame = (frame: ControlFrame) => {
    if (manualSessionActive && controllerId === "spacemouse") {
      const socket = websocket.current;
      if (socket?.readyState !== WebSocket.OPEN) {
        setError("控制连接尚未就绪，请稍后切换坐标。");
        return;
      }
      socket.send(JSON.stringify({type: "manual_settings", translation_gain: translationGain,
        rotation_gain: rotationGain, control_frame: frame}));
    }
    setControlFrame(frame);
  };

  const calibrate = async () => {
    setError("");
    setControllerBusy(true);
    try {
      setController(await calibrateController(controllerId));
    } catch (reason) { setError(String(reason)); }
    finally { setControllerBusy(false); }
  };

  const toggleGravity = async (enabled: boolean) => {
    setError("");
    setControllerBusy(true);
    try { setController(await setControllerGravity(enabled)); }
    catch (reason) { setError(String(reason)); }
    finally { setControllerBusy(false); }
  };

  const selectController = (id: ControllerId) => {
    if (active || controllerBusy || controller?.state === "CALIBRATING" || controller?.gravity_enabled) return;
    controllerGains.current[controllerId] = { translationGain, rotationGain };
    setControllerId(id);
    setController(null);
    setTranslationGain(controllerGains.current[id].translationGain);
    setRotationGain(controllerGains.current[id].rotationGain);
  };

  const removeSession = async (force = false) => {
    if (!deleteTarget) return;
    setBusy(true);
    setError("");
    try {
      await api<{ deleted: string }>("/api/sessions/" + deleteTarget.id, {
        method: "DELETE",
        body: JSON.stringify({ confirm_session_id: deleteTarget.id, force }),
      });
      const remaining = sessions.filter((item) => item.id !== deleteTarget.id);
      setSessions(remaining);
      if (selectedId === deleteTarget.id) {
        setSelectedId(filterByPolicyScope(filterByTaskScope(remaining, bootstrap?.task_catalog ?? [], sessionTaskFilter), sessionPolicyFilter)[0]?.id ?? "");
        setSelectedStep(0);
      }
      setDeleteTarget(null);
      setDeleteReferences([]);
    } catch (reason) {
      if (reason instanceof ApiError && reason.status === 409 && typeof reason.detail === "object" && reason.detail && "code" in reason.detail && (reason.detail as { code: string }).code === "RUN_REFERENCED") {
        setDeleteReferences(((reason.detail as { datasets?: Array<{ id: string; name: string }> }).datasets ?? []));
      } else setError(String(reason));
    }
    finally { setBusy(false); }
  };

  const changeSessionTaskFilter = (value: TaskScope) => {
    setSessionTaskFilter(value);
    setPolicyBranchDraft(null);
    const next = filterByPolicyScope(filterByTaskScope(sessions, bootstrap?.task_catalog ?? [], value), sessionPolicyFilter)[0] ?? null;
    setSelectedId(next?.id ?? "");
    setSelectedStep(0); setFrameState(null);
  };

  const changeSessionPolicyFilter = (value: PolicyScope) => {
    setSessionPolicyFilter(value); setPolicyBranchDraft(null);
    const next = filterByPolicyScope(filterByTaskScope(sessions, bootstrap?.task_catalog ?? [], sessionTaskFilter), value)[0];
    setSelectedId(next?.id ?? ""); setSelectedStep(0); setFrameState(null);
  };

  if (!bootstrap) return <div className="loading">正在初始化 LIBERO-X 控制台…</div>;
  const selectedTask: TaskInfo | null = selected ? {
    task_id: selected.task_id ?? "",
    level: selected.level ?? "未知",
    task_name: selected.task_name ?? "未知任务",
    prompt: selected.task ?? "该历史轨迹没有任务提示词",
    init_state_count: 1,
    init_state_index_min: 0,
    init_state_index_max: 0,
  } : null;
  const displayTask = draft?.task ?? selectedTask ?? bootstrap.task;
  const displayPolicy = draft
    ? bootstrap.policy_catalog.find((policy) => policy.policy_id === draft.policy_id)
    : selected
      ? undefined
      : bootstrap.policy_catalog.find((policy) => policy.policy_id === "base");
  const displaySeed = draft?.seed ?? selected?.seed ?? bootstrap.config.seed;
  const displayedModel = bootstrap.policy_catalog.find((item) => item.policy_id === (draft?.policy_id ?? selected?.policy_id ?? policyId));
  const predictedSteps = displayedModel?.io?.native_action_horizon ?? bootstrap.model.action_schema.predicted_chunk_size;
  const displayInitStateIndex = draft?.init_state_index ?? selected?.init_state_index ?? 0;
  const displayDisabledCameras = draft?.disabled_policy_cameras
    ?? selected?.disabled_policy_cameras
    ?? bootstrap.config.disabled_policy_cameras;
  const policyCameraSummary = displayDisabledCameras.length
    ? `关闭 ${displayDisabledCameras.join(", ")}`
    : "双摄像头启用";
  const progress = selected
    ? Math.min(100, (selected.current_step / Math.max(1, selected.max_steps)) * 100)
    : 0;
  const videoArtifactUrl = selected && mainVideoName
    ? "/api/sessions/" + selected.id + "/artifacts/" + encodeURIComponent(mainVideoName)
    : null;
  const livePreview = Boolean(draft || (selected && ACTIVE.has(selected.status)));
  const viewerAspectRatio = livePreview
    ? bootstrap.config.preview.stream_width + " / " + bootstrap.config.preview.stream_height
    : bootstrap.config.preview.width + " / " + bootstrap.config.preview.height;
  const controllerReady = controller?.state === "READY" && !controller.stale && (controllerId !== "factr" || controller.gravity_enabled);
  const controllerLabel = CONTROLLER_LABELS[controllerId];
  const connection = controllerConnection(controllers.map((item) =>
    controller && item.controller_id === controller.controller_id ? controller : item));
  const systemStatus = active ? active.status + " · " + active.id : "IDLE · 可开始";
  const statusControls = <div className="state-pills">
    <div className={"system-state controller-state " + connection.level} aria-label="控制器连接状态">
      <span className="pulse" />{connection.text}
    </div>
    <div className={"system-state " + (active ? "running" : "")} aria-label="系统状态" title={systemStatus}>
      <span className="pulse" />{systemStatus}
    </div>
    {(controller?.state === "UNCALIBRATED" || controller?.state === "ERROR") && <button
      className="calibrate-shortcut"
      disabled={Boolean(active) || (!controller.connected && controller.state !== "ERROR") || controllerBusy}
      onClick={() => void calibrate()}
    >校准</button>}
  </div>;

  return (
    <section className="collect-page">
      {statusTarget ? createPortal(statusControls, statusTarget) : statusControls}

      {error && <div className="error-banner"><span>{error}</span><button onClick={() => setError("")}>关闭</button></div>}
      {warning && <div className="warning-banner" role="alert"><strong>WARN</strong><span>{warning}</span><button onClick={() => setWarning("")}>关闭</button></div>}

      <section className="metadata-grid">
        <Info label="策略模型" value={displayPolicy?.label ?? selected?.policy_label ?? bootstrap.model.policy_label} note={selected && !draft ? (selected.policy_base_checkpoint ?? "历史记录未保存模型路径") : (displayPolicy?.base_checkpoint ?? bootstrap.model.checkpoint)} />
        <Info label="任务难度" value={displayTask.level} />
        <Info label="任务提示词" value={displayTask.prompt} />
        <Info label="计算设备" value={formatComputeDevice(bootstrap.model.gpu)} />
        <Info label="控制与预测" value={bootstrap.config.control_hz + " Hz / " + predictedSteps + " 步预测"} note={`seed ${displaySeed} · init ${displayInitStateIndex} · ${policyCameraSummary}`} />
      </section>

      <section className="workspace">
        <aside className="panel session-panel">
          <div className="panel-title"><h2>会话</h2><span>{visibleSessions.length}/{sessions.length}</span></div>
          <div className="session-panel-body">
            <RunConfigForm
              draft={draft} branchDraft={policyBranchDraft}
              tasks={beforeTask15 ? presetTasks : bootstrap.task_catalog} policies={bootstrap.policy_catalog}
              task15={preset && { preset, enabled: Boolean(beforeTask15), onChange: (enabled) => void changeTask(taskId, enabled) }}
              active={Boolean(active)} busy={busy} taskId={taskId} policyId={policyId}
              maxSteps={maxSteps} openLoop={openLoop} seed={seed} initStateIndex={initStateIndex}
              disabledPolicyCameras={disabledPolicyCameras} stopAfterSuccess={stopAfterSuccess}
              onStopAfterSuccess={(value) => { setStopAfterSuccess(value); void updateDraft({ stop_after_success: value }); }}
              onCreate={createDraft} onStart={startDraft} onCancel={cancelDraft} onStop={stop}
              onTask={changeTask} onPolicy={changePolicy}
              onMaxSteps={(value, commit) => { setMaxSteps(value); if (commit) void updateDraft({ max_steps: value }); }}
              onOpenLoop={(value, commit) => { setOpenLoop(value); if (commit) void updateDraft({ open_loop_steps: value }); }}
              onSeed={(value, commit) => { setSeed(value); if (commit) void updateDraft({ seed: value }); }}
              onInitStateIndex={(value, commit) => { setInitStateIndex(value); if (commit) void updateDraft({ init_state_index: value }); }}
              onPolicyCamera={(camera, enabled) => {
                const next = enabled ? disabledPolicyCameras.filter((value) => value !== camera) : [...disabledPolicyCameras, camera];
                setDisabledPolicyCameras(next);
                void updateDraft({ disabled_policy_cameras: next });
              }}
              onBranchSteps={(value) => setPolicyBranchDraft((current) => current ? { ...current, target_steps: value } : current)}
              onBranchOpenLoop={(value) => setPolicyBranchDraft((current) => current ? { ...current, open_loop_steps: value } : current)}
              onStartBranch={() => void branch()} onCancelBranch={() => setPolicyBranchDraft(null)} />
            <div className="session-filter">
              <p className="task-filter-heading">数据检索</p>
              <PolicyFilter options={policyOptions(bootstrap.policy_catalog, recordedPolicyOptions(sessions))}
                value={sessionPolicyFilter} onChange={changeSessionPolicyFilter}
                disabled={Boolean(active) || Boolean(policyBranchDraft)} labelPrefix="检索" />
              <TaskFilter tasks={bootstrap.task_catalog} value={sessionTaskFilter} disabled={Boolean(active) || Boolean(policyBranchDraft)} onChange={changeSessionTaskFilter} labelPrefix="检索" />
            </div>
            <div className="session-list">
              {visibleSessions.map((session) => (
                <div key={session.id} className={"session-entry " + (selectedId === session.id ? "selected" : "")}>
                  <button className="session-item" onClick={() => { setPolicyBranchDraft(null); setSelectedId(session.id); setSelectedStep(0); }}>
                    <RunStatus run={session} />
                  </button>
                  {session.managed && <button
                    className="delete-icon"
                    title="永久删除此 UI 会话"
                    aria-label={"删除会话 " + session.id}
                    disabled={Boolean(active) || Boolean(policyBranchDraft) || controller?.state === "CALIBRATING" || busy}
                    onClick={() => setDeleteTarget(session)}
                  >🗑</button>}
                </div>
              ))}
              {!visibleSessions.length && <p className="session-empty">当前任务暂无可预览数据。</p>}
            </div>
          </div>
        </aside>

        <section className="main-column">
          <div className={"viewer-monitor-layout " + (!draft && selected ? "has-monitor" : "") }>
            <div className="panel viewer-panel">
            <div className="panel-title"><h2>{draft ? "仿真草稿 · 四视角初始状态" : timelineReady ? "主视角录像 · 帧 " + selectedStep : "四视角实时预览"}</h2>{draft ? <span>{draft.id}</span> : selected && <span>{selected.id}</span>}</div>
            <div className={"viewer " + (livePreview ? "multi-camera" : "")} style={{ aspectRatio: viewerAspectRatio }}>
              {draft ? (
                !draft.preview_available ? <div className="viewer-empty">正在加载初始状态预览…</div> : <img
                  key={draft.preview_revision + "-" + draft.preview_status}
                  src={"/api/draft/preview.jpg?revision=" + draft.preview_revision + "&status=" + draft.preview_status}
                  alt="草稿初始状态四视角"
                />
              ) : selected && ACTIVE.has(selected.status) ? (
                <img src={liveStreamUrl ?? undefined} alt="主视角、腕部、左侧和右侧实时画面" />
              ) : timelineReady && selected && videoArtifactUrl ? (
                <video
                  key={selected.id + "-" + mainVideoName}
                  ref={trajectoryVideo}
                  src={videoArtifactUrl}
                  controls={!busy && !policyBranchDraft}
                  playsInline
                  preload="metadata"
                  onLoadedMetadata={() => syncVideoToStep(selectedStep)}
                  onTimeUpdate={(event) => { if (!busy && !policyBranchDraft) setSelectedStep(videoTimeToStep(
                    event.currentTarget.currentTime,
                    selected.state_count,
                    bootstrap.config.video_fps,
                  )); }}
                  onSeeked={(event) => { if (!busy && !policyBranchDraft) setSelectedStep(videoTimeToStep(
                    event.currentTarget.currentTime,
                    selected.state_count,
                    bootstrap.config.video_fps,
                  )); }}
                />
              ) : timelineReady && selected ? (
                <div className="viewer-empty">该历史轨迹没有可播放的主视角视频</div>
              ) : <div className="viewer-empty">选择会话或开始一次仿真</div>}
              {draft && <div className="viewer-overlay"><span>{draft.preview_status}</span><span>{draft.task.level}</span><span>初始状态 {draft.init_state_index}</span></div>}
              {draft && draft.preview_status !== "READY" && <div className="preparation-overlay"><span>{draft.preview_status === "PREPARING" ? "加载场景" : draft.preview_status === "RENDERING" ? "准备预览" : "预览失败：" + draft.error}</span></div>}
              {!draft && selected && <div className="viewer-overlay"><span>{selected.status}</span><span>{selected.current_step}/{selected.max_steps}</span><span>{selected.simulated_duration_seconds.toFixed(2)} s</span></div>}
              {!draft && selected && ACTIVE.has(selected.status) && selected.preparation_message && <div className="preparation-overlay">
                {selected.countdown_remaining !== null && <strong>{selected.countdown_remaining}</strong>}
                <span>{selected.preparation_message}</span>
              </div>}
            </div>
            {!draft && selected && <>
              <div className="progress-track" key={selected.id}><div style={{ width: progress + "%" }} /></div>
              <div className="metric-row">
                <Metric label="控制步" value={String(selected.current_step)} />
                <Metric label="实测频率" value={selected.measured_control_hz ? selected.measured_control_hz.toFixed(2) + " Hz" : "—"} />
                <Metric label="推理次数" value={String(selected.policy_queries)} />
                <Metric label="成功" value={runOutcome(selected).confirmed ? "是" : selected.success ? "未确认" : "否"} />
              </div>
            </>}
            </div>
            {!draft && <SessionMonitor session={selected} />}
          </div>

          {!draft && selected && <div className="panel timeline-panel">
            <div className="panel-title"><h2>回溯与分支</h2><span>{timelineReady ? "0 — " + (selected.state_count - 1) : "结束后启用"}</span></div>
            <input className="timeline" type="range" min={0} max={Math.max(0, selected.state_count - 1)} value={selectedStep} disabled={!timelineReady || busy || Boolean(policyBranchDraft)} onChange={(event) => {
              const step = Number(event.target.value);
              setSelectedStep(step);
              syncVideoToStep(step);
            }} />
            <div className="frame-grid">
              <Metric label="仿真时间" value={frameState ? frameState.time_seconds.toFixed(3) + " s" : "—"} />
              <Metric label="EEF 位置 [m]" value={fixed(frameState?.eef_position_m ?? null)} />
              <Metric label="EEF 轴角 [rad]" value={fixed(frameState?.eef_axis_angle_rad ?? null)} />
              <Metric label="夹爪 qpos" value={fixed(frameState?.gripper_qpos ?? null)} />
              <Metric label="raw action [-]" value={fixed(frameState?.raw_action ?? null, 3)} />
              <Metric label="环境 action [-]" value={fixed(frameState?.env_action ?? null, 3)} />
            </div>
            <div className="button-row branch-buttons">
              <button className="primary" disabled={!selected.branchable || Boolean(active) || busy || Boolean(policyBranchDraft) || selectedStep >= selected.state_count} onClick={() => void configurePolicyBranch("policy")}>{policyBranchDraft ? "正在配置续跑" : "从此帧重新推理"}</button>
              <button
                disabled={!selected.branchable || Boolean(active) || busy || controllerBusy || Boolean(policyBranchDraft) || selectedStep >= selected.state_count || !controllerReady}
                title={controllerReady ? `从所选帧开始 ${controllerLabel} 接管` : `请先连接并校准 ${controllerLabel}${controllerId === "factr" ? "，并开启重力补偿" : ""}`}
                onClick={() => void configurePolicyBranch("manual")}
              >{controllerLabel} 接管</button>
              {selected.can_promote && <button disabled={Boolean(active) || busy || Boolean(policyBranchDraft)} onClick={() => void promote()}>设为主线</button>}
            </div>
            {!selected.branchable && <p className="hint">{selected.can_promote ? "设为主线后可继续操作。" : "此记录暂不可续跑。"}</p>}
          </div>}


          <ControllerSettings
            controllerId={controllerId} controller={controller}
            active={Boolean(active)} manualActive={manualSessionActive}
            busy={controllerBusy || busy} translationGain={translationGain} rotationGain={rotationGain}
            onSelect={selectController} onCalibrate={() => void calibrate()}
            onGravity={(enabled) => void toggleGravity(enabled)}
            onTranslationGain={setTranslationGain} onRotationGain={setRotationGain}
            controlFrame={controlFrame} onControlFrame={selectControlFrame}
          />

          {!draft && selected && Object.keys(selected.artifacts).length > 0 && <div className="panel artifacts-panel">
            <div className="panel-title"><h2>结果文件</h2><span>{Object.keys(selected.artifacts).length}</span></div>
            <div className="artifact-list">
              {Object.keys(selected.artifacts).sort().map((name) => <a key={name} href={"/api/sessions/" + selected.id + "/artifacts/" + encodeURIComponent(name)} target="_blank" rel="noreferrer">{name}</a>)}
            </div>
          </div>}
        </section>
      </section>
      {deleteTarget && <div className="modal-backdrop" role="dialog" aria-modal="true">
        <div className="delete-dialog">
          <h2>永久删除会话？</h2>
          <p>将永久删除 <strong>{deleteTarget.id}</strong> 的整个 UI 结果目录，此操作无法恢复。已有分支已保存独立源轨迹，不会被级联删除。</p>
          {deleteReferences.length > 0 && <div className="delete-reference-warning"><strong>以下训练数据集引用此轨迹：</strong>{deleteReferences.map((item) => <span key={item.id}>{item.name} · {item.id}</span>)}<p>强制删除后它们会被标记为 BROKEN，并禁止继续标注或训练。</p></div>}
          <div className="button-row">
            <button onClick={() => { setDeleteTarget(null); setDeleteReferences([]); }}>取消</button>
            <button className="danger" disabled={busy} onClick={() => void removeSession(deleteReferences.length > 0)}>{deleteReferences.length ? "强制删除并破坏引用" : "确认永久删除"}</button>
          </div>
        </div>
      </div>}
    </section>
  );
}

export default CollectPage;
