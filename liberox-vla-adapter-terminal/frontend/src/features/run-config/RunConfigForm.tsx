import type { Draft, PolicyBranchDraft, PolicyCameraId, PolicyInfo, Task15Collection, TaskInfo } from "../run-control/types";
import { canStartDraft } from "../simulation-view/controls";
import { Button } from "../../components/ui/Button";
import { Input } from "../../components/ui/Input";
import { TaskSelector } from "./TaskSelector";
import { PolicySelector } from "./PolicySelector";

type Props = {
  draft: Draft | null; branchDraft: PolicyBranchDraft | null;
  tasks: TaskInfo[]; policies: PolicyInfo[]; active: boolean; busy: boolean;
  task15?: { preset: Task15Collection; enabled: boolean; onChange: (enabled: boolean) => void };
  taskId: string; policyId: string; maxSteps: number; openLoop: number;
  seed: number; initStateIndex: number; disabledPolicyCameras: PolicyCameraId[];
  stopAfterSuccess?: boolean; onStopAfterSuccess?: (value: boolean) => void;
  onCreate: () => void; onStart: () => void; onCancel: () => void; onStop: () => void;
  onTask: (value: string) => void; onMaxSteps: (value: number, commit: boolean) => void;
  onPolicy: (value: string) => void;
  onOpenLoop: (value: number, commit: boolean) => void;
  onSeed: (value: number, commit: boolean) => void;
  onInitStateIndex: (value: number, commit: boolean) => void;
  onPolicyCamera: (camera: PolicyCameraId, enabled: boolean) => void;
  onBranchOpenLoop: (value: number) => void;
  onBranchSteps?: (value: number) => void;
  onStartBranch: () => void; onCancelBranch: () => void;
};

export function RunConfigForm(props: Props) {
  const { task15 } = props;
  const preset = task15?.enabled ? task15.preset : undefined;
  const outsideRange = preset && (props.seed < preset.seed_range[0] || props.seed > preset.seed_range[1]
    || props.initStateIndex < preset.init_state_range[0] || props.initStateIndex > preset.init_state_range[1]);
  const policy = props.policies.find((item) => item.policy_id === (props.branchDraft?.policy_id ?? props.policyId));
  const maxOpenLoop = policy?.inference?.max_open_loop_steps;
  const manual = props.branchDraft?.control_mode === "manual";
  const invalidSteps = props.branchDraft && (!Number.isInteger(props.branchDraft.target_steps)
    || props.branchDraft.target_steps <= props.branchDraft.resume_step || props.branchDraft.target_steps > 10000);
  return <div className="new-run">
    {props.branchDraft ? <>
      <div className="branch-config-title">
        <strong>{manual ? "人工续跑配置" : "二次推理配置"}</strong>
      </div>
      <label className="locked-field">任务（继承源会话）
        <Input value={props.branchDraft.task_prompt} disabled />
      </label>
      <label className="locked-field">策略（继承源会话）
        <Input value={props.branchDraft.policy_label} disabled />
      </label>
      <label className="locked-field">源 Episode
        <Input value={props.branchDraft.source_episode} disabled />
      </label>
      <label className="locked-field">回溯帧
        <Input value={props.branchDraft.resume_step} disabled />
      </label>
      <label className="branch-step-field">目标总控制步数
        <Input type="number" min={props.branchDraft.resume_step + 1} max={10000}
          value={props.branchDraft.target_steps} disabled={props.active || props.busy}
          onChange={(event) => props.onBranchSteps?.(Number(event.target.value))} />
      </label>
      {!manual && <label className="branch-step-field">每次预测执行步数
        <Input
          type="number"
          min={1}
          max={maxOpenLoop}
          value={props.branchDraft.open_loop_steps}
          disabled={props.active || props.busy}
          onChange={(event) => props.onBranchOpenLoop(Number(event.target.value))}
        />
      </label>}
      <div className="button-row">
        <Button className="primary" disabled={props.active || props.busy || Boolean(invalidSteps)
          || (!manual && (!Number.isInteger(props.branchDraft.open_loop_steps) || props.branchDraft.open_loop_steps < 1
            || (maxOpenLoop !== undefined && props.branchDraft.open_loop_steps > maxOpenLoop)))}
          onClick={props.onStartBranch}>{manual ? "开始人工续跑" : "开始二次推理"}</Button>
        <Button disabled={props.active || props.busy} onClick={props.onCancelBranch}>取消配置</Button>
      </div>
    </> : !props.draft ? <Button className="primary create-draft" disabled={props.active || props.busy} onClick={props.onCreate}>创建仿真</Button> : <>
      {task15 && <div className="collection-preset">
        <label className="policy-camera-option">
          <input type="checkbox" checked={task15.enabled} disabled={props.active || props.busy}
            onChange={(event) => task15.onChange(event.target.checked)} />
          <span>Task15 采集预设</span>
        </label>
        {preset && <p role={outsideRange ? "alert" : undefined}>
          {outsideRange && "当前值超出采集范围。"}
          采集种子 {preset.seed_range.join("–")}，初始状态 {preset.init_state_range.join("–")}。切换任务时自动载入预设，启动前可修改。
        </p>}
      </div>}
      <TaskSelector tasks={props.tasks} value={props.taskId} disabled={props.active || props.busy} onChange={props.onTask} labelPrefix="仿真" />
      <label>策略模型<PolicySelector policies={props.policies} value={props.policyId} disabled={props.active || props.busy} onChange={props.onPolicy} /></label>
      <label>总控制步数<Input type="number" min={1} max={10000} value={props.maxSteps} disabled={props.active || props.busy} onChange={(event) => props.onMaxSteps(Number(event.target.value), false)} onBlur={() => props.onMaxSteps(props.maxSteps, true)} /></label>
      <label>每次预测执行步数<Input type="number" min={1} max={maxOpenLoop} value={props.openLoop} disabled={props.active || props.busy} onChange={(event) => props.onOpenLoop(Number(event.target.value), false)} onBlur={() => props.onOpenLoop(props.openLoop, true)} /></label>
      <label>随机种子<Input type="number" min={0} max={2147483647} step={1} value={props.seed} disabled={props.active || props.busy} onChange={(event) => props.onSeed(Number(event.target.value), false)} onBlur={() => props.onSeed(props.seed, true)} /></label>
      <label>初始状态索引<Input type="number" min={props.draft.task.init_state_index_min} max={props.draft.task.init_state_index_max} step={1} value={props.initStateIndex} disabled={props.active || props.busy} onChange={(event) => props.onInitStateIndex(Number(event.target.value), false)} onBlur={() => props.onInitStateIndex(props.initStateIndex, true)} /></label>
      <fieldset className="policy-camera-fieldset" disabled={props.active || props.busy}>
        <legend>VLA 摄像头输入</legend>
        {([
          ["agentview", "主视角"],
          ["robot0_eye_in_hand", "腕部视角"],
        ] as const).map(([camera, label]) => {
          const enabled = !props.disabledPolicyCameras.includes(camera);
          const enabledCount = 2 - props.disabledPolicyCameras.length;
          return <label className="policy-camera-option" key={camera}>
            <input
              type="checkbox"
              checked={enabled}
              disabled={props.active || props.busy || (enabled && enabledCount === 1)}
              onChange={(event) => props.onPolicyCamera(camera, event.target.checked)}
            />
            <span>{label}</span>
          </label>;
        })}
        <p>关闭后仅将该 VLA 输入槽替换为黑帧；预览和录像仍保存原图，且至少保留一个输入。</p>
      </fieldset>
      <fieldset className="policy-camera-fieldset" disabled={props.active || props.busy}>
        <legend>运行选项</legend>
        <label className="policy-camera-option">
          <input type="checkbox" checked={props.stopAfterSuccess ?? false} disabled={props.active || props.busy}
            onChange={(event) => props.onStopAfterSuccess?.(event.target.checked)} />
          <span>成功后 2 秒自动停止</span>
        </label>
        <p>首次成功后再执行 2 秒仿真时间（20 Hz 为 40 步）再保存；二次推理和人工续跑继承源会话的设置。</p>
      </fieldset>
      <div className="button-row">
        <Button className="primary" disabled={!canStartDraft(props.draft.preview_status !== "ERROR", props.active, props.busy)} onClick={props.onStart}>开始仿真</Button>
        <Button disabled={props.active || props.busy} onClick={props.onCancel}>取消草稿</Button>
      </div>
    </>}
    <Button className="danger" disabled={!props.active} onClick={props.onStop}>停止当前仿真</Button>
  </div>;
}
