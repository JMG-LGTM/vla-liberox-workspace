from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    model_validator,
)


PolicyCamera = Literal["agentview", "robot0_eye_in_hand"]


def _validate_camera_selection(cameras: list[PolicyCamera] | None) -> None:
    if cameras is None:
        return
    if len(cameras) != len(set(cameras)):
        raise ValueError("disabled_policy_cameras must not contain duplicates")
    if len(cameras) >= 2:
        raise ValueError("At least one VLA policy camera must remain enabled")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StageKeyframe(StrictModel):
    step: StrictInt = Field(gt=0)
    kind: Literal["positive", "negative"]


class StageAnnotationRequest(StrictModel):
    keyframes: list[StageKeyframe] = Field(max_length=10000)
    exponent: StrictFloat | StrictInt = Field(default=2.0, ge=1, allow_inf_nan=False)
    revision: StrictStr | None = None
    dataset_id: StrictStr | None = Field(default=None, min_length=1)
    inherit_global: StrictBool = False


class DraftRequest(StrictModel):
    task_id: str = Field(min_length=1)
    policy_id: str = Field(default="base", min_length=1)
    max_steps: int = Field(ge=1, le=10000)
    open_loop_steps: StrictInt | None = Field(default=None, ge=1)
    seed: int | None = Field(default=None, ge=0, le=2147483647)
    init_state_index: int = Field(default=0, ge=0)
    disabled_policy_cameras: list[PolicyCamera] = Field(default_factory=list)
    stop_after_success: StrictBool = False

    @model_validator(mode="after")
    def validate_cameras(self):
        _validate_camera_selection(self.disabled_policy_cameras)
        return self


class UpdateDraftRequest(StrictModel):
    task_id: str | None = Field(default=None, min_length=1)
    policy_id: str | None = Field(default=None, min_length=1)
    max_steps: int | None = Field(default=None, ge=1, le=10000)
    open_loop_steps: StrictInt | None = Field(default=None, ge=1)
    seed: int | None = Field(default=None, ge=0, le=2147483647)
    init_state_index: int | None = Field(default=None, ge=0)
    disabled_policy_cameras: list[PolicyCamera] | None = None
    stop_after_success: StrictBool | None = None

    @model_validator(mode="after")
    def require_update(self):
        if (
            self.task_id is None
            and self.policy_id is None
            and self.max_steps is None
            and self.open_loop_steps is None
            and self.seed is None
            and self.init_state_index is None
            and self.disabled_policy_cameras is None
            and self.stop_after_success is None
        ):
            raise ValueError("At least one draft field must be provided")
        _validate_camera_selection(self.disabled_policy_cameras)
        return self


class AgentBranchOptions(StrictModel):
    """How the platform serves an external agent policy on this branch."""

    noise: StrictBool = True
    noise_seed: StrictInt | None = Field(default=None, ge=0, lt=1 << 48)
    attempt: StrictInt = Field(default=0, ge=0)
    privileged: StrictBool = False
    realtime: StrictBool = False
    connect_timeout_seconds: float = Field(default=60.0, ge=1, le=600)
    step_timeout_seconds: float = Field(default=60.0, ge=1, le=600)


class CreateBranchRequest(StrictModel):
    resume_step: int = Field(ge=0)
    control_mode: Literal["policy", "manual", "agent"]
    open_loop_steps: StrictInt = Field(ge=1)
    max_steps: StrictInt | None = Field(default=None, ge=1, le=10000)
    translation_gain: float | None = Field(default=None, ge=0.05, le=1.0)
    rotation_gain: float | None = Field(default=None, ge=0.05, le=1.0)
    controller_id: Literal["spacemouse", "factr"] | None = None
    control_frame: Literal["world", "tool"] | None = None
    agent: AgentBranchOptions | None = None

    @model_validator(mode="after")
    def validate_controller(self):
        if self.agent is not None and self.control_mode != "agent":
            raise ValueError("agent options are only valid for agent branches")
        if self.control_mode != "manual" and self.controller_id is not None:
            raise ValueError("controller_id is only valid for manual branches")
        if self.control_frame is not None and (self.control_mode != "manual" or self.controller_id == "factr"):
            raise ValueError("control_frame is only valid for SpaceMouse manual branches")
        return self


class ControllerCalibrationRequest(StrictModel):
    phase: Literal["reference"] = "reference"


class ControllerGravityRequest(StrictModel):
    enabled: bool = Field(strict=True)


class DeleteSessionRequest(StrictModel):
    confirm_session_id: str = Field(min_length=1)
    force: bool = False


class DeleteJobRequest(StrictModel):
    confirm_job_id: str = Field(min_length=1)
    delete_exported_models: StrictBool = False


DatasetSourceType = Literal["inference", "manual", "policy_requery", "agent"]
DatasetOutcome = Literal["success", "failure"]


class SelectionQuota(StrictModel):
    source_type: DatasetSourceType
    outcome: DatasetOutcome
    count: int = Field(ge=0)
    order: Literal["random", "oldest", "newest"] = "random"


class DatasetSelectionRequest(StrictModel):
    policy_family: StrictStr | None = Field(default=None, min_length=1)
    policy_id: StrictStr | None = Field(default=None, min_length=1)
    mode: Literal["random", "sequential", "rule", "manual"]
    size: int | None = Field(default=None, ge=1)
    seed: int = Field(default=0, ge=0, le=2147483647)
    order: Literal["oldest", "newest"] = "newest"
    source_types: list[DatasetSourceType] = Field(
        default_factory=lambda: ["inference", "manual", "policy_requery"]
    )
    outcomes: list[DatasetOutcome] = Field(
        default_factory=lambda: ["success", "failure"]
    )
    run_ids: list[str] = Field(default_factory=list)
    quotas: list[SelectionQuota] = Field(default_factory=list)


class DatasetPreviewRequest(StrictModel):
    task_id: str = Field(min_length=1)
    selection: DatasetSelectionRequest


class CreateTrainingDatasetRequest(DatasetPreviewRequest):
    name: str = Field(min_length=1, max_length=100)
    validation_fraction: float = Field(default=0.2, ge=0, le=0.9)
    split_seed: int = Field(default=7, ge=0, le=2147483647)
    include_post_success: StrictBool = True


class DeriveTrainingDatasetRequest(StrictModel):
    name: str = Field(min_length=1, max_length=100)
    selection: DatasetSelectionRequest
    validation_fraction: float = Field(default=0.2, ge=0, le=0.9)
    split_seed: int = Field(default=7, ge=0, le=2147483647)
    include_post_success: StrictBool | None = None


class DatasetTrainingOptionsRequest(StrictModel):
    include_post_success: StrictBool


class DeleteTrainingDatasetRequest(StrictModel):
    confirm_dataset_id: str = Field(min_length=1)
    force: StrictBool = False


class TrajectoryEvaluationRequest(StrictModel):
    policy_family: StrictStr | None = Field(default=None, min_length=1)
    policy_id: StrictStr | None = Field(default=None, min_length=1)
    task_id: StrictStr = Field(min_length=1)
    run_ids: list[StrictStr] | None = None
    overwrite: StrictBool | None = None
    evaluators: list[Literal["rynnvalue", "robometer"]] = Field(
        default_factory=lambda: ["rynnvalue"]
    )

    @model_validator(mode="after")
    def validate_run_ids(self):
        if self.run_ids is not None:
            if not self.run_ids:
                raise ValueError("run_ids must not be empty when provided")
            if len(self.run_ids) != len(set(self.run_ids)):
                raise ValueError("run_ids must not contain duplicates")
        if not self.evaluators:
            raise ValueError("evaluators must not be empty")
        if len(self.evaluators) != len(set(self.evaluators)):
            raise ValueError("evaluators must not contain duplicates")
        return self


class RunTestLabelRequest(StrictModel):
    is_test: StrictBool


class DatasetAnnotationRequest(StrictModel):
    source: Literal["sparse", "stage", "rynnvalue", "robometer", "final", "all"] = "rynnvalue"
    max_frames: StrictInt | None = Field(default=None, ge=2, le=64)
    accumulate_primitive_steps: StrictBool | None = None
    stage_exponent: StrictFloat | StrictInt | None = Field(default=None, ge=1)
    alpha: StrictFloat | StrictInt | None = Field(default=None, ge=0, le=1)
    base_coefficient: StrictFloat | StrictInt | None = Field(default=None, ge=0)
    final_normalization: Literal["none", "initial_chunk_v1"] | None = None
    fusion_mode: Literal["additive", "multiplicative"] | None = None
    robometer_batch_size: StrictInt | None = Field(default=None, ge=1)
    gamma: StrictFloat | StrictInt | None = Field(default=None, ge=0, le=1)
    shaping_weight: StrictFloat | StrictInt | None = Field(default=None, ge=0)
    batch_size: StrictInt | None = Field(default=None, ge=1)
    sampling_hz: StrictFloat | StrictInt | None = Field(default=None, gt=0, le=20)
    force_model: StrictBool = False
    overwrite_global: StrictBool = False


class RenamePolicyRequest(StrictModel):
    label: StrictStr = Field(min_length=1, max_length=100)


class CopyPolicyRequest(StrictModel):
    label: StrictStr = Field(min_length=1, max_length=100)


class DeletePolicyRequest(StrictModel):
    confirm_policy_id: StrictStr = Field(min_length=1)


class TrainingRunRequest(StrictModel):
    dataset_id: str = Field(min_length=1)
    parameters: dict[str, StrictInt | StrictFloat | StrictStr | StrictBool | None]


class EvaluationRequest(StrictModel):
    task_id: StrictStr = Field(min_length=1)
    policy_id: StrictStr = Field(default="base", min_length=1)
    trials: StrictInt = Field(default=100, ge=1, le=1000)
    max_steps: StrictInt = Field(ge=1, le=10000)
    open_loop_steps: StrictInt | None = Field(default=None, ge=1)
    realtime: StrictBool = False  # Unwatched batch tests run as fast as possible.
    init_state_indices: list[StrictInt] | None = None
    base_seed: StrictInt = Field(default=0, ge=0, le=2147483647)
    seed_count: StrictInt | None = Field(default=None, ge=1, le=1000)
    schedule_seed: StrictInt = Field(default=0, ge=0, le=2147483647)

    @model_validator(mode="after")
    def validate_state_pool(self):
        if self.init_state_indices is not None:
            if not self.init_state_indices:
                raise ValueError("init_state_indices must not be empty")
            if len(self.init_state_indices) != len(set(self.init_state_indices)):
                raise ValueError("init_state_indices must not contain duplicates")
            if any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in self.init_state_indices
            ):
                raise ValueError("init_state_indices must contain non-negative integers")
        return self


class EvaluationQueueRequest(EvaluationRequest):
    schedule_sha256: StrictStr = Field(pattern=r"^[0-9a-f]{64}$")
    policy_content_sha256: StrictStr = Field(pattern=r"^[0-9a-f]{64}$")


class DeleteEvaluationRequest(StrictModel):
    confirm_evaluation_id: str = Field(min_length=1)
