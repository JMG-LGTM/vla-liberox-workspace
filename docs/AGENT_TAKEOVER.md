# agent 接管

从一条已有轨迹的任意一步开始，由平台外的一个 Python 策略接着控制机器人。平台负责恢复状态、加噪声、执行和录制；策略在自己的进程里运行，平台不会执行它的代码，也不会调用大模型。

页面上没有启动按钮，用脚本创建分支。录好的轨迹在运行列表和数据集页面里显示为“agent 接管”。

## 启动一次接管

```http
POST /api/sessions/{run_id}/branches
{"resume_step": 120, "control_mode": "agent", "open_loop_steps": 8, "agent": {}}
```

`agent` 里的选项都可以省略：

| 选项 | 默认 | 含义 |
|---|---|---|
| `noise` | `true` | 是否加动作噪声。关闭只用于调试，录出来的轨迹不能进训练集，也不能设为主线 |
| `noise_seed` | 自动 | 省略时由任务、seed、初始状态、接管步和 `attempt` 算出 |
| `attempt` | `0` | 同一位置的第几次尝试，换一个值就换一组噪声 |
| `privileged` | `false` | 是否允许策略读取仿真真值（物体位姿、关节、几何体、是否成功） |
| `realtime` | `false` | 是否按 20 Hz 的真实时间运行 |
| `connect_timeout_seconds`、`step_timeout_seconds` | `60` | 等待连接、等待每一步动作的上限 |

分支状态变为 `READY` 后，`GET /api/sessions/{分支 id}` 会返回 `agent_socket`。用它启动策略：

```bash
cd liberox-vla-adapter-terminal
python -m agent_client policy.py --socket <agent_socket>
```

`agent_client` 只依赖 NumPy，可以单独复制到隔离环境里。生成的代码应当在隔离环境中运行。

## 策略文件

```python
def run(robot):
    view = robot.look()                               # 两个相机的 RGB 和深度，不消耗步数
    point = view.cameras["agentview"].deproject(120, 96)
    robot.open_gripper()
    if not robot.move_to(point + [0, 0, 0.10]):       # 每一步都按最新位姿重新计算
        robot.finish("stuck", "到不了抓取点上方")
        return
    robot.close_gripper()
    robot.retreat(0.10)
```

- 位置单位是米，角度单位是弧度，都在世界坐标系下；四元数顺序是 xyzw；图像第 0 行在最上面。
- `robot.act(平移, 旋转)` 执行一步；`move_to`、`hold`、`open_gripper`、`close_gripper`、`retreat` 都由它组成。
- `move_to` 到位返回 `True`；连续 12 步没有更接近（碰到东西或够不到）就提前返回 `False`，不会把步数耗光。
- `run` 正常返回表示子目标做完；抛出 `PolicyStuck` 或调用 `finish("stuck")` 表示卡住；其他异常算崩溃。
- 策略说做完不等于任务成功，成功只由平台判断。

## 结束方式

| `stopped_reason` | 状态 | 含义 |
|---|---|---|
| `success_after_delay` | 完成 | 任务成功，并多录了 2 秒 |
| `agent_subgoal_done`、`agent_stuck` | 完成 | 策略自己结束 |
| `max_steps`、`user_stop` | 完成 | 到达步数上限、运行中被手动停止（还没连接就停止时算错误） |
| `error` | 错误 | 超时、断开、崩溃、消息不合法，或一步都没执行。已执行的步仍会保存 |

## 噪声和记录

每一步执行 `clip(aₜ + ηₜ, −1, 1)`，`ηₜ = clip(0.85·ηₜ₋₁ + √(1−0.85²)·ξₜ)`，`ξₜ ~ N(0, 0.02²)`，平移截断 ±0.09，转动截断 ±0.06，夹爪不加噪声（arXiv 2611.17394 式 1）。

- `raw_action`：策略给出的动作 aₜ；`env_action`：实际执行的动作；`action_source`：`agent`。
- 噪声参数和种子、策略文件的 SHA-256、失败类型、模型名都写在 `run.json` 的 `agent` 里。
- 行为克隆的标签用截断后的 `raw_action`，不含噪声；critic 用实际执行的 `env_action`。
- 数据集默认不包含 agent 接管，需要在来源里勾选。

## 不开平台调试

```bash
python scripts/run_agent_takeover.py --trajectory <trajectory.npz> --resume-step 120 \
    --policy policy.py --output <新目录>
```

恢复、控制、噪声用的是平台的同一套代码，设置相同时轨迹逐位一致。结果只有轨迹、两段视频和 `result.json`，不进平台记录。`--policy` 会直接运行该文件；生成的代码请改用 `--socket`，并在隔离环境里启动 `agent_client`。
