# Linker 三视图方向适配

`linker_front_base_v1` 用于已经验证“前进在固定正面图中主要表现为向上”的相机安装。配置在 `configs/robot_linker.yaml` 中显式选用，榴莲抓放配置继承它。相机更换安装位置后应重新核对。

## 当前运行行为

| 视图 | 用途 |
| --- | --- |
| 胸部/正面图 | 判断世界 X/Y 平移方向、整体位置与路径 |
| 左腕图 | 左手抓取部位、手指包围、接触、间隙和持物情况 |
| 右腕图 | 右手抓取部位、手指包围、接触、间隙和持物情况 |

高度近似不变且确认为水平对齐误差时，目标相对手部/持物偏上对应 `MV_FWD`，偏下对应 `MV_BACK`。升降也改变图像投影，因此升降须结合阶段、实测高度、支撑和间隙判断。

两只腕尚未完成几何标定。该版本中，转腕前后均由正面图提供世界平移方向；腕图居中不直接触发下降。旋转保留世界轴定义，手势保留任务配置中的抓取/释放动作。

```yaml
motion_frame: base
view_guidance:
  profile: linker_front_base_v1
  wrist_left: contact_only
  wrist_right: contact_only
plugins:
  view_select: false
```

配置校验会拒绝缺失/未知的视角配置、重复相机身份、wrist 运动坐标系、动态 view_select、改动世界平移方向的原语以及执行 token 互换。当前版本也不组合 coords、mcq、action_chunk、variable_step 或 action ablation。双臂入口在连接与回初始位姿之前检查合并后的配置及每臂覆盖项。

方向块由 `core/view_guidance.py` 统一生成，单臂/双臂共用。模板用 `DIRECTION` 标题开始，以 `COORDINATION` 或 `ATTENTION` 标题结束；结构缺失时明确报错。Linker 方向块不会再经过旧 Ego 插件翻转。

2026-12-02，操作者报告腕部相机原来上下倒装，现已重新装正。当前 Linker 取图链路只做缩放和补边，没有额外的腕图旋转/翻转；有效方向提示也不使用旧 Ego 腕图反向规则，因此不因这次重新安装再翻转动作方向。重新安装后应启动新一轮运行，让抓取复核的历史图片全部来自新安装状态；旧运行的图片分析不代表新安装后的视觉效果。安装调整也会改变腕部相机外参，后续几何标定应以新安装为准。此次尚未读取重新安装后的相机画面。

## 模型输出与执行

JSON 新增 `left_reference_view` / `right_reference_view`；单臂为 `decision_reference_view`。CoT 的最后一行示例：

```text
FINAL: LEFT=STILL@NONE RIGHT=MV_FWD@FRONT
```

可用参考值为 `FRONT`、`WRIST`、`BOTH`、`NONE`；`NONE` 仅用于 `STILL`。X/Y 平移必须报告 `FRONT`。参考视图只记录方向依据，不改变执行坐标系；接触判断仍可同时使用正面和腕图。

缺失/非法动作、参考视图缺失，或腕图主导 X/Y 移动时，同一组图片最多重试一次。仍不合格的臂执行 `STILL`，不沿用上一步方向。连续不合格，或非 WAIT 的活动臂持续静止且另一臂也无移动进展达到 `v0.max_blocked_steps` 时结束运行，原因是 `view_guidance_needs_intervention`。模型的视图声明不能证明其内部注意力，实际方向仍须通过动作反馈验证。

## 离线预览与日志

### 榴莲空抓重试（统一双臂 Mode B）

榴莲抓放配置增加 `visual_grasp_recovery`。模型每步分别报告
`left_grasp_observation` / `right_grasp_observation`，CoT 最后一行示例：

```text
FINAL: LEFT=STILL@NONE RIGHT=STILL@BOTH LEFT_GRASP=UNKNOWN RIGHT_GRASP=EMPTY
```

- `UNKNOWN`：看不清、遮挡或不适用，不等于空抓。
- `CONTACT`：手指在实际抓取高度包围抓取部位；仅 XY 对齐或轮廓重叠不算。
- `HELD`：执行过小幅试抬后，视觉确认物体随手离开支撑面。
- `EMPTY`：之前的合手确实没抓到，物体与手分离并仍在支撑面上。必须配合 `STILL@BOTH` 请求恢复。

合手后，程序增加一次单独的视觉复核调用，发送六张图片：合手前的正面/操作臂腕图、最近一次实测移动前的正面/腕图、当前正面/腕图。复核不接收主控制模型的 `HELD` 结论或推理，只判断物体是否随手移动、手指是否包围物体、物体是否离开支撑面。仅三个条件同时满足且有实测动作，才接受 `HELD`；遮挡、证据矛盾、复核失败或移动前后两路图片完全相同，均不算抓稳。

独立复核确认 `EMPTY` 且此前执行过合手时，即使主模型仍报告 `HELD`，程序也把合规决策改为受保护的 `RELEASE`；只有张手反馈完成才回到该臂原来的 `GRASP` 阶段。下一步回到榴莲实际所在位置重新对准，不继续把空手往盘子搬。复核给出三种修正建议，它们不是实测错因，不强制决定下一步方向：

- `LOWER`：画面似乎显示在目标上方合手，建议重新检查高度。
- `REALIGN`：画面似乎显示横向抓偏，建议重新检查 XY 对齐。
- `UNKNOWN`：空抓已确定，但偏差原因不清，须重新观察。

重新合手前，必须完成至少一种实测修正：高度低于失败合手高度至少一个接近步长（允许小量测量误差），或者 XY 相对失败合手位置的净偏移达到接近步长的 80%。新画面若显示横向偏差，可以先修正 XY，即使上一轮建议是 `LOWER`；不能原地重复合手。

张手未完成、修正动作被挡或仅重复原地合手，均不能跳过修正检查。XY 修正幅度本身也不证明对准，仍须当前画面报告 `CONTACT` 后才能重新合手。

抓取接近、空抓后的 XY 微调和试抬默认每次 1 cm。每次合手后的验证上限为三次试抬、累计 3 cm，包含首次试抬；每次动作后重新观察，不会连续执行一串动作。首次试抬仍要求合手完成和接触证据。后续仅在独立复核得到 `PROBE_READY` 时允许追加：手指包围、物体随上一步上移、离桌关系不清、下一小步上方空间明确可用。复核新增 `upward_clearance=CLEAR/BLOCKED/UNCLEAR`；缺失或非法字段不能授权动作。

`PROBE_READY` 是内部复核状态，不等于抓稳，也不是新增的模型手势。主模型须明确选择 `MV_UP@BOTH`，视觉状态仍报告 `UNKNOWN`；执行器再次检查当前合手反馈、上一步实测进展、次数和累计高度预算。只有当前 `GRASP` 阶段且此前未确认持物时可以追加，不会用它在搬运途中重新开始试抬。泛化的 `UNKNOWN`、物体未随手移动、上方有阻挡或看不清空间时仍保持静止。

试抬预算分别由 `max_probe_steps`（默认 3）和 `max_probe_lift_m`（默认 0.03）约束；单步由 `probe_lift_m`（默认 0.01）指定。预算记录已派发的指令幅度与实测上升量中的较大值，受阻/无进展尝试也计数，首次抓稳前的人工上移也计入，下降不退还。只有张手后重新合手才重置本次合手的试抬预算；空抓恢复总次数和累计接近下降预算仍不重置。用完预算后仍未确认抓稳，会以 `visual_grasp_probe_budget_exceeded` 停止；当前复核若已确认空抓则优先走张手恢复，若已确认抓稳则可以正常完成阶段。上一步试抬没有实测进展时，不能重复借用更早一次成功上移的画面授权继续试抬。

`GRASP` 阶段不能仅凭手势完成、`PROBE_READY` 或主模型的 `DONE` 进入搬运阶段。持物复核每步更新，移动后上一次抓稳许可失效；`LIFT` / `MOVE` 期间也能识别空抓并退回 `GRASP`。曾确认持物、随后在 `PLACE` / `RELEASE` 阶段放到支撑面且仍被手指包围时，单独记录为 `SUPPORTED`，允许完成放置。

默认每臂最多三次空抓恢复，每次运行累计接近下降指令预算为 12 cm，包含首次接近和重试，也包含受阻的下降尝试。回退阶段不重置这些预算。桌面、FK、碰撞、关节和运动进展检查继续生效；达到预算、真实运动受阻或持续看不清时仍会结束运行。`EMPTY` 是模型视觉判断，不是新增的深度或触觉测量。

日志的每臂 `visual_grasp` 字段包含主模型判断、`independent_check`、`independent_reason`、`retry_adjustment`、`needs_correction`、重试数、下降预算使用量、试抬状态、重试目标高度和动作改写原因。兼容字段 `needs_lowering` 现在也表示等待横向修正，请优先读 `needs_correction`。`retention_verified` 是执行后状态，发生新移动会清空，待下步复核；本步动作的依据见 `independent_check`。现有 `model_act` 与 `act` 可比较建议动作和实际动作。JSON/CoT 缺少或非法视觉状态仍进入原有一次重试、无效则静止的协议检查。

追加验证还记录 `probe_steps`、`probe_lift_used_m`、`max_probe_steps`、`max_probe_lift_m`、`last_probe_progress` 和 `verification_lift`。终端执行试抬时会显示 `probe 1/3`、`probe 2/3` 等进度。人工接管的张手/合手会刷新对应历史图片；人工合手本身不等于操作者已经确认抓稳。

`grasp_checks/步号_臂名.txt` 保存六张图片的历史步号、像素摘要和与已保存 PNG 的核对结果，以及复核提示、原始输出和结论；`debug_payloads` 同时保存结构化证据。终端新增 `grasp check: HELD/EMPTY/UNKNOWN/...`，动作被改写时打印复核原因。每个闭合的操作手每步增加一次模型调用，属于同一模型的独立请求，并非另一套传感器或另一种模型；总延迟包含这次复核。

该功能仅支持 Linker Mode B，且仅使用 `GRASP` / `RELEASE` 手势；不支持的入口和不一致的每臂配置在连接前报错。

历次记录：[2026-12-01 空抓恢复](../ghr_docs/grasp_recovery_20261201/implementation.md)、[2026-12-02 误判抓稳修复](../ghr_docs/grasp_verification_20261202/implementation.md)。

针对人工抓取后一次试抬便持续静止的修订见[有界追加验证实施记录](../ghr_docs/grasp_handoff_20261202_162519/implementation.md)。

### 配置预览与日志字段

在 Show-Harness 根目录、具有依赖的 Python 环境中执行。以下命令读取配置和文件，不连接硬件或调用模型：

```bash
python scripts/linker/preview_views.py --robot-config configs/robot_linker_pick_place.yaml
```

预览仅输出相机名称、有效方向配置、每臂坐标系及方向文本，不输出整个运行配置。`--output preview.json` 可保存结果。

启用该配置后，每步保存控制角色提交的最终提示、送模图片摘要及各次协议重试。左右腕仍在日志 PNG 中左右拼接，摘要验证分别检查对应部分。

逐步记录增加：

- `observed_pose`、`pre_pose`、`post_pose`、`target_pose`，格式为 xyz 米及 xyzw 四元数；实测缺失时为 null，目标姿态不冒充实测。
- `intended_delta_m`、`actual_delta_m`、旋转向量、请求/有效运动坐标系。
- `model_act`、最终 `act`、参考视图及拦截原因。
- `image_metadata`，包括物理流名称、原始尺寸、整数缩放后的尺寸、补边和读取时间；`request_media` 标识模型实际输入像素。

当前相机接口仅返回最新图片，不提供可核验的采集时间。日志明确标记 `capture_time_known: false`，不能把读取时间当作采集时间，也不能由此宣称三路图像与机械臂姿态同步。

## 腕部标定准备工具

检查已有双臂日志缺少哪些标定数据：

```bash
python scripts/linker/check_view_dataset.py audit /path/to/rollout/steps.jsonl
```

`core/linker/view_geometry.py` 提供离线投影计算，支持各相机独立内外参、畸变、实测完整姿态、缩放补边、深度和姿态范围检查。它没有接入自动执行，不输出机械臂命令。

`evaluate` 子命令验证标定数据对独立实拍样本的预测：

```bash
python scripts/linker/check_view_dataset.py evaluate --help
```

输入一是 JSON 对象，按相机角色索引，每项包含以下字段：

| 字段 | 含义 |
| --- | --- |
| `camera`、`version` | 物理相机身份、标定版本 |
| `mount` | `fixed` 或 `wrist` |
| `image_size_wh` | 原始传感器宽、高 |
| `intrinsic`、`distortion` | 3×3 OpenCV 内参、显式畸变系数 |
| `parent_T_camera` | 4×4 刚体变换；fixed 时为 world_T_camera，wrist 时为 tool_T_camera；把相机坐标转换到父坐标 |
| `depth_range_m` | 经验证的光学 Z 深度范围 |
| `reference_tool_pose` | 腕图标定参考姿态，世界 xyz + xyzw |
| `max_translation_m`、`max_rotation_rad` | 腕图标定有效范围，相对参考姿态的位置距离和完整姿态角差 |

输入二是独立样本 JSON 数组。每项包含 `camera`（对应输入一的索引）、`target_stationary: true`、`pixel_frame: sensor`、`point_world_m`、`before_pose`、`after_pose`、`before_uv`、`after_uv`。目标世界位置必须来自测量；像素应还原到原始传感器坐标。抬起的榴莲表面不能直接使用桌面平面深度。

调用 `evaluate calibrations.json samples.json --tolerance-px 数值`，其中误差容限须在评估前按标注噪声与任务精度要求确定。输出各样本投影误差和预测/观测位移；样本通过不自动标记部署合格。

正式启用腕图精调前仍需取得现场内外参、可关联时间的完整姿态/图像、目标深度与可靠定位，并验证左右臂、不同高度及偏航/俯仰/横滚覆盖范围。实机采样与动作由操作者执行。

## 离线回归

从 Show-Harness 根目录运行 mock 检查，并遵循父项目的计算锁与隔离 ROS 域流程：

```bash
python ../../scripts/ci_run.py -- \
  python ../../src/linker_lerobot/runtime_resources.py compute -- \
  python -m pytest --confcutdir=tests tests/test_visual_grasp_recovery.py tests/test_grasp_verifier.py \
  tests/test_view_guidance.py tests/test_view_geometry.py \
  tests/test_dual_failed_cleanup.py tests/test_dual_rotation.py tests/test_dual_motion_feedback.py \
  tests/test_linker_controller.py tests/test_linker_dual_motion.py tests/test_linker_hand_feedback.py \
  tests/test_frame_alignment.py tests/test_real_runner_planning.py \
  tests/test_execution_token_swap.py tests/test_config_overlays.py -q
```
