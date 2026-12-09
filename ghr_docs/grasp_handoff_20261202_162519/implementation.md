# 人工抓取后的有界追加验证

2026-12-02，针对 [16-25-19 运行分析](analysis.md)。原来只允许一次 1 cm 试抬，即使看到了包围和随手运动，只要果底间隙被遮挡，也只能持续静止直至停止。

## 实现

- 独立复核增加 `upward_clearance=CLEAR/BLOCKED/UNCLEAR`。在初始 GRASP 中，已试抬且有实测上升、当前手指包围与物体跟随都可见、支撑关系不清、下一步上方空间明确时，生成内部 `PROBE_READY`。完整 HELD 条件保持不变。
- 主控制提示允许 `PROBE_READY` 在预算内选择 `MV_UP@BOTH`，仍报告 `UNKNOWN`，并在动作后重新观察。配置中的“一次试抬”措辞同步更新，避免提示互相冲突。
- 执行器检查当前合手完成、上一次试抬实测进展、当前阶段和预算。默认单次 1 cm，最多三次、累计 3 cm，包含首次试抬；初次验证以外的搬运阶段不能使用追加试抬。
- 计数在动作派发后更新，受阻、无进展和首次抓稳前的人工上移都计入。位移预算取请求/实测正向位移的较大值，下降不退还。预算耗尽且仍未确认时停止；新一轮张手再合手重置该次合手的试抬预算。
- 任一次尝试移动都会更新动作前图片；该次若没有实测进展，不再沿用更早的成功上移作为运动证据。
- 新日志字段保存次数、累计幅度、上限、最近试抬进展和本步是否验证动作；终端显示 `probe n/3`。

主要文件：`core/linker/grasp_recovery.py`、`core/vlm/grasp_verifier.py`、`core/vlm/dual_roles.py`、`core/vlm/reference_decision.py`、`core/runners/dual.py`、`configs/robot_linker_pick_place.yaml`。

## 验证状态

已新增模拟用例，覆盖左右臂连续验证后确认抓稳、次数/高度上限分别生效、空抓优先恢复、受阻/无进展不复用旧证据、人工重新抓取后的移交、人工抬升计入预算、部分证据不能直接搬运/张手/跳阶段，以及新复核字段缺失或矛盾时保持。

当前已完成 Ruff 静态检查、差异空白检查和配置预览。合并后的抓放配置确认每步 0.01 m、最多三次、累计 0.03 m，左右臂均使用 base 运动坐标；任务提示包含追加试抬条件，实验层没有覆盖任务或试抬配置。预览保存在 [view_preview.json](view_preview.json)，只输出视角和动作相关字段。

资源锁释放后，通过项目 CI 包装和 compute 锁运行下列八个测试文件：**183 passed in 0.65s**。全部使用模拟设备、模拟模型结果及隔离的 CI 环境；覆盖本次改动和相邻的视角、手部反馈、运动反馈、双臂旋转与失败退出流程。未操作硬件启停、未启动机器人运行、未进行新的模型 API 回放。

复现回归时，需确保计算资源可用，并在有项目依赖的 Python 环境、Show-Harness 根目录运行：

```bash
python ../../scripts/ci_run.py -- \
  python ../../src/linker_lerobot/runtime_resources.py compute -- \
  python -m pytest --confcutdir=tests \
  tests/test_visual_grasp_recovery.py tests/test_grasp_verifier.py tests/test_view_guidance.py \
  tests/test_linker_hand_feedback.py tests/test_dual_motion_feedback.py tests/test_dual_failed_cleanup.py \
  tests/test_dual_rotation.py tests/test_linker_dual_motion.py -q
```

下一步由操作者启动新一轮运行，加载更新后的代码和配置。预期当包围、跟随与上方空间明确但果底间隙不清时，出现 `grasp check: PROBE_READY` 和受限的 `probe 2/3`，仍停留在 GRASP 阶段重新观察。若完整视觉证据仍不足，达到预算后仍会停止。本次没有提供深度或触觉测量，实机成功率仍需现场验证。
