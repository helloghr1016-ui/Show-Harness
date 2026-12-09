# 相机标定接入状态（2026-12-03）

**2026-12-04 更新：**已参考 Luban 接入 FoundationStereo，本地深度入口现已选择
该后端；真实 GPU 存档对比和 221 项回归通过。最新结果与补充预检的资源锁
限制见 `foundation_integration_20261204.md`。下文的 208 项及
`runtime_preflight.json` 是 12 月 3 日 SGBM 版本的历史验证记录。

已增加可选入口 `configs/robot_linker_pick_place_depth.yaml`，本地层
`configs/site/linker_depth.yaml` 已填写用户提供的导出目录、现有站点相机
profile 和本目录 `projection_audit.json` 的路径。原有 pick/place 入口不启用深度。

代码链路包含原始双目订阅、时间戳与重复帧检查、相机校正、左右视差一致性
筛选、模型可见表面定位、真实尺度距离、提前闭合拦截和逐步日志。左右腕图
继续遵循站点 profile 的右目选择和 180° 旋转。胸部相机用于世界高度差；
腕图仅给光学距离，尚未核对的 SDK 法兰/TCP 转换不参与运动或高度计算。

当前为**代码接入、离线核验和回归测试通过，待现场深度验证**。
操作者停止驱动后，已确认资源状态为 idle，全部计算通过 CI 包装和计算锁执行。

## 投影核验

原始角点复算确认外参属于 `rectified_left`，与接入配置一致。每路结果如下：

| 相机 | 角点数 | 校正左目解释 RMS / px | 原始左目解释 RMS / px |
| --- | ---: | ---: | ---: |
| 胸部 | 880 | 0.298101 | 11.538897 |
| 左腕 | 3473 | 0.564372 | 5.977994 |
| 右腕 | 3634 | 0.755954 | 5.246302 |

三路均满足 RMS < 2 px 且小于另一解释的一半；联合外参与分臂结果一致。
成功报告已保存为 `projection_audit.json`，其标定摘要与本地配置读取的导出一致。
以上是标定角点重投影误差，不是榴莲三维定位或实际抓取精度。

## 回归和实际配置预检

本次九个相关测试文件共 **208 passed in 0.94s**。覆盖新增深度链路、提前闭合
拦截、空抓重试、独立抓稳核验、视角方向、双臂反馈及失败保持逻辑。
本轮静态检查也通过：所改 Python 文件的 Ruff `E9,F` 和 `git diff --check`。

实际入口 `configs/robot_linker_pick_place_depth.yaml` 的离线构造预检已通过：

- 深度配置、统一模式 B 的视觉抓取恢复和视图引导能共同解析，两臂配置一致。
- 导出与投影报告匹配，左右腕序列号及内参匹配当前站点 profile。
- 三路双目校正映射和匹配器均可构造。胸部使用左目/0°，两腕使用右目/180°。
- 原有 `robot_linker_pick_place.yaml` 仍未启用深度。

结果见 `runtime_preflight.json`；该预检没有连接 ROS、机器人或模型后端。

## 复现命令

在 Show-Harness 工作目录、控制锁空闲时，通过 CI/compute 包装运行：

```bash
python3 /home/evolabs/open_lerobot/opensource/linker_lerobot/scripts/ci_run.py --lock-timeout 20 -- \
  python3 /home/evolabs/open_lerobot/opensource/linker_lerobot/src/linker_lerobot/runtime_resources.py compute -- \
  /home/evolabs/miniconda3/envs/linker-lerobot/bin/python scripts/linker/audit_camera_calibration.py \
  /home/evolabs/calib_export_20261203_134025 \
  /home/evolabs/luban_framework/src/perception/tools/calibration/joint_calibration_sessions/cam2joint_20261203_134025_evolabs-lerobot \
  --output ghr_docs/calibration_20261203_134025/projection_audit.json
```

相关回归测试使用同一 CI/compute 包装执行：

```bash
python -m pytest -q \
  tests/test_calibrated_depth.py tests/test_visual_grasp_recovery.py \
  tests/test_grasp_verifier.py tests/test_linker_hand_feedback.py \
  tests/test_view_guidance.py tests/test_frame_alignment.py \
  tests/test_linker_dual_motion.py tests/test_dual_motion_feedback.py \
  tests/test_dual_failed_cleanup.py
```

## 接下来现场验证

操作者按既有流程恢复硬件和相机服务，启动参数改用
`--robot-config configs/robot_linker_pick_place_depth.yaml --mode B`，其他参数保持原样。
先检查同一步的深度证据是否有效、果实抓取带与手指点是否选对，以及一小步
下移前后的高度差是否相符。实物抓稳仍必须通过独立时序检查。

当前没有验证实时双目话题、实际场景的匹配质量、模型选点或实物抓取效果。
腕部 SDK 法兰/TCP 转换也仍未实测确认，腕图只提供光学距离。
本轮没有启动/停止硬件、移动机械臂或调用实际模型 API，没有修改原始标定、
站点相机配置或 SDK/URDF 坐标定义。
