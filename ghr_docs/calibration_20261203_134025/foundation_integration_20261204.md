# 参考 Luban 的深度实现接入 FoundationStereo（2026-12-04）

已复用 `/home/evolabs/luban_framework/src/perception/perception/robot_perception/stereo_depth.py`
中的 `load_stereo_pytorch()` 和 `run_stereo_pytorch()`。使用现有
`robot_perception` Python 环境、FoundationStereo 源码和
`/botclaw/models/perception/foundation_stereo/23-51-11` 权重；没有修改 Luban
源码、模型权重、原始标定或硬件站点文件。

本地 `configs/site/linker_depth.yaml` 已选择 `matcher: foundation_stereo`，
入口继续为 `configs/robot_linker_pick_place_depth.yaml`。普通 pick/place
入口仍未启用标定深度。通用模板保留显式选择 SGBM / FoundationStereo 的能力。

## 实现范围

- 几何校正、像素映射、原始时间戳、标定米制尺度和抓取高度检查沿用已验证链路。
- 推理在独立持久进程中运行，避免两个项目的 `core` 包及 Python 依赖冲突。
  三路相机共享一份模型，输入为校正后的 RGB 图，默认宽度 640、迭代 16 次。
- FoundationStereo 原生输出左目正视差。右目额外使用“交换左右图并水平镜像”
  推理，恢复右目像素位置和负视差符号后再做左右一致性检查。腕图的 180°
  显示旋转单独处理，不混入双目几何。
- 模型在连接机器人之前初始化；加载和推理有超时限制。运行失败记为不可用，
  不自动切到 SGBM，不提供零距离，也不绕过闭合检查。
- 正常退出回收子进程；Linux 下父进程异常退出也会终止模型进程。
- 胸部提供世界系表面高度差；腕部仍只提供光学距离，法兰/TCP 关系尚待实测。

## 本机 GPU 与存档对比

真实 FoundationStereo 已在 RTX 5080、PyTorch 2.8.0+cu128 环境成功加载和
推理。同步筛选后的正式报告为 `foundation_comparison_20261204.json`。
模型加载约 7.04 s，首组推理及过滤约 1.67 s，预热后每组双目约
0.436–0.438 s（包含左右两次模型推理及公共过滤）；同批 SGBM 约 0.074–0.103 s。

从原始存档筛出 accepted、角点有效、左右时间戳差不超过 5 ms 的图像对：
胸部 7/10、左腕 46/51、右腕 39/51 可用，分别抽取首、中、末三组，共 9 组。
报告也保留了仅在两种方法都接受的点上比较的逐帧结果。

下表选择实际提供给 GPT 的物理目：胸部左目、两腕右目。数值是各自有效测点
相对于标定板 PnP 参考的深度绝对差；**PnP 不是独立真值，这不代表榴莲定位
或抓取精度**。有效测点集合不完全相同，须同时看数量和共同测点比较。

| 视图 | SGBM 有效点 | FoundationStereo 有效点 | 中位绝对差：SGBM → FS / mm | P90：SGBM → FS / mm |
| --- | ---: | ---: | ---: | ---: |
| 胸部左目 | 195 | 264 | 3.67 → 3.18 | 5.77 → 3.77 |
| 左腕右目 | 147 | 145 | 0.78 → 0.30 | 1.94 → 1.01 |
| 右腕右目 | 213 | 214 | 1.19 → 1.16 | 2.98 → 2.02 |

不是所有指标都改善：例如右腕的物理左目中位绝对差从 1.02 mm 增至
1.43 mm。不会根据本次有限标定板样本宣称新模型全面优于 SGBM。

最初探索结果 `foundation_comparison_exploratory_20261204.json` 包含超出同步
容差的存档，仅保留作排查记录；正式比较没有放宽运行时的 5 ms 检查。

## 回归与当前限制

最终相关回归 **221 passed in 1.26s**，含两个深度后端、左右像素与尺度、
模型包隔离、持久进程复用、失败/超时锁定、错误深度拒绝、模型失败阻止
机器人连接、原有抓取/重试/视角/双臂逻辑。JUnit 结果为
`foundation_regression_20261204.xml`。Ruff `E9,F` 和 `git diff --check` 通过。

上述 GPU 推理、正式对比和最终回归均在 CI/compute 锁下完成。
随后尝试对最终本地入口再做一次 GPU 启动预检时，Rokae 驱动已重新持有
控制锁（观察到 PID 1475128），`runtime_resources.py compute` 返回
`ResourceBusy`，该补充预检未执行。未尝试停止驱动或绕过资源锁。
上一轮 `runtime_preflight.json` 是 12 月 3 日 SGBM 配置的结果，不能当成本次
FoundationStereo 最终入口的 GPU 启动报告。

后续补验：操作者停止驱动后，已通过当前最终配置完成真实模型启动、三路
深度预览、前台测量共用模型和退出清理验证。详见
`depth_preview_20261204.md` 与 `depth_preview_offline_20261204.json`；
相关回归更新为 **239 passed in 1.53 s**。上述补充预检的资源阻塞已解除。

本轮没有连接相机 ROS 话题、移动机械臂或调用 GPT API。下一次现场运行仍需
检查实时配对成功率、榴莲/手指选点、遮挡和反光处的有效深度，再观察小步
下降后的高度差变化。启停硬件仍由现场操作者负责。
