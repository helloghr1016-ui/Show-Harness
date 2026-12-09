# 相机标定接入核查（2026-12-03）

导出目录：`/home/evolabs/calib_export_20261203_134025`。

已读取三路相机内参、左右腕双目参数、最终联合外参和标定报告，并对照当前 Show-Harness 配置、站点相机配置与标定程序源码。原始数据保持原样。本记录不代表已启用深度控制。

## 已确认的数据

- `intrinsics/joint_session_manifest.json` 含 head、wrist_left、wrist_right 的原始 K/D，以及左右目的 CameraInfo K/D/R/P。正面相机原始单目尺寸为 2592×1600，腕部为 1920×1200。
- 两份 stereo YAML 分别对应左腕序列号 60.00.001、右腕序列号 60.00.013，包含 K/D、R/T、R1/R2、P1/P2、Q；基线分别约 60.352 mm、60.305 mm。正面相机的双目 CameraInfo 位于 manifest 内。
- 最终 `full_calibration_result.npz` 含世界到两臂基座、正面相机和两腕相机的位姿。独立 NPY 的矩阵元素有限、旋转正交且行列式约为 1；两臂分别推回同一个正面相机世界位姿的最大元素差约为 1.1e-16。
- 标定报告的重投影 RMS：正面 0.30 px、左腕 0.56 px、右腕 0.76 px、总体 0.64 px。这是该标定数据上的拟合误差，不能直接当成榴莲定位或抓取精度。
- 原始会话也已找到：`/home/evolabs/luban_framework/src/perception/tools/calibration/joint_calibration_sessions/cam2joint_20261203_134025_evolabs-lerobot`。其中有 `inputs/left.npz`、`right.npz`、`fixed_head.npz` 和本次 `solver.log`，后续可以复算投影。

## 当前画面与标定画面并非同一形式

站点 `camera_profile.json` 配置如下，当前相机进程命令行也引用此文件；尚未重新采集画面验证正在发布的参数。

| Show-Harness 视图 | 逻辑相机名 | 配置选择的物理目 | 编码前旋转 |
| --- | --- | --- | --- |
| 正面 | head_left | 左目 | 0° |
| 左腕 | left_left | **右目** | **180°** |
| 右腕 | right_left | **右目** | **180°** |

`linker_lerobot.cameras.decxin.jpeg_stream()` 保持逻辑话题名为 `<role>_left`，但输入由 `eye` 选择。因此不能从 `_left` 后缀推断当前图像一定是左目。两路腕部还在 JPEG 编码前旋转 180°。Show-Harness 自己记录的 `rotation_degrees=0` 只描述后续处理，不包含上游编码器的旋转。

标定日志明确列出三路输入均为 `left_color/image_raw`。接入腕图投影必须转换到实际使用的右目，并处理 180° 旋转；也可以为几何计算另取已知定义的原始双目，不改动现有控制画面的方向。

## raw 与 rectified 外参需要显式区分

manifest 保存的是原始 K/D，同时保存 R1、P1。本会话 `stereo3d_apply_r1=false`。当前标定源码的 `solve_arm_data()` 在求解前调用 `rectify_corner_observations()`，即使关闭立体 3D 约束也会执行这一步。三路原始 K 与 P1 的差均超过转换阈值。

据此推断，最终外参对应**校正后的左目坐标系**；不能将其直接与原始 K/D 配对。导出的最终 NPZ 没有单独保存 raw/rectified 标识，应再利用原始角点重投影核验该推断，避免仅凭变量名称判断。

若核验为校正左目，采用 `T_A_B` 将 B 中坐标变换到 A 的约定：

```
T_parent_raw_left = T_parent_rect_left @ homogeneous(R1)
T_parent_raw_right = T_parent_raw_left @ inverse(T_raw_right_raw_left)
```

其中 `T_raw_right_raw_left` 来自双目 YAML 的 R/T，不能把两个乘法次序互换。随后用右目的 K/D 投影，再按实际图像流水线处理旋转、缩放和补边。

## 机器人坐标链

- manifest 明确 `ee=flange`，标定源码读取 Rokae 控制器 `posture(flangeInBase)`。
- Show-Harness 的 `ee_pose` 为站点世界系下的 TCP，由 URDF FK 得到；当前末端为 `l_tcp`、`r_tcp`。URDF 中 link7 到 tcp 的固定变换为局部 Z 方向 97 mm，但这**不等于已经证明 TCP 与 SDK 法兰相差 97 mm**。还要核对 SDK 法兰与 URDF 末端的实际定义，不能盲目加减这个数。
- 最终右基座世界平移约为 `[0.001243, -0.179032, -0.000167]` m；manifest 的 `T_WORLD_RIGHTBASE` 中 `-0.16` m 是优化初值，两者位置相差约 19.073 mm，旋转相差约 0.734°。接入使用最终 NPZ。
- 当前站点 driver URDF 的右基座为 `[0, -0.18, 0]` m，与最终标定结果位置相差约 1.584 mm、旋转相差约 0.734°。将运行位姿用于投影时应做两套坐标链之间的转换，不应直接替换运动控制和桌面保护所用的基座定义。

## 分辨率与时间戳

当前站点将正面图缩为 640×394、腕图缩为 640×400；Show-Harness 默认再缩放补边为 256×256。几何计算需要使用原始图像坐标，或完整记录两级缩放及旋转的像素映射。现有 observation metadata 的 original_shape 是进入 Show-Harness 时的尺寸，并非原始传感器尺寸。

`DualLinkerSession` 顺序读取三路图像和机械臂位姿，当前记录 `capture_timestamp=None`、`measurement_timestamp=None`。双目深度和运动中的手眼投影需要同步的双目图像及与拍摄时刻对应的位姿，不能把“最新两张图”自动视作同步数据。

## 用于抓取高度还需要的接入工作

1. 利用已找到的原始角点验证 raw/rectified 外参约定和最终基座变换；保存每路物理目、旋转、尺寸与位姿定义。
2. 核对 SDK 法兰与运行 TCP 的关系，建立用于视觉计算的坐标转换层。
3. 接入同步双目图像，完成校正、视差/深度计算及有效性筛选。当前 Show-Harness 每个位置只读取一幅 RGB 图，没有这条深度链路。
4. 结合榴莲、手指和铁盘的图像定位，计算三维相对位置与不确定度；物体表面深度不直接等于合适的抓取高度。
5. 先记录预测高度与实测移动的对比，再把有效的几何证据提供给抓取状态机和 GPT；完整抓稳仍需物体随手运动等证据。

本次为文件、配置与源码核查，未修改运行配置或机器人控制代码，未执行硬件动作，未重跑标定求解。原始角点重投影复核及深度实测尚未完成。

## 后续接入

以上是接入前的核查快照。后续实现与当前验证状态见同目录
`integration.md`；通用配置和数据流说明见 `docs/linker_calibrated_depth.md`。
后续原始角点复算已确认 `rectified_left` 约定；投影核验、208 项回归测试和
实际配置离线预检均已通过。报告为 `projection_audit.json` 和
`runtime_preflight.json`，现场深度及抓取效果仍待验证。
