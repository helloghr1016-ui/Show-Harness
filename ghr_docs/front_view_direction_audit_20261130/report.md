# Linker 正面图前后方向核查

核查日期：2026-11-30。使用已有运行日志和相机图片离线核查；未启动硬件、发送动作或改动控制代码。

## 结论

当前 Linker 榴莲任务的正面图前后提示确实反向。已有实拍动作证明：`MV_FWD`（世界 +X）使手持榴莲向正面图上方移动，`MV_BACK`（世界 −X）使其向下方移动。因此当前工位在平面内对齐时，应采用“目标相对手/所持物体偏上 → MV_FWD，偏下 → MV_BACK”。这不能代替升降与透视深度判断。

当前实际发送的提示词却仍使用“正面图下方 → MV_FWD，上方 → MV_BACK”。至少一个模型决策明确采用了这个错误规则，并产生与目标相反的实测移动。此结论不依赖配置注释，也不只是根据画面猜测。

## 运行证据

证据来自 [2026-11-30 14:44:47 榴莲任务](../../rollouts/real/Relay-CoT-dual/1130/task_0/14-44-47/metadata.json)。其保存配置为 `hardware=linker`、`motion_frame=base`、`is_ego=true`、`view_select=false`、`rotation=true`，无 execution_token_swap，动作原语为 `MV_FWD=[1,0,0]`、`MV_BACK=[-1,0,0]`。

[实拍对照图](front_direction_evidence.png) 中红色十字标出可见黄色榴莲区域的近似中心。像素坐标原点在左上角，v 越大越靠下。

| 动作与对应图片 | 日志中的末端 X 变化 | 黄色区域 v 变化 | 画面中的真实方向 |
| --- | --- | --- | --- |
| step 35：MV_FWD；0035 → 0036 | 0.220 → 0.241 m | 97.2 → 90.6 px | 上移约 6.6 px |
| step 59–62：连续四次 MV_BACK；0059 → 0063 | 0.307 → 0.227 m | 79.1 → 102.0 px | 下移约 22.9 px |
| step 73：MV_BACK；0073 → 0074 | 0.172 → 0.153 m | 127.1 → 133.3 px | 下移约 6.2 px |

连续四次后退期间，日志中的 Y=-0.336 m、Z=-0.242 m 保持一致（日志精度 1 mm），有助于排除升降导致画面纵向变化的混淆。step 73 的 Y/Z 也保持一致。step 35 的 Y/Z 各变化约 1 mm。

图像是各步执行前的观测；`steps.jsonl` 中该步 `eef` 是执行后的实测位姿。因此核查 step 73 使用图片 0073/0074，并比较记录 72/73 的 `eef`，没有把同一步的执行前图像误配为执行后图像。依据：[图像采集](../../core/runners/dual.py#L243)、[图像保存](../../core/runners/dual.py#L446)、[实测位姿记录](../../core/runners/dual.py#L1322)。

像素测量采用原始 256×256 PNG 的黄色连通域，阈值与数值记录在 [measurements.json](measurements.json)。该数值是可见黄色区域的近似中心，不是标定后的物体几何中心；手指遮挡和形状会影响精确数值。原图对照和两个方向的末端位移共同支持方向结论。

## 已出现的错误决策

同一运行的 [steps.jsonl](../../rollouts/real/Relay-CoT-dual/1130/task_0/14-44-47/steps.jsonl) 第 74 行（i=73）记录模型描述铁盘位于所持榴莲的正面图上方，随后选择 `RIGHT=MV_BACK`。

对应实测 X 从 0.172 m 降至 0.153 m，榴莲在图中向下移动，增加了与上方铁盘的纵向偏差。此步没有被运动检查拒绝。它直接说明：可执行的机械运动仍可能因错误视觉方向提示而偏离目标。

该运行 [step 60 实际提示词](../../rollouts/real/Relay-CoT-dual/1130/task_0/14-44-47/controller_prompts/0060.txt) 第 38–39 行仍是正面图 bottom → MV_FWD、top → MV_BACK。随后 15:30:33 运行的 [step 0 提示词](../../rollouts/real/Relay-CoT-dual/1130/task_0/15-30-33/controller_prompts/0000.txt) 也保留相同规则。

## 原因与执行链

1. [通用双臂提示词](../../prompts/controller_dual.txt#L31) 使用 bottom → MV_FWD、top → MV_BACK。
2. [EgoPlugin](../../plugins/ego/plugin.py#L7) 的说明明确以 Piper 的相机布置为依据：其正面图不反转，只反转腕部图。实现也只匹配腕部段落。
3. [Mode B 提示词组装](../../scripts/run_real_dual.py#L516) 对 Linker 同样调用这个插件。`is_ego=true` 没有为 Linker 头部相机增加独立的正面图方向适配。
4. [动作原语](../../configs/primitives_linker.yaml#L18) 定义前进为 +X、后退为 −X。[base 坐标执行](../../interpreters/real_atomic_controller.py#L481) 不反转该向量；[Linker 旋转插件](../../plugins/rotation/plugin.py#L138) 也保持平移向量不变。历史实测日志与此一致。
5. [相机读取](../../core/linker/linker_interface.py#L1050) 和 [观测处理](../../core/linker/dual_session.py#L115) 传递画面并缩放补边；检查的 ROS2 图像解码路径也未做上下翻转。上述实拍验证直接使用模型运行所保存的正面观测，已包含上游相机图像处理的最终效果。

根因是 Linker 复用了适配 Piper 相机布局的提示词变换，缺少对 Linker 正面相机的独立适配。Linker 原语文件关于 +X 在正面图中朝上的注释与此次实测一致。

## 修复落点与边界

修复应落在 Linker 的提示词视角适配：正面图上方 → MV_FWD，下方 → MV_BACK。应保留硬件原语 +X/−X 和其他平台既有的视图约定，并覆盖实际运行的提示词组装路径。直接全局交换动作原语会改变所有调用这些动作的路径，不适合作为该问题的修复。

本次已确认正面图错误及一个受影响的具体决策；没有验证左右腕图在所有姿态下的方向关系，也不把整段任务的所有失败都归因于此。依据用户“先查明”的范围，本次仅保存核查报告、测量结果与对照图。
