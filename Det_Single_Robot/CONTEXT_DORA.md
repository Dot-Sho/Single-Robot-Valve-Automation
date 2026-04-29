# Dora 上下文管理文档

更新时间: 2026-03-14
位置: Det_Single_Robot/CONTEXT_DORA.md
用途: 作为后续主战场的连续上下文载体。每次需求变更、代码调整、联调结论都必须追加到本文件，保证更换模型后可无缝衔接。

## 1. 当前共识与目标

- 当前仓库中的语音 + VLM + 机械臂 + 底盘通信系统是学习与验证用 Demo。
- 后续真实任务将在 Det_Single_Robot 中推进，但技术路线继续基于 Dora。
- 交流环境暂为 Windows（便于开发），真实生产环境为 Ubuntu。
- 原则: 任何实质性变更都要记录到本文件的变更日志中。

## 2. Dora 核心机制速记

### 2.1 数据流范式

- Dora 通过 dataflow.yml 定义节点图。
- 每个节点通常包含:
  - id: 节点标识
  - path: 节点入口（脚本或包脚本名）
  - build: 节点依赖安装命令
  - inputs: 订阅的上游输出
  - outputs: 对外发布的数据流
  - env: 节点运行环境变量

### 2.2 节点事件循环

- Python 节点通常用 Node() 实例消费事件。
- 常见事件类型:
  - INPUT: 收到输入数据
  - STOP: 数据流结束信号
  - INPUT_CLOSED: 输入关闭
  - ERROR: 错误事件（项目中常过滤超时类噪声）
- 发送数据用 send_output(output_id, arrow_array, metadata)。

### 2.3 数据格式

- Dora 节点间消息核心是 Apache Arrow。
- 常见发送内容:
  - pa.array([标量或字符串])
  - pa.array(numpy_array.ravel())
  - 带 metadata 的结构化消息
- metadata 在本项目中承担轻协议作用（encoding, width, height, sample_rate, request_id, action_type 等）。

## 3. 已验证 Demo 架构结论（供后续复用）

### 3.1 主链路

- 语音链: microphone -> vad -> whisper -> state_machine
- 视觉链: camera -> qwen-vl -> parse_bbox -> box-to-pose -> state_machine
- 执行链: state_machine -> rm65 -> state_machine(arm response)
- 底盘链: state_machine(move_command) -> udp-bridge -> chassis_ready -> state_machine

### 3.2 状态机职责

- 负责任务编排与状态切换。
- 接收语音触发，发出底盘移动指令。
- 底盘到位后触发 VLM 识别提示。
- 收到 pose 后发机械臂抓取。
- 通过 request_id + action_type 做请求响应匹配，避免旧响应误触发。
- 抓取完成后发送 finish 给底盘链路。

### 3.3 底盘通信闭环

- move_command=start: udp-bridge 向底盘发 start，并等待 stop。
- 收到 stop: udp-bridge 发布 chassis_ready 给状态机。
- 流程完成后: 状态机通过 move_command=finish 通知底盘后续动作。

## 4. 开发规范（Det_Single_Robot 生效）

### 4.1 文档规范

- 本文档是唯一长期上下文主索引。
- 每次代码变更后，必须在变更日志中追加:
  - 变更时间
  - 变更目的
  - 修改文件
  - 行为变化
  - 验证方式与结果
  - 未决问题

### 4.2 Dora 代码规范

- 明确输入输出命名，避免 output id 与 dataflow 映射不一致。
- metadata 字段命名保持稳定，作为跨节点契约的一部分。
- 对异步响应链路使用关联键（如 request_id）。
- 事件循环中避免长阻塞，必要时使用短超时或后台线程。
- 对外部设备节点（相机、底盘、机械臂）必须有错误日志和兜底分支。

### 4.3 环境规范

- 开发中可在 Windows 编写代码，但部署与联调标准以 Ubuntu 为准。
- 涉及 Linux 设备能力（如 pw-record、特定驱动）要在日志中标明平台依赖。
- 模型路径、设备 IP、端口号统一放 env 配置，减少硬编码。

## 5. Ubuntu 切换注意事项

- 检查 dora-cli 与 dora-rs python 包版本一致性。
- 执行 dora build dataflow.yml 安装节点依赖。
- 再执行 dora up 与 dora start 或 dora run。
- 检查以下资源可用性:
  - 麦克风采集后端
  - 相机驱动与深度流配置
  - 机械臂网络连通
  - 底盘 UDP 端口映射
  - 本地模型路径存在且完整

## 6. 变更日志（持续追加）

### [2026-03-10] 初始化文档

- 目的: 建立 Dora 长期上下文管理机制，作为后续任务无缝衔接入口。
- 产出: 创建本文件，沉淀 Dora 工作机制、Demo 架构验证结论、开发规范与日志模板。
- 当前状态: 可作为后续 Det_Single_Robot 工作基线。

## 7. 记录模板（复制后追加）

### [YYYY-MM-DD] 变更标题

- 需求背景:
- 目标:
- 修改文件:
- 关键改动:
- 行为变化:
- 验证步骤:
- 验证结果:
- 风险与待办:

## 8. 新任务定义（阀门管网巡检）

更新时间: 2026-03-11

### 8.1 任务边界

- 仅负责机械臂系统，不负责底盘自驾系统。
- 底盘持续移动巡检；当检测到阀门泄露并定位到阀门编号后，底盘自主前往对应停车点。
- 底盘停车后通过 UDP JSON 数据包通知机械臂系统开始作业。

### 8.2 底盘 -> 机械臂输入契约（当前约定）

- 协议: UDP
- 数据格式: JSON
- 必含信息:
  - 停车就绪信号（可开始作业）
  - 目标阀门编号
  - 对应阀门的机械臂初始化关节角（用于让末端相机直接看到阀门）

### 8.3 机械臂作业流程（当前理解）

1. 接收底盘停车数据包。
2. 机械臂先移动到该阀门的固定初始化关节角。
3. 相机采集图像并触发大模型识别阀门框。
4. 坐标转换节点执行深度值滤波与选取，并通过手眼矩阵转换到机械臂工作坐标系。
5. 驱动机械臂到目标位姿，关闭夹爪并执行旋转动作拧紧阀门。
6. 回收机械臂到安全位。
7. 通过 UDP 回传底盘“作业完成”，等待下一次任务。

### 8.4 候选节点（用户提出）

- dora-udp-bridge: 底盘通信与机械臂系统转发桥接
- dora-camera: 末端或工作相机采集
- dora-qwen: 视觉大模型识别
- dora-rm63B: 睿尔曼 RM63B 六轴机械臂控制
- dora-box-to-pose: 框到三维位姿转换

### 8.5 架构建议

- 建议新增 state_machine 节点。
- 原因:
  - 任务是多阶段串行控制（停车确认 -> 初始化姿态 -> 识别 -> 位姿 -> 执行 -> 回收 -> 回执），天然适合显式状态机。
  - 需要处理异常分支（识别失败、深度无效、机械臂执行失败、通信超时）与重试策略。
  - 需要请求-响应关联（task_id/request_id）避免历史响应污染当前任务。
  - 后续阀门数量增加、动作策略变化时，状态机可保持流程可维护性。

## 9. 变更日志（新增）

### [2026-03-11] 阀门巡检任务需求澄清

- 需求背景: 新任务切换到阀门管网巡检，机械臂侧基于 Dora 重建流程。
- 目标: 固化任务边界、节点候选与执行时序，形成后续实现基线。
- 修改文件: Det_Single_Robot/CONTEXT_DORA.md
- 关键改动: 新增阀门任务定义、UDP JSON 输入契约、机械臂作业步骤、节点建议与状态机建议。
- 行为变化: 文档从 Demo 学习记录扩展为生产任务方案入口。
- 验证步骤: 与用户口述需求逐项对照并写入结构化条目。
- 验证结果: 已完成首版需求固化，可直接用于下一步 dataflow 与节点脚手架设计。
- 风险与待办: UDP JSON 字段规范、任务 ID 机制、RM63B 动作接口与旋拧策略细节待下一轮确认。

### [2026-03-11] Dora 节点脚手架初始化（可 dora build）

- 需求背景: 基于阀门巡检流程，先搭建可运行的 Dora 节点骨架和 dataflow。
- 目标: 形成后续替换真实相机/VLM/RM63B SDK 的最小闭环工程底座。
- 修改文件:
  - Det_Single_Robot/dataflow.yml
  - Det_Single_Robot/python_nodes/dora-udp-bridge/pyproject.toml
  - Det_Single_Robot/python_nodes/dora-udp-bridge/dora_udp_bridge/main.py
  - Det_Single_Robot/python_nodes/dora-camera/pyproject.toml
  - Det_Single_Robot/python_nodes/dora-camera/dora_camera/main.py
  - Det_Single_Robot/python_nodes/dora-qwen/pyproject.toml
  - Det_Single_Robot/python_nodes/dora-qwen/dora_qwen/main.py
  - Det_Single_Robot/python_nodes/dora-box-to-pose/pyproject.toml
  - Det_Single_Robot/python_nodes/dora-box-to-pose/dora_box_to_pose/main.py
  - Det_Single_Robot/python_nodes/dora-rm63b/pyproject.toml
  - Det_Single_Robot/python_nodes/dora-rm63b/dora_rm63b/main.py
  - Det_Single_Robot/python_nodes/dora-state-machine/pyproject.toml
  - Det_Single_Robot/python_nodes/dora-state-machine/dora_state_machine/main.py
- 关键改动:
  - 建立 6 节点拓扑: udp-bridge/camera/qwen/box-to-pose/rm63b/state-machine。
  - 每个节点均采用 pyproject.toml + project.scripts 方式，支持 dora build dataflow.yml 统一部署。
  - 状态机实现了基础流程编排与 request_id 匹配机制。
  - 当前实现使用占位逻辑模拟相机、识别和机械臂反馈，便于先跑通链路。
- 行为变化: Det_Single_Robot 从文档阶段进入可执行脚手架阶段。
- 验证步骤: 对 Det_Single_Robot 范围执行语法/问题检查。
- 验证结果: 无静态错误。
- 风险与待办:
  - 需要下一步固化 UDP JSON 协议字段（ready/task_id/valve_id/init_joint/回执码）。
  - 需要接入真实相机与 RM63B SDK，并确定旋拧动作参数与安全限位。
  - 需要补充失败重试、超时与急停策略。

### [2026-03-11] dataflow 输出字段修复

- 需求背景: 用户询问状态机到机械臂的三路输出含义。
- 目标: 修复 state_machine 输出声明与 rm63b 输入契约不一致问题。
- 修改文件:
  - Det_Single_Robot/dataflow.yml
  - Det_Single_Robot/CONTEXT_DORA.md
- 关键改动: 将 state_machine.outputs 中重复的 arm_target_pose 修正为 arm_action。
- 行为变化: 机械臂三路输入语义完整（初始化关节、目标位姿、动作指令）。
- 验证步骤: 对照 dora-rm63b 输入定义核对 dataflow 字段。
- 验证结果: 字段一一对应。
- 风险与待办: 后续需固化 arm_action 枚举（rotate_close/recover 等）与失败码规范。

### [2026-03-11] 新增 dora-rerun 可视化节点

- 需求背景: 需要在主工程中实时可视化摄像头图像与 bounding box。
- 目标: 增加可直接接入 dataflow 的 Rerun 节点。
- 修改文件:
  - Det_Single_Robot/python_nodes/dora-rerun/pyproject.toml
  - Det_Single_Robot/python_nodes/dora-rerun/dora_rerun/main.py
  - Det_Single_Robot/python_nodes/dora-rerun/dora_rerun/__init__.py
  - Det_Single_Robot/dataflow.yml
  - Det_Single_Robot/CONTEXT_DORA.md
- 关键改动:
  - 新建 dora-rerun 包，提供 dora-rerun 入口命令。
  - 订阅 camera_image 与 boxes2d，并在 Rerun 中叠加渲染框。
  - dataflow 接入节点输入: dora-camera/image_depth 与 dora-qwen/bbox。
- 行为变化: 当前骨架具备图像与框可视化能力，便于后续调参与联调。
- 验证步骤: 语法与工程问题扫描。
- 验证结果: 无静态错误。
- 风险与待办: 真实 VLM 返回多类别时需把标签透传到 Rerun（当前默认 label=valve）。

### [2026-03-14] 阀门对齐与抓取方案定稿（可实施）

- 需求背景: 对“阀门辐条对齐 + 抓取”流程进行最终技术定稿，避免理解偏差后再开发。
- 目标: 固化眼在手上场景下的几何计算、机械臂执行语义和状态机时序。
- 修改文件:
  - Det_Single_Robot/CONTEXT_DORA.md
- 关键结论:
  - 相机安装方式确认: 眼在手上（Eye-in-Hand）。
  - 对齐阶段采用一次性几何求解，不允许通过在线试凑判断顺逆方向。
  - 重拍的角色是残差校正，不是方向判别。
  - ALIGN_WRIST 阶段必须约束为仅末端关节旋转（不允许整臂平移）。

- 算法与执行链路（定稿）:
  1) 状态机触发视觉识别，qwen 输出 bbox。
  2) box-to-pose 接收 bbox + depth (+ 建议增加 rgb 输入)，估计阀门中心、法向、目标辐条方向。
  3) 在相机坐标系计算有符号对齐角 delta:
     delta = atan2(n_cam · (g_cam × s_cam), g_cam · s_cam)
     其中 n_cam 为阀门面法向，g_cam 为夹爪方向在相机系投影，s_cam 为目标辐条方向。
  4) 通过手眼关系把几何结果转换为末端姿态语义，再映射为机械臂可执行关节增量 delta_q6。
  5) 状态机下发 ALIGN_WRIST，仅执行末端关节旋转。
  6) 机械臂反馈完成后，状态机触发第二次识别（重拍）。
  7) box-to-pose 在新视角下输出最终抓取位姿 grasp_pose（xyzrpy/base）。
  8) 状态机下发抓取与旋拧动作，完成后回收并通过 udp-bridge 回执底盘。

- 手眼矩阵与厂家语义映射的职责边界:
  - 手眼矩阵: 解决“几何上应该到哪里、应该朝哪里”。
  - 厂家语义映射: 解决“API 怎么执行、哪个轴、正负号、限位、单位”。
  - 结论: 两者串联，缺一不可。

- 关于 delta 与 delta_q6:
  - delta: 相机/任务几何语义中的有符号旋转角。
  - delta_q6: 可直接用于机械臂执行的末端关节角增量（需完成符号、比例、单位和限位映射）。
  - 仅在安装轴近似共线且误差很小时，可近似认为 delta_q6 ≈ delta。
  - 重要澄清: 手眼矩阵不是“角度放大器”，其本质是刚体旋转/位姿变换。
    - 旋转变换通常保持角度量级，不负责执行器齿比或厂家轴定义映射。
    - delta 到 delta_q6 的差异主要来自轴投影、关节约束和厂家控制语义，而非手眼矩阵本身“放大角度”。

- 已确认可用的 RM 接口能力（来自工作区 SDK 封装）:
  - 关节步进: rm_set_joint_step（适合 ALIGN_WRIST 的末端轴增量旋转）。
  - 关节目标: rm_get_joint_degree + rm_movej（先读当前角再发绝对目标角）。
  - 也支持姿态步进/偏移: rm_set_ort_step、rm_movel_offset（需谨慎避免整臂联动）。

- 偏差核对结果:
  - 当前讨论已对齐，无关键偏差。
  - 可进入实现阶段。

- 实施前仅剩待确认项:
  - RM63B 末端关节轴号与正方向参数（建议固化为配置项，不硬编码）。
  - align_cmd / grasp_pose / arm_feedback 字段协议（task_id、request_id、stage、error_code）。
  - 视觉阈值与残差阈值（如 |delta_res| <= 3° 才进入抓取）。

### [2026-03-14] 角度映射边界与编码确认清单

- 需求背景: 用户重点担忧 delta 到机械臂执行角的可信性与后续实现遗漏。
- 目标: 固化“手眼矩阵能做什么/不能做什么”以及编码时必须逐项确认的点。
- 修改文件:
  - Det_Single_Robot/CONTEXT_DORA.md
- 核心结论:
  - 手眼矩阵负责几何坐标变换，不负责厂家执行语义。
  - 厂家语义映射（轴号、正负方向、单位、限位）不能由手眼矩阵替代。
  - 六轴 RM63B 通常末端旋转为第6轴，但必须以机型实测与 SDK 参数为准。
- 编码前必须确认清单:
  1) 末端旋转轴确认: 实机确认 wrist 轴号（预期J6）与正方向。
  2) 单位统一: box-to-pose 输出角度单位与 RM API 输入单位统一（建议内部弧度、下发前转度）。
  3) 关节限位: 读取并检查 wrist 轴软限位，超限直接拒绝执行。
  4) 执行模式: ALIGN_WRIST 阶段仅允许关节步进/关节目标，不允许笛卡尔平移。
  5) 反馈校验: 执行后读取当前关节角，验证仅末端轴变化在阈值内。
  6) 时间同步: 识别结果需绑定 request_id/frame_id，避免旧帧旧框串入新动作。
  7) 失败策略: 对齐失败、视觉低置信度、超限、超时都要回到安全位并回执错误码。
- 行为变化: 文档新增可执行级别的落地检查项，降低实现阶段偏差风险。
- 验证步骤: 结合用户疑问与现有 SDK 接口能力逐项核对。
- 验证结果: 已纳入实施基线。
- 风险与待办: 具体阈值（角度/时间/置信度）和错误码表需实现前最终拍板。

### [2026-03-14] 阀门旋拧控制与防碰撞策略（实施约束）

- 需求背景: 需要明确“拧紧/拧松方向控制、到位判定、碰撞后恢复”的工程方案。
- 目标: 避免以“进入碰撞协议”作为常态判停方式，降低设备风险并保证状态机可持续运行。
- 修改文件:
  - Det_Single_Robot/CONTEXT_DORA.md

- 方向与任务语义约定:
  - 状态机必须预留旋拧方向索引，不可写死仅拧紧。
  - 建议任务字段:
    - valve_action: tighten | loosen
    - rotate_dir: ccw | cw（默认 tighten=ccw，可配置覆盖）
    - rotate_target_deg: 目标角度（可空）
  - 实际方向执行以 RM63B 轴向映射参数为准（axis_sign 配置）。

- 关键结论:
  - 不建议把“碰撞触发”作为拧紧到位判定主逻辑。
  - 频繁进入碰撞/急停会导致任务中断、恢复复杂、并可能增加机构与减速器负担。
  - 推荐采用“受限旋拧 + 多信号到位判定 + 安全退出”的方式。

- 推荐到位判定（从优到次）:
  1) 角度到位: 达到目标累计旋角（若工艺已知）。
  2) 力/扭矩到位: 六维力/一维力或关节负载达到阈值并持续稳定短时窗。
  3) 速度衰减到位: 指令持续但末端轴速度接近0且角增量趋近0。
  4) 时间与步数上限: 防止长时间硬拧。

- 旋拧执行建议:
  - 使用末端轴增量方式分段旋转（小步进），每步后做状态采样。
  - 每步限制角度、速度和最大累计角度。
  - 每步检查异常（过流/超力/通信超时）并可安全回退。

- 状态机新增阶段建议:
  1) ALIGN_WRIST
  2) APPROACH_GRASP
  3) CLOSE_GRIPPER
  4) ROTATE_VALVE_EXEC
  5) ROTATE_VALVE_EVAL
  6) RECOVER
  7) REPORT_DONE
  8) ERROR_RECOVERY

- 错误恢复流程（必须实现）:
  - 轻故障: pause/continue 或 slow_stop 后重试。
  - 中故障: clear_system_err / clear_joint_err 后回初始位。
  - 重故障: power cycle（断上电）仅在人工确认策略下允许，状态机置为 FATAL 并拒绝自动继续。
  - 无论何种故障，必须回执底盘失败状态与错误码，不可静默。

- 已核实可用接口（RM SDK 封装中存在）:
  - 碰撞等级: rm_set_collision_state / rm_get_collision_stage
  - 急停与暂停继续: rm_set_arm_stop / rm_set_arm_pause / rm_set_arm_continue / rm_set_arm_slow_stop
  - 错误清理: rm_clear_system_err / rm_set_joint_clear_err
  - 力控相关: rm_get_force_data / rm_set_force_position / rm_force_position_move_*
  - 上下电: rm_set_arm_power / rm_get_arm_power_state

- 实施时与用户确认项:
  1) tighten 与 loosen 的工艺方向定义是否全场景固定。
  2) 每类阀门的最大旋角、最大步数、速度上限。
  3) 到位判定优先级（角度优先 or 力阈值优先）。
  4) 碰撞触发后是否允许自动恢复，还是必须人工复位。

- 行为变化: 文档增加旋拧阶段安全约束与恢复策略，作为编码硬约束。
- 验证步骤: 对照用户风险点与 SDK 接口能力逐项落表。
- 验证结果: 可作为实现阶段的安全基线。
- 风险与待办: 阈值与错误码表需在联调前最终拍板。

### [2026-03-14] 旋拧实时监控判定方案（边执行边判断）

- 需求背景: 用户担心“步结束后再读取”时延过大，导致已经触发碰撞保护才完成判定。
- 目标: 将旋拧控制改为实时闭环监控，不依赖步结束阻塞查询。
- 修改文件:
  - Det_Single_Robot/CONTEXT_DORA.md

- 核心原则:
  - 小步进只是动作颗粒度，不是判定时机。
  - 判定必须在运动过程中连续执行（5~20ms 周期），触发条件后立即 slow_stop。
  - 碰撞协议是最后保护层，不应作为常态停机逻辑。

- 推荐执行架构（双环）:
  1) 命令环: 连续下发末端旋转增量（可大步快拧，接近阻力后自动减小步长）。
  2) 监控环: 实时读取状态并做窗口判定（角增量/速度/电流/力）。
  3) 制动环: 命中到位前兆即 rm_set_arm_slow_stop，异常则 rm_set_arm_stop。

- 为什么“阀门很松”也不会慢:
  - 采用自适应步长与速度：低负载阶段快拧，高负载阶段精拧。
  - 到位前兆出现才降速，不是全程小步慢速。

- 传感器与信号优先级:
  1) 必选: 关节状态（位置/速度）+ 关节电流（J6 为重点）。
  2) 可选增强: 六维力/一维力（若当前 RM63B 版本支持）。
  3) 不建议仅靠单一电流阈值：需要与角速度/角增量联合判定，降低误判。

- 力传感器支持状态（必须记录）:
  - 当前尚未确认用户 RM63B 具体硬件版本是否支持力传感读取。
  - 若 force_coordinate = -1 或接口返回不支持，则降级为“电流+运动学”判定链路。
  - 待办: 联调前先完成 force capability probe，并把结果写入本文件。

- 到位判定建议（无固定工艺角场景）:
  - 使用滑动窗口（例如最近 N 帧）联合判定：
    - |dtheta_actual| 持续很小
    - |omega_j6| 持续很小
    - I_j6 持续高于基线阈值
    - 若可用则 |Mz| 或轴向力持续升高
  - 满足联合条件后主动 slow_stop，标记 tighten_done。

- 推荐 API 清单（按功能分组）:
  - 实时上报与回调:
    - rm_set_realtime_push
    - rm_get_realtime_push
    - rm_realtime_arm_state_call_back
  - 运动指令:
    - rm_movej_canfd（高频透传）
    - rm_set_joint_step（低频步进备选）
  - 运行中监控:
    - rm_get_current_arm_state
    - rm_get_current_joint_current
    - rm_get_force_data（硬件支持时）
  - 制动与恢复:
    - rm_set_arm_slow_stop
    - rm_set_arm_stop
    - rm_set_arm_pause / rm_set_arm_continue
    - rm_clear_system_err / rm_set_joint_clear_err
  - 保护与配置:
    - rm_set_collision_state / rm_get_collision_stage
    - rm_get_arm_power_state / rm_set_arm_power

- 行为变化: 从“步结束判定”改为“运行中连续判定”，降低触发碰撞保护概率。
- 验证步骤: 联调时记录时序日志（命令时间戳/状态帧时间戳/停机触发原因）。
- 验证结果: 方案可落地，待硬件能力确认后收敛阈值。
- 风险与待办: 力传感能力与 UDP 上报稳定性需先做实机压测。

### [2026-03-14] 代码骨架更新：笛卡尔接近 + 抓紧 + 旋拧 + 恢复

- 需求背景: 用户要求先落代码骨架，并明确机械臂需要先移动到辐条位置再夹紧旋拧。
- 目标: 在不接入真实硬件控制前，先打通动作顺序与协议链。
- 修改文件:
  - Det_Single_Robot/python_nodes/dora-rm63b/dora_rm63b/main.py
  - Det_Single_Robot/python_nodes/dora-state-machine/dora_state_machine/main.py

- 本次实现:
  - rm63b 节点新增控制骨架类 RM63BControllerSkeleton。
  - arm_action 新增 align_wrist，并由状态机先下发末端旋转对齐。
  - arm_target_pose 显式作为“笛卡尔接近辐条位”入口（move_to_spoke_pose_cartesian）。
  - arm_action 分解为 align_wrist / close_gripper / rotate_valve / recover 四类动作。
  - 状态机动作链改为:
    1) init_pose
    2) align_wrist（末端旋转对齐辐条）
    3) approach_pose（笛卡尔）
    4) close_gripper
    5) rotate_valve（含实时拧紧判定）
    6) recover

- 设计说明:
  - “移动到辐条处”优先使用笛卡尔空间控制（rm_movel 或 rm_movej_p），更符合位姿目标语义。
  - 对齐阶段与接近阶段解耦：先末端旋转对齐，再执行笛卡尔接近，减少贴近目标时姿态联动风险。
  - 旋拧阶段保留实时监控占位，后续接入双环控制与阈值参数。

- 当前协议补充（临时，待最终冻结）:
  - valve_pose 前6维: [x, y, z, rx, ry, rz] 作为笛卡尔接近位姿。
  - valve_pose 第7维: align_delta_deg（末端对齐角，单位度）。
  - 若第7维缺失，则按 0 度处理并继续流程。

- 风险与待办:
  - 尚未接入真实 RM SDK 调用，当前为行为骨架与日志占位。
  - 需联调确认 pose 单位、坐标系、夹爪力阈值与旋拧停止阈值。

### [2026-03-14] 协议拆分：对齐角与抓取位姿双输出（避免混淆）

- 需求背景: 用户要求 box-to-pose 将“旋转对齐角”和“抓取坐标”拆成两个 outputs，避免单通道混淆语义。
- 目标: 数据流与状态机按双输入汇合，先对齐再接近。
- 修改文件:
  - Det_Single_Robot/dataflow.yml
  - Det_Single_Robot/python_nodes/dora-box-to-pose/dora_box_to_pose/main.py
  - Det_Single_Robot/python_nodes/dora-state-machine/dora_state_machine/main.py

- 本次实现:
  - dataflow 中 dora-box-to-pose 输出从 valve_pose 拆分为:
    - align_cmd
    - grasp_pose
  - state_machine 输入改为订阅 align_cmd + grasp_pose，不再直接读 valve_pose。
  - state_machine 增加双输入汇合逻辑：仅当对齐角和抓取位姿都就绪后，才下发 align_wrist。
  - 为兼容当前触发时序，允许在 WAIT_INIT_DONE 阶段先缓存视觉结果，待 init_pose 成功后再消费。

- 当前占位说明:
  - align_cmd 暂时输出 0.0 deg（待 box-to-pose 接入真实辐条角估计）。
  - grasp_pose 输出仍为 xyzrpy 六维。

- 行为变化: 对齐语义与抓取语义从单输出耦合改为双输出解耦。
- 验证步骤: 检查 dataflow 连接、状态机事件分支、字段长度约束。
- 验证结果: 骨架协议已切换为双输出双输入。
- 风险与待办: align_cmd 的真实估计模型与置信度字段待补充。

### [2026-03-14] 状态机闭环更新：对齐重拍循环 + 抓取二次拍摄

- 需求背景: 用户要求流程明确为“初始化后先对齐辐条，旋转后重拍，直到对齐通过，再输出最终抓取位姿”。
- 目标: 将流程从单次对齐改为闭环对齐，并把抓取位姿锁定到最后一次对齐后的视角。
- 修改文件:
  - Det_Single_Robot/python_nodes/dora-state-machine/dora_state_machine/main.py
  - Det_Single_Robot/python_nodes/dora-qwen/dora_qwen/main.py
  - Det_Single_Robot/python_nodes/dora-box-to-pose/dora_box_to_pose/main.py

- 本次实现:
  - state_machine 改为双阶段视觉触发:
    1) init_pose 成功后触发 stage=align
    2) align_wrist 执行后再次触发 stage=align（闭环）
    3) 当 |align_delta_deg| <= ALIGN_DONE_DEG 后触发 stage=grasp
  - qwen 将 vision_trigger.stage 透传到 bbox metadata 的 vision_stage 字段。
  - box-to-pose 按 vision_stage 分流:
    - align 阶段仅输出 align_cmd
    - grasp 阶段仅输出 grasp_pose

- 关键阈值:
  - ALIGN_DONE_DEG（环境变量，默认 3.0 度）用于判定是否结束对齐循环。

- 行为变化:
  - 现在抓取位姿来自“最后一次对齐后”的视觉帧，不再与对齐估计混发。
  - 流程变为: init -> align loop -> grasp -> approach -> close_gripper -> rotate_valve -> recover。

- 验证步骤: 检查状态分支是否存在 WAIT_ALIGN_DATA / WAIT_ALIGN_DONE / WAIT_GRASP_POSE 转换。
- 验证结果: 代码骨架已具备闭环对齐语义。
- 风险与待办:
  - 当前 align_delta_deg 仍为占位近似（需替换为真实辐条方向估计）。
  - 需补充对齐循环最大次数与超时保护，防止长期抖动。

### [2026-03-14] 项目总回顾与实施约束基线（冻结版草案）

- 需求背景: 需要将“最终目标、核心流程、节点职责、已改动与待实现”做一次统一对齐，避免后续开发语义漂移。
- 目标: 形成可执行的单一基线文档，作为下一阶段实现与联调标准。
- 修改文件:
  - Det_Single_Robot/CONTEXT_DORA.md

- 项目最终目的（当前冻结）:
  - 接收底盘停车任务（task_packet）后，机械臂完成阀门辐条对齐、接近抓取、旋拧判定与复位，并回执执行结果。
  - 关键工艺语义: 抓取位姿必须来自“最后一次对齐完成后的视角”，不得使用早期帧直接抓取。

- 唯一标准工作流（当前）:
  1) state_machine 收到 task_packet，先下发 init_joint_cmd。
  2) rm63b 返回 init_pose 成功后，触发 vision_trigger(stage=align)。
  3) qwen 输出 bbox（含 vision_stage=align）。
  4) box-to-pose 在 align 阶段仅输出 align_cmd。
  5) state_machine 判定:
     - 若 |align_delta_deg| > ALIGN_DONE_DEG: 下发 align_wrist，完成后再次触发 stage=align。
     - 若 |align_delta_deg| <= ALIGN_DONE_DEG: 触发 vision_trigger(stage=grasp)。
  6) qwen 输出 bbox（vision_stage=grasp）。
  7) box-to-pose 在 grasp 阶段仅输出 grasp_pose。
  8) state_machine 下发 arm_target_pose（approach_pose）-> close_gripper -> rotate_valve -> recover。
  9) rm63b 全部完成后，state_machine 通过 bridge_reply 回执底盘。

- dataflow 与协议约束（必须遵守）:
  - dora-box-to-pose.outputs 只允许: align_cmd, grasp_pose。
  - state_machine.inputs 必须订阅: align_cmd, grasp_pose（不再使用 valve_pose）。
  - vision_trigger 必须携带 stage 字段（align/grasp）。
  - bbox metadata 必须透传 vision_stage，供 box-to-pose 分流。
  - arm_action 枚举当前冻结为: align_wrist, close_gripper, rotate_valve, recover。

- 节点级约束与注意事项:
  - dora-udp-bridge:
    - 入站 JSON 最低字段校验: ready/parked, valve_id, init_joint。
    - bridge_reply 必须带 task_id、status、message，不可仅日志不回执。
  - dora-camera:
    - 深度与图像时间应可追踪（后续建议补 frame_id/timestamp 元数据）。
    - focal/resolution 必须与真实相机内参一致后再联调。
  - dora-qwen:
    - 必须保留 vision_stage 透传。
    - 后续应输出 bbox 置信度与类别标签，避免误框进入几何链。
  - dora-box-to-pose:
    - align 阶段只出 align_cmd，grasp 阶段只出 grasp_pose，禁止混发。
    - 当前 align_delta_deg 为占位估计，必须替换为三辐条方向几何角算法。
    - 输出需补 confidence 与 frame_id，便于状态机门控与追踪。
  - state_machine:
    - 对齐闭环必须有最大轮次与总超时保护（当前待补）。
    - request_id 匹配必须严格，防止旧反馈污染当前流程。
    - 仅在对齐通过后允许进入 grasp/approach。
  - dora-rm63b:
    - ALIGN_WRIST 只允许末端轴旋转，不允许笛卡尔平移联动。
    - APPROACH 必须采用笛卡尔位姿控制（rm_movel/rm_movej_p）。
    - ROTATE_VALVE 采用实时监控判定，碰撞协议仅兜底。
  - dora-rerun:
    - 当前只显示 bbox，后续建议增加 stage 叠字与对齐角可视化，便于调参。

- 已完成对齐项:
  - 双输出拆分（align_cmd + grasp_pose）已落地。
  - 对齐闭环（align 重拍循环）已落地。
  - stage 语义（vision_trigger.stage -> bbox.vision_stage）已打通。

- 未完成但已确认方向:
  - 三辐条真实几何角估计（替换占位 align_delta_deg）。
  - 对齐闭环最大轮次/超时/失败码。
  - grasp_pose 到 approach_pose 的最终坐标系与旋转语义确认（含单位与轴定义）。
  - rm63b 真实 SDK 动作接入与实时监控阈值参数化。

- 历史条目兼容说明:
  - 本文件早前“valve_pose 第7维为 align_delta_deg”的临时方案已被“双输出拆分方案”取代。
  - 若文档中仍出现 valve_pose 语义，均以本节为准执行。

- 待用户最终确认清单（实施前）:
  1) 对齐通过阈值 ALIGN_DONE_DEG 默认 3.0 度是否接受。
  2) 对齐闭环最大次数（建议 5）与总超时（建议 8s）是否接受。
  3) rotate_valve 的默认方向定义（tighten/loosen 对应 cw/ccw）是否冻结。
  4) grasp_pose 是否由 state_machine 进行二次坐标变换，还是由 box-to-pose 直接输出 base 下 approach_pose。

- 行为变化: 文档从“增量记录”升级为“可执行基线 + 节点约束清单”。
- 验证步骤: 对照当前 dataflow 与各节点主入口实现逐项核对。
- 验证结果: 已形成统一基线，可直接驱动下一阶段实现。
- 风险与待办: 若上述确认项变更，需要同步更新 dataflow 协议与状态机门控逻辑。

### [2026-03-14] 实现进展：最少旋转辐条估计 + 标定矩阵映射

- 需求背景: 用户要求从 box-to-pose 实现最少旋转量辐条识别，并在状态机中通过标定矩阵映射为末端旋转角。
- 目标: 打通“align_cmd(相机语义角) -> align_wrist_deg(执行语义角)”链路。
- 修改文件:
  - Det_Single_Robot/dataflow.yml
  - Det_Single_Robot/python_nodes/dora-box-to-pose/dora_box_to_pose/main.py
  - Det_Single_Robot/python_nodes/dora-box-to-pose/pyproject.toml
  - Det_Single_Robot/python_nodes/dora-state-machine/dora_state_machine/main.py
  - Det_Single_Robot/python_nodes/dora-rm63b/dora_rm63b/main.py

- 本次实现:
  - dataflow 为 box-to-pose 新增 image_depth 输入（用于在 bbox ROI 内估计辐条方向）。
  - box-to-pose:
    - 在 align 阶段使用 ROI 线段检测（Hough）估计辐条方向。
    - 对每条候选线构造三辐条家族角（+60/+120），选择 |delta| 最小者作为最少旋转方案。
    - 输出 align_cmd 数值（deg）并附带 confidence/method 元数据。
    - 若图像不可用或检测失败，回退到中心偏差近似角并降低置信度。
  - state_machine:
    - 新增标定旋转矩阵映射函数，将相机角 align_delta_deg 映射为末端执行角 align_wrist_deg。
    - 映射参数可由环境变量配置（ALIGN_CAM_TO_WRIST_ROT/ALIGN_CAM_AXIS/ALIGN_WRIST_AXIS/ALIGN_SIGN）。
    - 新增置信度门控（ALIGN_MIN_CONF），低置信度时继续 align 重拍。
  - rm63b:
    - align_wrist 优先消费 align_wrist_deg；缺失时回退 align_delta_deg。

- 关键环境变量（新增）:
  - ALIGN_DONE_DEG: 对齐结束阈值（默认 3.0）
  - ALIGN_MIN_CONF: 最低对齐置信度（默认 0.25）
  - ALIGN_CAM_TO_WRIST_ROT: 3x3 旋转矩阵（9个逗号分隔值，默认单位阵）
  - ALIGN_CAM_AXIS: 相机对齐轴（默认 0,0,1）
  - ALIGN_WRIST_AXIS: 末端旋转轴（默认 0,0,1）
  - ALIGN_SIGN: 厂家正方向符号（默认 1.0）
  - ALIGN_MAX_STEP_DEG: 单次对齐最大步长（默认 25.0）

- 行为变化:
  - align_cmd 不再仅是中心偏差常量映射，而是优先基于 ROI 线段估计的最少旋转角。
  - 状态机不再直接透传相机角，而是输出映射后的 align_wrist_deg 供机械臂执行。

- 验证步骤:
  - 检查 align 阶段输出 metadata 是否包含 confidence/method。
  - 检查 arm_action=align_wrist metadata 是否包含 align_wrist_deg。
  - 检查低置信度时是否触发继续重拍而非直接进入 grasp。

- 验证结果:
  - 算法与映射链路已实现到可运行骨架。

- 风险与待办:
  - 当前线段法仍是工程近似，尚未引入实例分割/关键点模型保证复杂光照下稳定性。
  - 标定矩阵映射依赖实机参数，需联调校正 ALIGN_SIGN 与轴向定义。

### [2026-03-14] 执行语义强约束：禁止机械臂直接执行相机角

- 需求背景: 用户强调机械臂节点不应执行相机视角角度（align_delta_deg），否则语义错误。
- 目标: 强制 rm63b 仅接受状态机映射后的执行角 align_wrist_deg。
- 修改文件:
  - Det_Single_Robot/python_nodes/dora-rm63b/dora_rm63b/main.py
  - Det_Single_Robot/CONTEXT_DORA.md

- 本次实现:
  - rm63b 的 align_wrist 分支移除对 align_delta_deg 的回退。
  - 若 metadata 缺失 align_wrist_deg，直接返回失败并中断该次动作。

- 约束声明（冻结）:
  - align_delta_deg: 相机语义角，仅用于状态机内部映射与调试，不可直接执行。
  - align_wrist_deg: 机械臂执行语义角，rm63b 仅允许执行该字段。

- 行为变化: 防止因字段缺失而误执行错误坐标系角度。
- 验证步骤: 检查 rm63b align_wrist 分支是否仍存在 align_delta_deg 回退路径。
- 验证结果: 已移除回退路径。
- 风险与待办: 需保证 state_machine 始终产出 align_wrist_deg（当前已实现）。

### [2026-03-17] 全量回顾与真实性核对（跨目录）

- 需求背景: 需要回顾本文件全部历史条目，并结合真实代码核对“已实现/待实现”边界，避免后续开发基于过期认知。
- 目标: 明确主工程与辅助工程的职责分层，形成下一阶段可直接执行的真实基线。
- 修改文件:
  - Det_Single_Robot/CONTEXT_DORA.md

- 文件分布与职责边界（已核对）:
  - 主工程: Det_Single_Robot
    - 负责阀门任务的 Dora 拓扑与节点骨架（udp-bridge/camera/qwen/box-to-pose/rm63b/state-machine/rerun）。
    - 关键文件: Det_Single_Robot/dataflow.yml 及各 python_nodes/*/main.py。
  - 标定工程: hand_eye_calibration_gemini335_gen72
    - 负责手眼标定数据采集与 AX=XB 求解（collect_data.py、compute_in_hand.py、compute_to_hand.py）。
    - 与主工程当前关系: 提供标定能力与参数来源，不直接挂载在 Det_Single_Robot dataflow。
  - 相机 SDK: pyorbbecsdk
    - 负责 Orbbec Python 绑定与底层设备接口。
    - 与主工程当前关系: Det_Single_Robot 目录下相机节点仍是模拟实现；历史系统中的 python_nodes/dora-camera 使用 pyorbbecsdk 实机采流。
  - 历史语音工程: 仓库根目录 python_nodes
    - 负责 microphone/vad/whisper/qwen2.5-vl/rm65/udp-bridge 等语音交互链路。
    - 用途: 学习 Dora 工作方式与复用参考，不是当前阀门主工程执行入口。

- 文档条目真实性核对结论（本次抽检）:
  - 已被代码证实:
    - Det_Single_Robot dataflow 已采用 align_cmd + grasp_pose 双输出协议。
    - state_machine 已实现 align/grasp 双阶段视觉触发与闭环重拍。
    - state_machine 已实现 align_delta_deg -> align_wrist_deg 映射与置信度门控。
    - rm63b 已强约束只接受 align_wrist_deg，不再回退执行 align_delta_deg。
  - 当前仍为骨架/占位:
    - dora-qwen 为固定框占位输出，未接入真实 VLM 推理。
    - dora-rm63b 为控制骨架，真实 SDK 调用与实时监控阈值尚未接入。
    - Det_Single_Robot/dora-camera 当前为模拟图像+恒定深度，不是实机相机流。
  - 与历史工程一致性:
    - 根目录 dataflow.yml 仍保留 microphone->vad->distil-whisper->state_machine 等语音链，符合“参考系统”定位。

- 行为变化:
  - 本文件增加“主工程/标定/SDK/历史参考工程”的真实边界说明。
  - 明确了“文档已实现项”和“代码仍占位项”的分界，降低后续联调误判风险。

- 验证步骤:
  - 对 CONTEXT_DORA.md 全文进行条目回放。
  - 逐项对照 Det_Single_Robot/dataflow.yml 与 state_machine/rm63b/box-to-pose/qwen/camera 主入口代码。
  - 对照 hand_eye_calibration_gemini335_gen72 与 pyorbbecsdk README 及关键实现确认目录职责。
  - 对照根目录 dataflow.yml 与 python_nodes 语音节点确认“参考系统”定位。

- 验证结果:
  - 当前可确认: Det_Single_Robot 已具备可运行的 Dora 骨架与协议门控，但尚未完成真实相机、真实 VLM、真实 RM63B 执行闭环接入。

- 风险与待办:
  - 需尽快决定 Det_Single_Robot 相机节点是迁移实机 pyorbbecsdk 版本，还是保留模拟并新增实机节点。
  - 需把 hand_eye_calibration_gemini335_gen72 的标定结果格式固化为 state_machine 可直接读取的配置文件。
  - 需冻结 UDP 任务包与 bridge_reply 错误码协议，避免多工程并行开发时字段漂移。

### [2026-03-17] 方案纠偏：删除辐条对齐链路，切换为阀门整圆抓取与环绕运动

- 需求背景:
  - 复盘后确认旧方案存在现实缺陷: 仅抓住辐条再单独旋转末端最后一轴，会趋向“局部扭辐条”，不等于沿阀门圆周做正确工艺运动。
  - 需要切换为“按阀门整圆几何”规划动作，而非“按单根辐条”规划动作。

- 目标:
  - 删除选择辐条、对齐重拍、align_wrist 相关链路。
  - 改为: 检测阀门圆心与圆边 -> 抓取上圆边 -> 执行绕圆心的圆弧轨迹（保持抓取姿态语义）。

- 修改文件:
  - Det_Single_Robot/dataflow.yml
  - Det_Single_Robot/python_nodes/dora-box-to-pose/dora_box_to_pose/main.py
  - Det_Single_Robot/python_nodes/dora-state-machine/dora_state_machine/main.py
  - Det_Single_Robot/python_nodes/dora-rm63b/dora_rm63b/main.py
  - Det_Single_Robot/CONTEXT_DORA.md

- dataflow 协议变更（冻结）:
  - 删除 dora-box-to-pose.outputs:
    - align_cmd
    - grasp_pose
  - 新增 dora-box-to-pose.outputs:
    - valve_geometry
  - state_machine.inputs 改为订阅 valve_geometry（不再订阅 align_cmd/grasp_pose）。

- valve_geometry 接口定义（v1）:
  - 数组长度 10:
    1) center_x
    2) center_y
    3) center_z
    4) top_x
    5) top_y
    6) top_z
    7) normal_x
    8) normal_y
    9) normal_z
    10) radius_m
  - metadata:
    - encoding=valve_geometry_v1
    - confidence
    - method
    - center_u/center_v/radius_px

- 算法变更（box-to-pose）:
  - 删除三辐条最小旋转角估计。
  - 新增阀门圆检测:
    - 优先在 bbox ROI 内用 HoughCircles 拟合阀门圆。
    - 失败时回退到 bbox 近似圆。
  - 基于深度图输出:
    - 阀门圆心三维点 center_xyz
    - 上圆边三维点 top_xyz
    - 半径 radius_m（像素半径按内参近似换算）

- 状态机流程变更（冻结）:
  1) task_packet -> init_joint_cmd
  2) init_pose 成功 -> vision_trigger(mode=valve_circle)
  3) 接收 valve_geometry
  4) arm_target_pose 下发 top edge 抓取位
  5) close_gripper
  6) orbit_valve（绕圆心圆弧）
  7) recover
  8) bridge_reply(completed/failed)

- rm63b 执行语义变更:
  - 删除 align_wrist/rotate_valve 路径。
  - 新增 orbit_valve 动作，metadata 包含:
    - center_x/center_y/center_z
    - radius_m
    - direction
    - valve_action
    - stop_policy=stall_detect
  - 当前为可运行骨架，真实 SDK 轨迹规划与力控监测待接入。

- 工程可行性结论（当前）:
  - “抓圆边后绕阀门圆心做圆弧运动”在控制语义上可行，且比“仅转末端最后一轴”更符合阀门旋拧实际。
  - 实现上需要笛卡尔轨迹点列 + 姿态保持，不应退化为单关节自旋。

- 风险与待办:
  - 轨迹平面法向 normal 目前为占位，后续需由视觉/标定估计真实阀门面法向。
  - 需要补充接触建模和力控阈值，防止卡滞时继续推压。
  - 需要在 RM63B 实机上验证: 轨迹连续性、姿态保持误差、夹爪打滑与误差积累。

### [2026-03-17] 控制语义澄清：持续旋拧到拧不动（非固定旋角）

- 需求背景:
  - 用户明确要求不采用“固定旋角后停止”的策略，而是持续旋转并实时监测，直到“拧不动”为止。
  - 用户要求顺/逆方向接口都保留，默认逆时针，可按任务切换。

- 目标:
  - 将 orbit_valve 语义冻结为“单次动作内持续旋拧直到监测判定到位/卡滞主动停机”。
  - 明确碰撞协议不是常态停机路径，仅兜底。

- 协议更新:
  - state_machine 下发 orbit_valve 时保留:
    - center_x/center_y/center_z
    - radius_m
    - direction（cw/ccw）
    - valve_action（tighten/loosen）
    - stop_policy=stall_detect
  - 不再依赖 state_machine 侧固定 sweep_deg/segments 控制停机时机。

- 状态机行为:
  - rotate_dir/direction 从 task_packet 读取（默认 ccw）。
  - valve_action 从 task_packet 读取（默认 tighten）。
  - orbit_valve 返回成功后才进入 recover，不在状态机做固定角度限幅停机。

- rm63b 执行约束:
  - orbit_valve 必须在控制器内部实现持续圆弧轨迹 + 实时监测闭环。
  - 命中“拧不动”判据后主动 slow_stop 并返回成功。
  - 碰撞协议只作为异常保护，不得作为正常完成判据。

### [2026-03-17] 代码落实：手眼矩阵接入 + RM63B 连续旋拧判停骨架

- 需求背景:
  - 用户要求直接落实代码，并明确手眼标定矩阵将由用户后续填写正确值。

- 目标:
  - 将 valve_geometry 从相机坐标系转换到机械臂基座坐标系后再执行。
  - 将 rm63b 的 orbit_valve 从纯占位改为“可接实机”的连续圆弧 + 实时判停执行骨架。

- 修改文件:
  - Det_Single_Robot/python_nodes/dora-state-machine/dora_state_machine/main.py
  - Det_Single_Robot/python_nodes/dora-rm63b/dora_rm63b/main.py
  - Det_Single_Robot/CONTEXT_DORA.md

- state_machine 本次实现:
  - 新增 HAND_EYE_T_BASE_CAM 环境变量解析（4x4 齐次矩阵，16个逗号分隔值）。
  - 新增相机点/向量到基座系的变换函数。
  - handle_valve_geometry 中将 center/top/normal 从 camera 系转换到 base 系。
  - arm_target_pose 现在下发 base 系位姿（并把 APPROACH_RPY_DEG 转弧度后下发）。
  - orbit_valve 下发 center_x/center_y/center_z 为 base 系。

- rm63b 本次实现:
  - 新增可选实机开关 RM_ENABLE_SDK（默认关闭，关闭时走 mock）。
  - 新增 SDK 连接骨架（RoboticArm + rm_create_robot_arm）。
  - init/approach/gripper 动作支持调用真实接口:
    - rm_movej
    - rm_movej_p
    - rm_set_gripper_pick_on
  - orbit_valve 实现连续闭环骨架:
    - 围绕 center 生成连续小圆弧目标点（rm_movel）。
    - 运行中读取 rm_get_current_arm_state 与 rm_get_current_joint_current。
    - 满足“高电流 + 低速度”连续命中后触发 rm_set_arm_slow_stop 并返回成功。
    - 超时未命中判据返回失败（并 slow_stop）。
  - recover 实现抬升回撤骨架（基于最近 approach pose）。

- 关键参数（当前可配）:
  - HAND_EYE_T_BASE_CAM
  - APPROACH_NORMAL_OFFSET_M
  - RM_ENABLE_SDK, RM_ARM_IP, RM_ARM_PORT
  - RM_MOVE_SPEED_PERCENT, RM_ORBIT_SPEED_PERCENT, RM_ORBIT_STEP_DEG
  - RM_STALL_CURRENT_MA, RM_STALL_SPEED_RAD_S, RM_STALL_HOLD_COUNT
  - RM_ORBIT_MAX_DURATION_S, RM_ORBIT_MIN_PROGRESS_DEG

- 验证结果:
  - 本次修改通过静态检查，无语法错误。
  - 实机效果依赖用户填写正确手眼矩阵与阈值参数，并在 RM63B 真机联调中校准。

- 风险与待办:
  - 当前 orbit 轨迹平面默认使用 base XY 近似，后续建议使用 normal 显式构造局部轨迹平面。
  - 卡滞判据仍为首版阈值，需要按具体阀门阻力和机型实测调参。

### [2026-03-20] 延期优化方案记录：姿态同步圆弧旋拧（仅记录，不实施）

- 需求背景:
  - 在复盘当前 rm63b orbit 方案时，已确认现实现存在关键物理问题：末端位置沿阀门圆弧变化，但末端姿态保持抓取时固定 rpy，不满足刚性夹爪持续抓持阀门边缘进行整圆旋拧的约束。
  - 用户要求当前先不要改代码，仅把该优化思路、可行性判断和设计细节沉淀到上下文文档，作为后续优化备选方案；接下来会基于当前代码先尝试另一种方法。

- 当前结论:
  - 该方案被定义为“后续优化方案”，本次不进入实现。
  - 现有代码仍保持当前 orbit 骨架，不据此条目直接修改。

- 方案目标:
  - 将当前“仅位置绕圆心走圆弧、姿态固定不变”的 orbit 方案，升级为“位置与姿态同步绕阀门法向旋转”的刚体运动方案。
  - 保证夹爪在绕阀门圆心运动时，末端朝向随轨迹同步变化，降低脱爪与碰撞风险。

- 核心设计（冻结为候选，不实施）:
  - 设抓取瞬间末端位姿为 (p0, R0)，阀门圆心为 C，阀门法向为 n。
  - 对于旋拧过程中第 k 个角度 theta_k:
    - 位置更新: p_k = C + Q(theta_k) * (p0 - C)
    - 姿态更新: R_k = Q(theta_k) * R0
  - 其中 Q(theta) 为绕法向 n 的旋转算子，按 Rodrigues 公式构造。
  - 机械臂内部轨迹计算建议保持矩阵/四元数语义，仅在最终调用 RM 位姿接口时再转换为厂家要求的 Euler 角或姿态参数。

- 可行性判断:
  - 从刚体运动学角度，该方案成立：位置与姿态同时受同一旋转算子驱动，可保持末端与抓持点的相对几何关系一致。
  - 从任务泛化角度，该方案不依赖特定阀门半径；不同阀门仅表现为圆半径、法向和起始抓取点不同。
  - 从工程接入角度，该方案主要影响 rm63b 的 orbit 轨迹生成逻辑，state_machine 与 valve_geometry 协议可以基本保持不变。

- 已识别不足（本轮讨论明确，除螺旋给进问题外）:
  - Euler 角奇异性风险:
    - 若内部用旋转矩阵更新、最终再转 Euler，下发时仍可能遇到万向锁或角度跳变。
    - 必须在正式实施前确认 RM SDK 的姿态角约定（旋转顺序、内外旋、单位）。
  - 轨迹离散化问题:
    - 若继续用 rm_movel 逐点下发，则实际轨迹更接近折线拼圆，而非严格圆弧。
    - 步长过大会对阀门产生额外横向拉扯，步长过小则可能带来控制器调用频率压力。
  - 卡滞监测维度不足:
    - 当前监测逻辑主要依赖 J6 电流与速度，但姿态同步 orbit 会让多关节参与协同运动，不应再只把 J6 作为主要阻力观测量。
  - 缺少轨迹闭环修正:
    - 若某步未完整执行、速度受限或保护介入，仅按理论 theta 前推会造成命令轨迹与实际轨迹逐步偏离。
  - 恢复路径语义不完整:
    - 当前 recover 以 approach 阶段缓存位姿为基准；若 orbit 后末端已位于圆周另一位置，直接回 approach 位可能产生非预期横向回撤。
  - 事件循环阻塞风险:
    - 若 orbit 仍采用长时 while 循环阻塞式执行，则不利于中途接收取消、急停或状态同步事件。
  - 起始几何一致性校验不足:
    - 若 approach 点不严格落在阀门旋转平面内，基于该点直接构造 orbit 半径会引入起始半径误差。

- 可优化方向（后续若启用该方案，应优先评估）:
  - 轨迹表达优化:
    - 优先评估 RM SDK 是否支持更合适的圆弧/样条接口，避免完全依赖 rm_movel 折线近似。
  - 姿态表达优化:
    - 内部统一使用旋转矩阵或四元数递推，最后一层才做厂家姿态格式转换。
  - 监测信号优化:
    - 从“仅看 J6”升级为“多关节电流 + 实际末端速度/位姿偏差 + 可用时力传感”的联合判停。
  - 半闭环修正:
    - 周期性读取实际末端状态，用实测位姿或实测关节状态修正下一步轨迹参考。
  - recover 优化:
    - 以 orbit 完成后的实际末端位姿为恢复基准，而不是复用 orbit 前缓存位姿。
  - 执行架构优化:
    - 将 orbit 从阻塞式长循环改为可中断的分步执行或后台执行，提高状态机协同与异常响应能力。
  - 几何校验优化:
    - 在进入 orbit 前增加“起始点是否位于阀门平面、起始半径是否合理”的一致性检查。

- 设计实现细节建议（保留给后续实现者）:
  - 输入仍建议沿用现有 valve_geometry 语义:
    - center_xyz: 阀门圆心（base）
    - normal_xyz: 阀门法向（base）
    - last_approach_pose: 抓取瞬间末端位姿
  - orbit 实现层建议新增以下内部步骤:
    - 从 last_approach_pose 构造初始姿态矩阵 R0。
    - 从 center 和 approach_pose 构造初始半径向量 r0 = p0 - C，并投影到阀门平面。
    - 每步用 Rodrigues 旋转算子更新 r_k 与 R_k。
    - 将 R_k 转换成 RM 实际可接收的姿态表达后，与 p_k 一起下发。
    - 定期读取实际状态做误差门控和停机判定。
  - 实施前建议先增加 dry-run 或 trace 模式:
    - 先仅打印轨迹点、姿态角与理论半径变化，不驱动真实机械臂。
    - 轨迹验证通过后，再切换到实机执行。

- 与当前路线的关系:
  - 本条目仅作为后续 orbit 优化的技术储备，不改变当前主线开发选择。
  - 用户已明确：下一步将在现有代码基础上尝试另一套方法；若后续新方法效果不理想，可回到本条目继续实施。

### [2026-03-23] 主线续接：固定姿态圆棍卡槽顶推方案（讨论完成，暂不改代码）

- 需求背景:
  - 用户补充了 2026-03-20 之后与上一个模型的后续讨论截图，要求把当前真正推进到哪里、方案怎么变、流程怎么接，补回 CONTEXT_DORA.md。
  - 新讨论明确：当前不会优先实现“姿态同步圆弧旋拧”，而是先在现有代码骨架基础上尝试另一条主线。
  - 设想将末端工具从“抓取式夹持”思路切换为“刚性圆棍顶推”思路：圆棍卡入阀门条幅与内圆环连接处，末端姿态保持固定，通过沿圆周运动持续推转阀门。

- 当前结论:
  - 该方案被定义为“当前优先尝试的新主线”，但本轮仍只完成方案分析与流程设计，不进入代码实现。
  - 其物理前提与 2026-03-20 的姿态同步圆弧方案不同：这里不是刚性夹持阀门边缘后整圆带动，而是点/边接触式卡槽顶推。
  - 因为接触语义改变，末端姿态可保持固定，机械臂主要执行“位置沿圆弧推进”，不再要求末端姿态同步绕阀门法向旋转。

- 可行性判断:
  - 从机构约束看，该方案等价于“圆棍插入槽口后沿切向推门”，不是“末端抓死后强制刚体共转”。
  - 只要圆棍持续卡在条幅正确侧边，圆周运动会对阀门产生切向力矩，具备旋拧可行性。
  - 该方案比“固定姿态抓圆边”更符合当前工具语义，也避免了姿态同步圆弧方案的大姿态联动复杂度。

- 视觉目标重定义（冻结为待实现语义）:
  - 旧主线中 box-to-pose 输出的 top_xyz 不再适合作为最终执行点。
  - 新主线需要识别的不是“阀门上圆边”，而是“条幅与内圆环的连接边缘点（junction）”。
  - valve_geometry 语义拟升级为:
    - center_xyz(3): 阀门圆心（camera/base 取决于节点阶段）
    - junction_xyz(3): 选中的条幅-内圆连接执行点
    - normal_xyz(3): 阀门法向
    - radius_m(1): 阀门半径
  - 语义上等价于把当前的 top_xyz 改为 junction_xyz；dataflow 拓扑可保持基本不变。

- 条幅检测与候选点生成（本轮讨论已澄清）:
  - 不能再以“条幅中心线”作为执行基准，而必须以“条幅两侧边缘”建模。
  - 三条条幅、每条两侧边缘，因此理论上应得到 6 个候选连接点，而不是 3 个。
  - 推荐检测流程:
    1) 先用 HoughCircles 或 bbox 近似得到阀门圆心与半径。
    2) 在内圆附近做极坐标边缘采样，或辅以 HoughLinesP 检测径向条幅边线。
    3) 在条幅边缘与内圆环交点处形成 6 个候选点。
    4) 对 6 个极角排序，利用“三个小间隔 + 三个大间隔”把 6 点配对成 3 组条幅边缘对。

- 角度约定与方向选边规则（本轮讨论关键冻结点）:
  - 为避免图像坐标系 y 轴向下带来的顺逆时针混淆，后续代码中建议统一采用标准数学角定义:
    - theta = atan2(-(v - cy), u - cx)
    - 含义: y 先取反，再计算极角；此后 theta 增大方向为逆时针。
  - 在该统一定义下，对每条条幅配对后的两个边缘角记为 (theta_low, theta_high):
    - theta_low 对应该条幅的顺时针侧边缘（CW side）
    - theta_high 对应该条幅的逆时针侧边缘（CCW side）
  - 执行规则冻结为:
    - 若目标旋拧方向为 ccw，则每条条幅保留 theta_low
    - 若目标旋拧方向为 cw，则每条条幅保留 theta_high
  - 物理解释:
    - 圆棍应卡在“旋转方向反侧的那一边”。
    - 例如 ccw 旋拧时，应卡在条幅的 cw 侧边缘，圆棍沿 ccw 方向推进时才会顶住条幅而非推空。

- 3 -> 1 的最终执行点选取（当前共识）:
  - 完成方向过滤后，剩余 3 个候选执行点（每条条幅保留 1 个）。
  - 当前优先采用简化但稳定的选点准则:
    - 选择图像中最靠上的那个点（最小 v）。
  - 该准则的依据:
    - 当前 init 姿态假定机械臂从阀门正前方上侧接近。
    - 最上方候选点通常具有最短 approach 路径、最安全的净空与最小插入风险。
  - 若后续实机表明该规则不足，再升级为结合关节可达性与避障代价的 3 -> 1 优化器。

- 状态机流程拟更新（待实现）:
  1) task_packet 继续携带 direction（cw/ccw）。
  2) state_machine 接收后保存旋向，并在 vision_trigger metadata 中继续向下游透传 direction。
  3) qwen 仍负责 bbox；box-to-pose 在 bbox + depth + direction 条件下完成 6 点检测、方向过滤和最终 junction 选取。
  4) state_machine 将 junction_cam 转换到 base 系，不再直接把 top 点当作最终抓取点。
  5) approach 从旧的一步到位改为两步:
    - 先到 junction 前方的预位姿（沿阀门法向留出插入距离）
    - 再沿阀门法向直线插入，让圆棍卡入条幅-内圆连接处
  6) 插入完成后再启动 orbit_valve。

- rm63b 执行语义拟更新（待实现）:
  - orbit 不再优先使用 rm_movel 折线逼近圆弧。
  - 更适合改为 rm_movec 三点圆弧，按分段方式围绕圆心推进:
    - 每段使用 起点 + via + 终点 三点定义
    - 每段内姿态保持固定
    - 全圆或大角度旋拧由多段 rm_movec 串联完成
  - 分段执行优点:
    - 轨迹更平滑，更接近真实圆弧推动
    - 每段结束都可做一次状态采样、监测判停与异常分支
    - 避免单个长 while 阻塞整段事件循环

- 监测与判停优化方向（待实现）:
  - 旧方案的“仅看 J6 电流 + 速度”不足以覆盖固定姿态圆弧顶推。
  - 新主线建议升级为:
    - 多关节联合监测: 关注 6 关节电流/速度统计量，而非只看 J6
    - 分段状态采样: 每段 rm_movec 结束读取一次末端/关节状态
    - 卡滞判定: 电流持续升高且速度持续受限 -> slow_stop，判定“拧不动”
    - 滑脱判定: 电流突然降低且速度上升 -> 视为圆棍脱离卡槽，需要退出并重新 approach

- recover 语义拟更新（待实现）:
  - 旧 recover 复用 orbit 前缓存的 approach pose，若 orbit 后末端已经绕到另一位置，直接横移回去不安全。
  - 新主线建议改为两步 recover:
    1) 从当前完成姿态沿阀门法向反方向退出，把圆棍从卡槽中抽出
    2) 再执行抬升/回安全位
  - 关键变化:
    - recover 的第一步不再以工具局部 Z 为主，而是以阀门法向反向为主。

- 与 2026-03-20 条目的关系:
  - “姿态同步圆弧旋拧”仍保留为后续优化/备选方案。
  - 当前更优先尝试的是“固定姿态 + 圆棍卡槽顶推 + 分段圆弧推进”路线。
  - 若后续实机验证表明固定姿态顶推在接触保持性或容错性上仍不足，可回退到 2026-03-20 条目继续实施姿态同步方案。

- 本次进度归档:
  - 已把 2026-03-20 之后的新聊天共识补回上下文。
  - 当前新增的是“方案、规则与流程冻结”，不是“代码已实现”。
  - 下一个自然动作应是:
    - 先把 box-to-pose 的 6 候选点检测与选边规则落成可调试版本
    - 再改 state_machine 的两步 approach
    - 最后替换 rm63b 的 orbit/recover 语义

### [2026-03-23] 工具建模澄清：同轴平头圆柱小棍的 TCP 与接触几何（仅记录，不实施）

- 需求背景:
  - 当前主线已切换到“固定姿态 + 圆棍卡槽顶推”路线。
  - 在推进视觉内圆/连接点检测前，用户要求先把末端工具几何、工具坐标系、安装确认方法和接触语义澄清清楚，确保方案具备真实工程可落地性。
  - 用户提供了末端工具侧视图，并补充了当前可确定的几何参数。

- 当前已知工具前提（用户确认）:
  - 小棍安装在法兰盘组件上，棍轴与法兰盘轴线严格重合。
  - 小棍与相机支架都安装在法兰盘上；相机支架的圆形安装底座与法兰盘圆形位置拟合。
  - 小棍是完整圆柱，棍尖为平头。
  - 法兰盘中心到棍尖的设计长度为 0.15 m。
  - 小棍半径为 0.01 m（即直径约 0.02 m）。
  - 工具安装后，小棍指向阀门一侧。
  - 工具坐标系 +Z 定义为沿小棍轴线、从法兰盘朝棍尖再朝向阀门的方向。

- 几何结论（冻结）:
  - 因为小棍与法兰盘严格同轴，且小棍为绕自身轴对称的圆柱体，所以“工具绕自身 z 轴的转角”对当前顶推任务几何不敏感。
  - 后续真正需要关心的是:
    - 小棍轴线是否与法兰盘轴线同轴
    - 小棍真实有效长度是否等于设计值
    - 小棍真实半径是否等于设计值
    - 安装后是否存在 mm 级偏心或轻微倾斜
  - 因此，本任务中“工具 z 轴 roll 角未知”不是首要风险；“安装偏心/长度误差/碰撞包络”才是首要风险。

- 工具坐标系定义建议（冻结为后续实现规范）:
  - 定义法兰盘坐标系 F: 使用机械臂默认末端/法兰盘参考系。
  - 定义工具坐标系 T:
    - 原点: 小棍平头端面的中心点（即棍尖中心）
    - +Z_T: 沿小棍轴线，从法兰盘指向棍尖/阀门
    - X_T/Y_T: 先与法兰盘 X/Y 保持一致即可；由于小棍轴对称，绕 Z_T 的角度对当前任务非关键
  - 若 RM 当前末端 +Z 与用户定义的工具 +Z 一致，则可把名义工具变换先记为:
    - T_flange_tool_nominal = [0, 0, 0.15, 0, 0, 0]
  - 若实机验证发现工具 +Z 方向与 RM 当前定义相反，则需在工具系配置或软件层对 Z 方向做翻转修正；不改变“TCP 在棍尖中心”这一设计本体。

- TCP 与执行点的关系（关键澄清）:
  - 手眼标定给出的 base/camera 下目标点，是环境特征点的位置，不是“法兰盘应到的位置”。
  - 后续控制应以“TCP 去工作位”为原则，再通过工具变换换算出法兰盘/末端位姿。
  - 当前方案中:
    - 视觉输出的 junction 点 J 是“条幅边缘与内圆连接处的几何特征点”
    - J 不是工具中心线应直接到达的点
    - TCP 的工作位需要由 J 再加上“侧向偏置 + 法向插入深度”推导得到

- 接触语义澄清（冻结）:
  - 当前方案不是“棍尖戳某个点”，而是:
    - 让圆柱小棍进入条幅与内圆连接区域
    - 用靠近棍尖的一段圆柱侧面去顶住条幅正确侧边
    - 再沿圆周切向推进阀门
  - 因为小棍为平头圆柱，侧面接触带从棍尖附近即可开始形成；接触本质更接近“一段侧面接触带”，而不是数学上的单一点接触。
  - 所以工程上要规划的是“小棍中心线位姿”和“插入深度”，而不是去追求一个唯一接触点坐标。

- 工作位几何模型（冻结为首版公式）:
  - 设:
    - C: 阀门圆心
    - J: 选中的条幅边缘 junction 点
    - n_front: 朝向工具/相机一侧的阀门法向
    - e_r: 阀门平面内从 C 指向 J 的径向单位向量
    - e_t: 阀门平面内的切向单位向量（由 n_front × e_r 或等价规则构造）
    - r: 小棍半径（当前设计值 0.01 m）
    - c_t: 切向安全间隙/预留量
    - d_ins: 沿法向插入深度
    - s: 切向侧边选择符号，由当前选中的 cw_side / ccw_side 决定
  - 则首版工作位可写为:
    - P_tcp_work = J + s * (r + c_t) * e_t - d_ins * n_front
  - 解释:
    - s * (r + c_t) * e_t: 让圆柱中心线相对条幅边缘横向偏一个“半径 + 小间隙”，从而由圆柱侧面而非中心线去顶住边缘
    - - d_ins * n_front: 沿阀门法向插入，让小棍真正进入卡槽工作位置
  - 该模型表明:
    - 视觉点 J != TCP 工作点
    - TCP 工作点是由阀门几何和工具几何共同决定的

- 工艺阶段拆分建议（冻结）:
  - PRE_INSERT:
    - 先到达 J 附近的预位姿
    - 相对工作位仅保留切向偏置，不立刻深插
  - INSERT:
    - 沿 -n_front 方向推进 d_ins，使小棍进入条幅-内圆连接区域
  - ORBIT_PUSH:
    - 保持姿态基本固定，沿圆周切向/圆弧分段推进
  - RETRACT:
    - 优先沿 +n_front 反向退出，使小棍先脱离卡槽
  - 说明:
    - 后续 approach / recover 都应围绕法向插拔来设计，而不是复用旧方案里针对抓取的位姿语义

- 设计值与实机值的边界（明确）:
  - 当前 0.15 m 与 0.01 m 仅作为设计名义值，可用于首版建模和代码参数占位。
  - 真正执行前必须完成安装后校准，得到:
    - L_eff: 小棍真实有效长度
    - dx, dy: 小棍相对法兰盘轴线的偏心量
    - （必要时）微小倾斜角
  - 后续控制、轨迹和碰撞校验应以实测值优先，而非仅依赖设计图纸值。

- 安装后最小校准流程（冻结为必须步骤）:
  - 1) 工具 +Z 方向确认:
    - 切到工具坐标系后，沿 +Z 小步移动（如 5 mm）
    - 验证棍尖是否确实朝阀门方向前进
  - 2) 有效长度 L_eff 确认:
    - 用平板做低速接触实验
    - 通过“棍尖刚接触平板”反推出法兰盘到 TCP 的真实长度
  - 3) 偏心确认:
    - 在安全条件下让末端绕工具 z 轴旋转
    - 若棍尖中心投影/观测点基本不动，则同轴性成立
    - 若观测到棍尖画小圆，则可据此估计 dx, dy
  - 4) （后续建议）碰撞包络确认:
    - 相机支架与连接件虽然不影响 TCP 定义，但会影响 approach/recover 的安全空间
    - 建议后续补录整个末端组件的近似外包络

- 连接件/支架尺寸的语义边界:
  - 对 TCP 定义:
    - 连接件细节不是核心，只要能确定棍尖中心、棍轴和长度即可
  - 对碰撞与包络:
    - 连接件和相机支架尺寸很重要，后续需纳入安全包络/碰撞检查
  - 结论:
    - “连接件尺寸不重要”仅限于 TCP 几何定义层，不适用于整机安全层

- 当前可直接落地的首版工具模型参数:
  - tool_name = rod_tool_v1
  - tool_shape = coaxial_flat_cylinder
  - tool_length_nominal_m = 0.150
  - rod_radius_m = 0.010
  - tcp_origin = rod_tip_center
  - tool_axis = flange_z
  - tool_xy_offset_nominal_m = (0.0, 0.0)
  - tool_rpy_offset_nominal_rad = (0.0, 0.0, 0.0)
  - tangential_clearance_m = 待实机试验标定
  - insert_depth_m = 待实机试验标定

- 当前待补充但不阻塞首版建模的数据:
  - 工具总质量与质心（用于 payload / 动力学 / 安全参数）
  - 相机支架和连接件的外包络尺寸（用于碰撞约束）
  - 安装后的 L_eff / dx / dy 实测值

- 与后续工作的关系:
  - 在末端工具层面，当前已经具备进入实现设计的最小闭环条件。
  - 后续应先以该工具模型为基础，重构 state_machine 中的 pre_insert / insert / retract 语义。
  - 在此之前，不应再把视觉输出的 junction 点直接当作 arm_target_pose 使用。

### [2026-03-23] 第一阶段代码实现：小棍试探链路打通（可上机校准与小步测试）

- 需求背景:
  - 用户确认开始实现，并要求优先做“能上机试探、能回传有效调试数据”的第一阶段代码，而不是直接追求一次性完整闭环。
  - 当前实现目标是先让实机验证能回答这些问题:
    - 工具 TCP 与长度配置是否正确
    - 视觉选出的 junction 是否合理
    - pre_insert / insert 语义是否可执行
    - 小角度 orbit 是否方向正确
    - retract 是否按阀门法向退出

- 修改文件:
  - Det_Single_Robot/python_nodes/dora-qwen/dora_qwen/main.py
  - Det_Single_Robot/python_nodes/dora-box-to-pose/dora_box_to_pose/main.py
  - Det_Single_Robot/python_nodes/dora-state-machine/dora_state_machine/main.py
  - Det_Single_Robot/python_nodes/dora-rm63b/dora_rm63b/main.py
  - Det_Single_Robot/python_nodes/dora-rerun/dora_rerun/main.py
  - Det_Single_Robot/dataflow.yml
  - Det_Single_Robot/CONTEXT_DORA.md

- qwen / 视觉触发链路更新:
  - state_machine 触发 vision 时继续携带 direction。
  - qwen 占位节点现在会把 direction 透传到 bbox metadata，供 box-to-pose 按旋向选边。

- box-to-pose 本次实现:
  - valve_geometry 输出从旧的 center + top + normal + radius，升级为:
    - center_xyz
    - junction_xyz
    - normal_xyz
    - radius_m
  - metadata 升级为 valve_geometry_v2，并补充:
    - direction
    - selected_side
    - center_u / center_v
    - junction_u / junction_v
    - outer_radius_px / inner_radius_px
    - selected_theta_deg
    - theta_pairs_deg
    - 各阶段 method 字段（circle / plane / inner ring / edge / junction）
  - 外圆检测仍以 Hough 圆为主。
  - 内圆半径改为首版自适应搜索:
    - 在外圆半径的一段比例区间内扫描圆环梯度得分，选择得分最高半径作为 inner_radius_px。
  - spoke 边缘检测改为首版极角梯度法:
    - 在 inner ring 周围做角向采样
    - 从角向梯度峰值中选出 6 个 spoke side 候选
    - 以“最大间隔切分 + 相邻配对”方式形成 3 对 spoke edge
  - 按当前冻结规则选边:
    - direction=ccw -> 选每组的 low angle，对应 cw_side
    - direction=cw -> 选每组的 high angle，对应 ccw_side
  - 3 -> 1 的最终执行点仍采用“图像最上方优先”。
  - junction_xyz 不再直接靠 raw depth 取值，优先使用“相机射线与拟合阀门平面求交”；失败时才回退到 depth 采样。

- state_machine 本次实现:
  - 删除旧的 close_gripper 依赖主链路，不再走“approach -> close_gripper -> orbit -> recover”语义。
  - 主流程改为:
    1) init_pose
    2) vision_trigger(direction)
    3) 接收 valve_geometry_v2
    4) pre_insert_pose
    5) insert_pose
    6) orbit_valve
    7) retract
  - 新增工具相关环境参数:
    - TOOL_PRE_INSERT_DISTANCE_M
    - TOOL_INSERT_DEPTH_M
    - TOOL_ROD_RADIUS_M
    - TOOL_TANGENTIAL_CLEARANCE_M
    - TOOL_RETRACT_DISTANCE_M
    - TOOL_RETRACT_LIFT_M
    - VALVE_FRONT_NORMAL_SIGN
  - handle_valve_geometry 中不再把视觉点直接当 arm_target_pose:
    - 先把 center / junction / normal 转到 base 系
    - 再根据 selected_side 和小棍半径构造 pre_insert_pose / insert_pose
  - 首版工作位公式已按文档落实:
    - P_tcp_work = J + s * (r + c_t) * e_t - d_ins * n_front
  - 当前 n_front 通过 VALVE_FRONT_NORMAL_SIGN 对 box-to-pose 输出的法向做语义修正，默认取 tool-side/front-side normal。

- rm63b 本次实现:
  - 新增手动工具坐标系配置能力:
    - 默认尝试使用 RM_USE_MANUAL_TOOL_FRAME=1
    - 默认工具名 rodv1
    - 默认工具 TCP 长度 RM_TOOL_LENGTH_M=0.15
    - 支持 payload / COM 参数占位
  - 节点启动时若启用 SDK，会尝试:
    - rm_set_manual_tool_frame / rm_update_tool_frame
    - rm_change_tool_frame
  - arm_target_pose 不再固定视为旧的 approach_pose，而是按 metadata.action_type 区分:
    - pre_insert_pose
    - insert_pose
  - pre_insert 默认使用 rm_movej_p。
  - insert 默认使用 rm_movel，以保证沿直线插入。
  - orbit 从旧的 rm_movel 小步折线，切换为首版 rm_movec 分段圆弧:
    - 每段使用 via + end 两点
    - 默认按 fixed_turn 小角度试探
    - 当前 dataflow 默认设置为 10 度测试量
    - 仍保留 stall_detect 入口，但当前第一阶段默认不以它作为主停机方式
  - recover 改名为 retract 语义:
    - 先沿阀门 front normal 正方向退出
    - 再抬升一定距离
  - 当前仍保持:
    - mock 模式可运行
    - 实机模式可配置

- rerun / 调试可视化更新:
  - dataflow 把 valve_geometry 接入 dora-rerun。
  - rerun 现在除了 bbox，还会显示:
    - center 点
    - junction 点
    - selected_side 标签
  - 便于现场区分“视觉选点错”还是“机械臂执行错”。

- dataflow 默认参数更新（第一阶段安全试探模式）:
  - state_machine 默认:
    - ORBIT_STOP_POLICY = fixed_turn
    - ORBIT_TARGET_DEG = 10.0
  - rm63b 默认:
    - RM_STOP_POLICY = fixed_turn
    - RM_TARGET_TURN_DEG = 10.0
    - RM_ORBIT_SEGMENT_DEG = 10.0
    - RM_TOOL_LENGTH_M = 0.15
  - 目的:
    - 优先验证方向、TCP、插入与小角度圆弧，不直接上 180 度/持续拧紧

- 当前行为变化:
  - 代码主线已从旧的 top edge / gripper / orbit 骨架，切换到小棍试探版流程。
  - 现阶段更适合做:
    - junction 视觉核对
    - pre_insert / insert 安全校准
    - 小角度 orbit 方向验证
    - retract 安全退出验证
  - 现阶段仍不应默认认为“已经具备稳定阀门闭环能力”。

- 验证情况:
  - 已完成代码层人工回读与接口对照。
  - 当前终端环境中的 python 可执行文件不可正常运行，未能在本机完成 py_compile 语法校验。
  - 因此，本轮验证结论为:
    - 接口链路与实现语义已人工对齐
    - 仍需你本地实际 Python 环境或 dora build 过程中再做一次语法验证

- 风险与待办:
  - box-to-pose 当前 inner ring / 6 edge 检测仍是首版启发式实现，真实阀门上可能需要继续调参或重构。
  - 当前 state_machine 默认固定 APPROACH_RPY_DEG，尚未把工具姿态进一步约束到更贴合阀门法向的专用姿态模板。
  - rm63b 的工具 TCP 长度目前仍使用设计值 0.15 m，实机前需用 L_eff 覆盖。
  - 仍需完成安装后 3 项实测:
    - +Z 方向确认
    - 有效长度 L_eff
    - 偏心 dx / dy
  - 完成工具侧实测后，再继续推进“内圆/连接点检测精度”与“长期 stall_detect 判停”会更稳妥。
### [2026-03-24] 落地边界更新：RM63B 无六维力版本的旋拧判停方案与暂缓项
- 需求背景:
  - 用户现场确认机械臂铭牌型号为 RM63B，不是带六维力的 6F 版本。
  - 因此当前主线不能依赖六维力/力矩传感器闭环，需按“无力传感器”方案落地。
  - 用户明确要求:
    - 先实现可落地的主链路与判停能力。
    - 暂不把“异常后退出 -> 重识别 -> 重试”的有限状态重试逻辑加入代码。
    - 在真正上机前，先把缺失的落地方案记录清楚。

- 本轮冻结结论:
  - 机械臂当前按“无六维力传感器”处理。
  - 旋拧主路采用:
    - 小步长圆弧推进
    - 运动过程中在线监测
    - 依据多关节电流与运动状态判定是否接近拧紧或需要安全停机
  - 不再把“总共已经转过多少度”作为判断是否拧紧的硬门槛。
  - 对“只差 0.4 度就拧紧”这类场景，不能因累计角度小就直接判为异常。
  - 更合理的判据应基于“局部响应模式”而不是“累计总角度”:
    - 负载是否连续、逐步抬升
    - 运动是否连续、逐步变慢
    - 是否存在突发尖峰或异常跳变

- 当前确认的主链路实现方向:
  - RM63B 旋拧检测先落以下能力:
    - 读取全部关节电流，而不是只看 J6。
    - 读取当前机械臂运动状态/速度。
    - 旋拧执行时采用更小步长分段，而不是长阻塞段后再统一判断。
    - 区分两类停机语义:
      - tighten_candidate / tightened: 接近并确认拧紧
      - panic_stop / abort: 风险过高，主动慢停，避免进入 RM 碰撞协议
  - 其中 panic_stop 是当前安全底线:
    - 阈值必须低于触发控制器碰撞协议的实际门槛。
    - 其目标不是“最优拧紧”，而是“先不进黄灯”。

- 拧紧判定原则（当前冻结为实现方向）:
  - 不使用“至少转过 X 度才可能拧紧”的硬规则。
  - 当局部小步动作中出现高负载但未达到 panic_stop 时，进入 tighten_candidate 语义。
  - tighten_candidate 更偏向“疑似已接近终点”，不是直接宣告成功，也不是直接宣告异常。
  - 终点确认优先采用“更小步长 + 局部响应一致性”思路。
  - 这部分允许在 rm63b 节点内部做最小必要确认，但不扩展成跨节点的重试状态机。

- 异常与暂缓项边界:
  - 先不在 state_machine 中加入以下逻辑:
    - 异常退出后的重新视觉识别
    - 自动重新插入
    - 自动重新旋拧
    - 多次有限重试
  - 先不实现“异常分类后的复杂恢复树”:
    - misalignment
    - hard_jam
    - uncertain_tight
  - 上述内容保留为后续实机验证后的第二阶段优化项。

- 当前仍待落地的实际方案:
  - 真实相机节点替换模拟 dora-camera。
  - 真实阀门检测节点替换占位 dora-qwen。
  - box-to-pose 继续补强安全门:
    - 失败判据
    - 置信度门限
    - 更稳的内圆与 spoke-side 候选一致性检查
  - rm63b 落地无力传感器版本的:
    - 多关节在线监测
    - 小步长持续旋拧
    - panic_stop 与 tighten_candidate 的停机语义
  - 手眼矩阵、工具 TCP、L_eff、dx/dy 等实测值回填到配置。

- 对代码实现的明确约束:
  - 本轮开始可继续实现主链路代码。
  - 但不得提前把“异常后退出重试/重识别状态机”混入当前版本。
  - 当前版本优先目标:
    - 先让真实旋拧主链路具备可上机验证的停机与监测能力。

### [2026-03-24] 代码落实：RM63B 无力传感器版本的在线监测与 tighten_detect 主链路
- 需求背景:
  - 用户确认 RM63B 为无六维力版本。
  - 当前阶段需要先把“可上机验证的安全停机与疑似拧紧判定”主链路实现出来。
  - 用户明确要求本轮不要引入“异常后重识别/重试状态机”。

- 本轮修改文件:
  - Det_Single_Robot/python_nodes/dora-rm63b/dora_rm63b/main.py
  - Det_Single_Robot/dataflow.yml
  - Det_Single_Robot/CONTEXT_DORA.md

- rm63b 本轮实现:
  - 保留原有:
    - init_joint
    - pre_insert / insert / retract
    - fixed_turn
    - stall_detect
  - 新增无力传感器版本的 tighten_detect 策略:
    - 基于全部关节电流与机械臂速度在线监测
    - 不是只看 J6
    - 不是每段走完后才统一判断
  - 新增监测参数:
    - RM_ORBIT_SEGMENT_TIMEOUT_S
    - RM_ORBIT_POLL_INTERVAL_S
    - RM_ORBIT_START_SPEED_RAD_S
    - RM_ORBIT_SETTLE_SPEED_RAD_S
    - RM_ORBIT_SETTLE_COUNT
    - RM_TIGHTEN_COARSE_SEGMENT_DEG
    - RM_TIGHTEN_FINE_SEGMENT_DEG
    - RM_TIGHTEN_CONFIRM_REVERSE_DEG
    - RM_TIGHTEN_CANDIDATE_HOLD_COUNT
    - RM_TIGHTEN_SOFT_CURRENT_SUM_MA
    - RM_TIGHTEN_SOFT_CURRENT_MAX_MA
    - RM_TIGHTEN_PANIC_CURRENT_SUM_MA
    - RM_TIGHTEN_PANIC_CURRENT_MAX_MA
    - RM_TIGHTEN_ABRUPT_DELTA_SUM_MA
    - RM_TIGHTEN_ABRUPT_DELTA_MAX_MA
    - RM_TIGHTEN_MAX_TURN_DEG
  - 监测信号改为:
    - current_sum: 所有关节绝对电流和
    - current_max: 所有关节绝对电流最大值
    - max_speed: 当前关节速度最大绝对值
  - tighten_detect 执行语义:
    - 常规阶段使用 coarse segment
    - 疑似接近终点时切到 fine segment
    - 若达到 soft threshold，则进入 tighten_candidate 语义
    - 在节点内部做最小必要的“微反向卸载 + 微正向确认”
    - 若确认成立，则返回 tighten_detect done
    - 若达到 panic threshold，则主动 slow_stop 并返回失败，避免进入碰撞协议

- 当前实现边界:
  - 本轮未加入:
    - 异常后自动退出并重识别
    - 异常后自动重新插入
    - 多次有限重试
    - 复杂异常分类恢复树
  - 当前 orbit 的恢复语义仍保持简单:
    - 成功则进入后续 retract
    - 失败则由现有状态机失败返回收口

- dataflow 更新:
  - 显式写入 RM_ENABLE_SDK=0，便于开发阶段明确当前默认不会误驱动真机。
  - 显式写入 tighten_detect 相关参数默认值，后续实机联调时可直接在 yml 中改，不必回到代码里翻默认值。

- 风险与待办:
  - 当前阈值均为首版工程占位值，必须以实机数据回标。
  - 当前 tighten_detect 仍属于“安全主链路初版”，不应在未标定阈值前直接长时满量程旋拧。
  - 仍需后续上机后再决定是否追加:
    - 更细的异常分类
    - 退出后重识别/重试
    - 更稳的终点确认策略

### [2026-03-24] 首次上机后的阈值采样、环境变量收敛与后续工作交接
- 需求背景:
  - 用户明确指出，当前 `RM_TIGHTEN_*` 绝对阈值并非实测值，且对 `current_sum_baseline / current_max_baseline / soft threshold / panic threshold` 的获取方式存在疑问。
  - 用户要求把“首次上机后怎样获取真实值、如何调配最终阈值、哪些 env 最终可有可无”记录到文档中，方便后续模型无缝衔接。

- 对当前阈值状态的明确说明:
  - 当前 `RM_TIGHTEN_SOFT_CURRENT_* / RM_TIGHTEN_PANIC_CURRENT_* / RM_TIGHTEN_ABRUPT_DELTA_*` 只是首版占位默认值。
  - 它们当前的作用是:
    - 让代码具备完整结构
    - 允许后续实机采样时有可修改入口
  - 它们当前不应被视为:
    - RM63B 的真实安全上限
    - RM63B 的真实碰撞协议触发线
    - 可以直接上线长期使用的最终阈值

- 单位与信号定义:
  - `rm_get_current_joint_current()` 返回每个关节的电流，单位为 `mA`。
  - `current_max` 定义:
    - 6 个关节绝对电流中的最大值
    - 单位仍为 `mA`
  - `current_sum` 定义:
    - 6 个关节绝对电流求和
    - 单位仍为 `mA`
    - 这是工程特征量，不是厂商定义的标准力矩单位
  - `abrupt_delta_*` 定义:
    - 连续采样窗口中的 `current_sum / current_max` 增量
    - 单位仍按 `mA` 理解
    - 它依赖采样周期，因此若后续修改 `RM_ORBIT_POLL_INTERVAL_S`，其阈值也应重新校准

- 首次上机后需要采集的原始数据:
  - 必须保存每一帧:
    - timestamp
    - 6 轴原始电流数组
    - current_sum
    - current_max
    - max_speed
    - 当前阶段标签
    - 当前 segment_deg
    - 当前 stop_policy
  - 阶段标签至少区分:
    - idle
    - free_motion
    - pre_insert
    - insert_contact_probe
    - orbit_probe
    - near_tight_probe

- 首次上机的采样顺序建议:
  1. idle baseline:
    - 工具安装完成
    - 机械臂处于任务初始姿态
    - 不接触阀门，静止采样 5~10 秒
    - 目标:
      - 获取 `idle_sum_baseline`
      - 获取 `idle_max_baseline`
  2. free motion baseline:
    - 不接触阀门
    - 执行与任务接近的空载动作:
      - init -> pre_insert 空走
      - 或小幅空载圆弧
    - 目标:
      - 获取 `motion_sum_baseline`
      - 获取 `motion_max_baseline`
    - 说明:
      - 后续旋拧判断应主要参考 `motion baseline`，而不是 `idle baseline`
  3. light contact probe:
    - 小棍刚接触但不追求真正拧紧
    - 只做极小、极慢的接触试探
    - 目标:
      - 获取“正常接触但仍安全”时的电流区间
  4. orbit probe:
    - 在人工盯防下做小角度、低速旋拧
    - 暂不追求一口气拧到底
    - 目标:
      - 获取“正常旋拧”阶段的电流与速度分布
  5. near tight probe:
    - 在非常保守的速度和步长下，逐渐接近“明显吃力”的区域
    - 目标:
      - 获取接近终点时的电流上升趋势
      - 找到明显应主动停机的保守边界

- 从采样数据得到最终阈值的思路:
  - `current_sum_baseline`:
    - 推荐使用 `free motion baseline` 中 `current_sum` 的上侧统计值
    - 例如 P95，而不是简单均值
  - `current_max_baseline`:
    - 推荐使用 `free motion baseline` 中 `current_max` 的上侧统计值
    - 例如 P95，而不是简单均值
  - `soft threshold`:
    - 应定义为“进入疑似接近拧紧区”的保守门槛
    - 推荐从:
      - 正常旋拧数据的高位区间
      - 加上适度安全余量
    - 不应直接等于“最危险时的峰值”
  - `panic threshold`:
    - 应定义为“必须主动停机，绝不继续顶”的保守门槛
    - 必须显著低于真实触发黄灯/碰撞协议的内部阈值
    - 不建议通过“故意撞进黄灯”去反推
    - 正确目标是找到自己的安全停机线，而不是机械臂理论极限线
  - `abrupt_delta threshold`:
    - 应定义为“正常旋拧不会频繁出现、而异常碰撞/错位更容易出现”的瞬时跳变门槛
    - 其数值应来自:
      - 正常旋拧过程中的 delta 分布
      - 对异常尖峰的保守区分

- 更推荐的最终阈值表达方式:
  - 相比长期使用绝对毫安值，更推荐后续演进为“基线倍率”策略:
    - `sum_ratio = current_sum / motion_sum_baseline`
    - `max_ratio = current_max / motion_max_baseline`
  - 这样可以降低以下因素导致的漂移:
    - 不同姿态
    - 不同速度
    - 工具安装差异
    - 轻微 payload 变化
  - 也就是说:
    - 当前绝对阈值仅用于首轮上机与采样
    - 最终上线时更理想的是改成“baseline + ratio”的表达

- dataflow 中环境变量的保留建议:
  - 最终应保留在 `dataflow.yml` 的核心变量:
    - `RM_ENABLE_SDK`
    - `RM_STOP_POLICY`
    - `RM_MOVE_SPEED_PERCENT`
    - `RM_ORBIT_SPEED_PERCENT`
    - `RM_TOOL_LENGTH_M`
    - `RM_TIGHTEN_COARSE_SEGMENT_DEG`
    - `RM_TIGHTEN_FINE_SEGMENT_DEG`
    - `RM_TIGHTEN_CONFIRM_REVERSE_DEG`
    - `RM_TIGHTEN_SOFT_CURRENT_*`
    - `RM_TIGHTEN_PANIC_CURRENT_*`
  - 当前可在首次上机后逐步收回代码默认值的变量:
    - `RM_ORBIT_SEGMENT_TIMEOUT_S`
    - `RM_ORBIT_POLL_INTERVAL_S`
    - `RM_ORBIT_START_SPEED_RAD_S`
    - `RM_ORBIT_SETTLE_SPEED_RAD_S`
    - `RM_ORBIT_SETTLE_COUNT`
    - `RM_TIGHTEN_CANDIDATE_HOLD_COUNT`
    - `RM_TIGHTEN_ABRUPT_DELTA_*`
    - `RM_TOOL_NAME`
    - `RM_TOOL_PAYLOAD_KG`
    - `RM_TOOL_COM_*`

- 首次上机后系统预期会发生的变化:
  - `RM_TIGHTEN_SOFT_CURRENT_* / PANIC_CURRENT_* / ABRUPT_DELTA_*` 将被真实数据替换。
  - 一部分绝对阈值未来可能被“ratio 阈值”替换。
  - `dataflow.yml` 中的 env 数量应减少，只保留真正需要现场经常调的少量参数。
  - 若后续发现“前段连续旋拧、末段细步检测”更适合实机，则 orbit 执行模式会进一步从当前首版 tighten_detect 演进。

- 交接给下一个模型时的明确工作预期:
  - 不要把当前 `RM_TIGHTEN_*` 绝对阈值当成最终值。
  - 优先补一个“原始电流/速度日志采样能力”，用于第一次上机收集 baseline。
  - 在拿到首批实机日志前，不应继续细化复杂异常恢复树。
  - 在拿到首批实机日志后，再决定:
    - soft / panic / abrupt_delta 的最终数值
    - 是否切换为 baseline-ratio 表达
    - 哪些 env 从 yml 收回代码默认值

### [2026-03-24] 代码落实：首次上机日志采样能力 + rm63b 配置收敛
- 需求背景:
  - 用户要求继续实现前面讨论但未完成的工作。
  - 当前最直接能提升后续上机效率的能力是:
    - 让 rm63b 直接产出可用于阈值标定的原始监测日志
    - 把 dataflow.yml 中 rm63b 的 env 收敛到少量核心参数
  - 这轮不扩展新状态机语义，不增加重试树。

- 本轮修改文件:
  - Det_Single_Robot/python_nodes/dora-rm63b/dora_rm63b/main.py
  - Det_Single_Robot/dataflow.yml
  - Det_Single_Robot/CONTEXT_DORA.md

- rm63b 本轮实现:
  - 新增原始监测日志能力:
    - 通过 `RM_MONITOR_LOG_PATH` 指定日志文件
    - 输出为 JSONL，一行一个样本
  - 日志样本包含:
    - timestamp
    - sample_kind
    - phase
    - task_id
    - action_type
    - currents_ma
    - current_sum_ma
    - current_max_ma
    - max_speed_rad_s
    - 以及动作相关的附加字段（如 segment_deg / theta / result / stop_policy 等）
  - 当前会记录的 sample_kind:
    - startup
    - periodic_idle
    - before_action
    - after_action
    - orbit_poll
    - segment_summary
  - 当前日志上下文会自动区分:
    - init_pose
    - pre_insert_pose
    - insert_pose
    - orbit_valve
    - retract
  - orbit 的在线轮询日志可用于后续估计:
    - baseline 电流
    - 正常旋拧负载
    - 接近终点时的负载抬升
    - panic_stop 前的保守停机线

- dataflow.yml 本轮收敛结果:
  - rm63b 现在只保留少量核心 env:
    - `RM_ENABLE_SDK`
    - `RM_MOVE_SPEED_PERCENT`
    - `RM_ORBIT_SPEED_PERCENT`
    - `RM_DIRECTION_POLARITY`
    - `RM_STOP_POLICY`
    - `RM_TARGET_TURN_DEG`
    - `RM_ORBIT_SEGMENT_DEG`
    - `RM_TIGHTEN_COARSE_SEGMENT_DEG`
    - `RM_TIGHTEN_FINE_SEGMENT_DEG`
    - `RM_TIGHTEN_CONFIRM_REVERSE_DEG`
    - `RM_TIGHTEN_SOFT_CURRENT_*`
    - `RM_TIGHTEN_PANIC_CURRENT_*`
    - `RM_TIGHTEN_MAX_TURN_DEG`
    - `RM_MONITOR_LOG_PATH`
    - `RM_USE_MANUAL_TOOL_FRAME`
    - `RM_TOOL_LENGTH_M`
  - 以下变量已不再暴露在 yml 中，改由代码默认值托管:
    - `RM_ORBIT_SEGMENT_TIMEOUT_S`
    - `RM_ORBIT_POLL_INTERVAL_S`
    - `RM_ORBIT_START_SPEED_RAD_S`
    - `RM_ORBIT_SETTLE_SPEED_RAD_S`
    - `RM_ORBIT_SETTLE_COUNT`
    - `RM_TIGHTEN_CANDIDATE_HOLD_COUNT`
    - `RM_TIGHTEN_ABRUPT_DELTA_*`
    - `RM_TOOL_NAME`
    - `RM_TOOL_PAYLOAD_KG`
    - `RM_TOOL_COM_*`

- 首次上机时的预期使用方式:
  - 若只想做 baseline 采样:
    - 启动系统
    - 让 rm63b 节点保持空闲或只做 init / pre_insert / insert
    - 从 `RM_MONITOR_LOG_PATH` 对应的 JSONL 文件中提取:
      - `periodic_idle`
      - `before_action / after_action`
  - 若要采正常旋拧数据:
    - 先用 `fixed_turn` 做小角度试探
    - 再逐步切到 `tighten_detect`
    - 从日志中的 `orbit_poll / segment_summary` 提取:
      - current_sum_ma
      - current_max_ma
      - max_speed_rad_s
      - result
      - segment_deg
  - 第一次上机的重点不是“一次跑通拧紧”，而是:
    - 先拿到可解释的原始日志
    - 再用日志回标 soft / panic / baseline

- 当前仍未完成但已明确的后续方向:
  - box-to-pose 的失败判据与置信度门限
  - 真实相机替换模拟 dora-camera
  - 真实检测替换占位 dora-qwen
  - 后续再决定是否把 rm63b 的阈值表达切换为 baseline-ratio 形式

- 验证情况:
  - 已完成人工回读，确认日志路径、上下文字段、sample_kind 与 yml 核心参数对齐。
  - 当前终端环境仍缺可直接调用的 Python 解释器，未完成本机 `py_compile` 级别语法校验。

### [2026-03-24] 代码落实：box-to-pose 安全门 + state_machine 下游拦截
- 需求背景:
  - 在进入真实相机 / 真实检测前，需要先把“坏几何结果不下发机械臂”这层补上。
  - 本轮不引入异常重试树，只补几何有效性判断与下游拒收逻辑。

- 本轮修改文件:
  - Det_Single_Robot/python_nodes/dora-box-to-pose/dora_box_to_pose/main.py
  - Det_Single_Robot/python_nodes/dora-state-machine/dora_state_machine/main.py
  - Det_Single_Robot/CONTEXT_DORA.md

- box-to-pose 本轮新增:
  - 新增几何质量评估 `evaluate_geometry_gate(...)`
  - 输出 metadata 中新增:
    - `geometry_valid`
    - `gate_reason`
    - `confidence`
    - `confidence_circle`
    - `confidence_inner`
    - `confidence_edges`
    - `confidence_pairs`
    - `confidence_depth`
    - `confidence_normal`
    - `confidence_junction`
    - `outer_radius_ratio`
    - `inner_radius_ratio`
    - `edge_count`
    - `pair_count`
    - `junction_radius_px`
    - `junction_radial_error`
  - 当前 gate 主要检查:
    - center / junction 深度是否有效
    - normal 是否来自 `depth_plane_fit`
    - 是否检测到 6 个 spoke 边缘与 3 对候选边
    - `selected_side` 是否有效
    - `junction_method` 是否仍为真实 `directional_topmost`
    - `inner_radius / outer_radius` 比例是否落在合理区间
    - `junction` 是否仍落在估计内圈附近
  - 当前 `confidence` 不再只是外圆置信度，而是 circle / inner / edges / pairs / depth / normal / junction 的组合分数。

- state_machine 本轮新增:
  - `handle_valve_geometry()` 先检查 `task_id`，跳过陈旧几何结果。
  - 读取 `geometry_valid` 与 `confidence`。
  - 若 `geometry_valid == 0`，直接 fail 并 reset，不发送任何机械臂动作。
  - 若 `confidence < VALVE_GEOMETRY_MIN_CONFIDENCE`，直接 fail 并 reset。
  - 当前代码默认:
    - `VALVE_GEOMETRY_MIN_CONFIDENCE = 0.58`
  - 该阈值目前只放在代码默认值里，未暴露到 `dataflow.yml`。

- 当前实际效果:
  - 真实视觉链路接入前，系统已经具备“坏几何结果阻断”能力。
  - 但这也意味着:
    - 现有的模拟 `dora-camera`
    - 现有的占位 `dora-qwen`
    - 很可能无法长期通过这层 gate
  - 这是预期行为，因为当前占位图像与 bbox 本来就不应被当成真实上机几何输入。

- 对后续模型的明确交接:
  - 下一阶段若继续实现，应优先补:
    - `dora-box-to-pose` 的正视化与更稳内圆估计
    - 真实相机替换模拟 `dora-camera`
    - 真实检测替换占位 `dora-qwen`
  - 在真实视觉链路接入前，不要把当前 `geometry_valid/confidence` 判据误认为“已经在假数据上全部跑通”。
  - 若后续需要现场微调，可考虑再决定是否把 `VALVE_GEOMETRY_MIN_CONFIDENCE` 暴露到 yml，但当前先不扩张配置面。

- 验证情况:
  - 已完成人工回读，确认 box-to-pose 新 metadata 与 state_machine 拦截逻辑已对齐。
  - 当前终端环境仍缺可直接调用的 Python 解释器，未完成本机 `py_compile` 级别语法校验。

### [2026-03-24] 代码落实：真实 camera 节点 + 可联网 qwen 节点
- 需求背景:
  - 用户要求开始实现 `dora-camera` 与 `dora-qwen`，替换当前占位实现。
  - 相机型号目标为奥比中光 Gemini 系列，仓库中已有 `pyorbbecsdk` 与历史 `dora-camera` 可参考。
  - Qwen 侧希望先走“可联网、可替换服务商、后续由用户补 API 信息”的方式，不在代码里锁死某一家平台。

- 本轮修改文件:
  - Det_Single_Robot/python_nodes/dora-camera/dora_camera/main.py
  - Det_Single_Robot/python_nodes/dora-qwen/dora_qwen/main.py
  - Det_Single_Robot/dataflow.yml
  - Det_Single_Robot/CONTEXT_DORA.md

- camera 节点本轮实现:
  - `dora-camera` 不再只是固定色块模拟图。
  - 当前优先尝试真实 Orbbec/Gemini:
    - 使用 `Pipeline + Config`
    - 可选 `frame_sync`
    - 默认 `CAMERA_ALIGN_MODE=filter`
    - 深度默认对齐到彩色图坐标系，满足当前 `qwen bbox -> box-to-pose depth sampling` 的像素对齐前提
  - 当前支持的回退逻辑:
    - 若本机无法导入/启动 Orbbec SDK，则在 `CAMERA_SIMULATE_IF_UNAVAILABLE=1` 时自动回退到模拟相机
    - 模拟相机现在会生成“更像阀门手轮”的外圆 + 内圆 + 3 spoke 图，而不是旧版红方块
  - 当前输出:
    - `image_depth`: `bgr8`
    - `depth`: 单位米的 `float32`
    - depth metadata 现在包含:
      - `focal`
      - `resolution`
      - `depth_scale_reported`
      - `depth_scale_used`
      - `depth_aligned_to=color`
      - `camera_backend`
      - `camera_name`
  - 当前默认 env:
    - `CAMERA_BACKEND=orbbec`
    - `CAMERA_SIMULATE_IF_UNAVAILABLE=1`
    - `CAMERA_ENABLE_SYNC=1`
    - `CAMERA_ALIGN_MODE=filter`
    - `CAMERA_COLOR_WIDTH=1280`
    - `CAMERA_COLOR_HEIGHT=720`
    - `CAMERA_DEPTH_WIDTH=640`
    - `CAMERA_DEPTH_HEIGHT=480`
    - `CAMERA_FPS=30`
  - 说明:
    - 当前代码会先尝试正常 `import pyorbbecsdk`
    - 同时把仓库根目录加入 `sys.path`，便于复用仓库内 SDK
    - 但需要注意：仓库里的 `pyorbbecsdk` 现有内容看起来更像 Linux 编译产物；若当前机器是 Windows/PowerShell 环境，实机最终很可能仍需要用户在本机准备可用的 Orbbec Python SDK 环境

- qwen 节点本轮实现:
  - `dora-qwen` 不再只是固定中心框。
  - 当前实现为“通用 OpenAI-compatible 视觉接口”:
    - 接收 `image_depth`
    - 在收到 `vision_trigger` 时，将最新彩图编码为 `data:image/jpeg;base64,...`
    - 通过 HTTP POST 调用远端 `/chat/completions` 风格接口
    - 要求模型返回 JSON bbox
  - 当前支持的配置:
    - `QWEN_MODE=api`
    - `QWEN_API_URL`
    - `QWEN_API_KEY`
    - `QWEN_MODEL`
    - `QWEN_REQUEST_TIMEOUT_S`
    - `QWEN_MIN_SCORE`
    - `QWEN_ALLOW_CENTER_FALLBACK`
    - `QWEN_DEBUG_FIXED_BBOX`（代码已支持，当前未暴露到 yml）
  - 当前 bbox metadata 新增:
    - `detector_source`
    - `detector_reason`
    - `detector_score`
    - `detector_model`
  - 当前回退逻辑:
    - 若 API 未配置、网络请求失败、或返回 bbox 不可用
    - 且 `QWEN_ALLOW_CENTER_FALLBACK=1`
    - 则退回中心框，保证链路不至于直接卡死
  - 说明:
    - 当前代码没有锁定具体服务商，后续可接任意兼容 `chat/completions` 的视觉大模型网关
    - 这正是为了等待用户后续补实际可用的平台信息

- 当前还需要用户后续补充的信息:
  - Orbbec/Gemini 实机侧:
    - 本机最终可用的 Orbbec Python SDK 安装方式或现成运行环境
    - 若仓库内 `pyorbbecsdk` 不能直接用，则需要知道你准备用系统安装版还是单独 venv
  - Qwen/API 侧:
    - `QWEN_API_URL`
      - 这里需要的是“完整请求 URL”，不是平台主页
      - 例如某个兼容 `chat/completions` 的接口地址
    - `QWEN_API_KEY`
    - `QWEN_MODEL`
      - 你实际想调用的视觉模型名
    - 若服务商不是标准 OpenAI-compatible 格式，则需要再改请求 payload

- 对后续模型的明确交接:
  - 下一步优先验证:
    - `dora-camera` 在当前机器上是否能成功启动 Gemini/Orbbec
    - `image_depth` 与 `depth` 是否真对齐
    - `dora-qwen` 在没有 API 信息时是否按预期退回中心框
  - 一旦用户补齐 API 信息，应优先把:
    - `QWEN_API_URL`
    - `QWEN_API_KEY`
    - `QWEN_MODEL`
    填入 `dataflow.yml`
  - 当远端视觉接口真正可用后，应考虑把:
    - `QWEN_ALLOW_CENTER_FALLBACK`
    从 `1` 改到 `0`
    避免真实上机时悄悄退回占位框

- 验证情况:
  - 已完成人工回读，确认两个节点都已从“纯占位”升级为“真实主线 + 回退”结构。
  - 当前终端环境仍缺可直接调用的 Python 解释器，未完成本机 `py_compile` 级别语法校验。

### [2026-03-25] 安全决策覆盖：camera / qwen 改为 fail-fast，移除关键退避机制
- 决策背景:
  - 用户明确否决在关键输入节点使用回退机制。
  - 原因:
    - `camera` 若拿不到真实视频流，就不应该再伪造任何图像/深度
    - `qwen` 若拿不到真实 API 结果，就不应该再输出中心框或调试框
    - 这些退避结果会把不可信输入继续传给下游，存在机械臂误动作风险

- 本轮修改文件:
  - Det_Single_Robot/python_nodes/dora-camera/dora_camera/main.py
  - Det_Single_Robot/python_nodes/dora-qwen/dora_qwen/main.py
  - Det_Single_Robot/dataflow.yml
  - Det_Single_Robot/CONTEXT_DORA.md

- camera 节点当前口径:
  - 只允许真实 `orbbec` 后端
  - 若 `pyorbbecsdk` 无法导入，直接报错退出
  - 若 Orbbec 相机无法启动，直接报错退出
  - 若运行中拿不到 frame / 拿不到 color 或 depth / 对齐失败，直接抛错，不再继续 silently skip
  - 已移除:
    - 自动退回模拟相机
    - 自动生成阀门样例图
    - `CAMERA_SIMULATE_IF_UNAVAILABLE`

- qwen 节点当前口径:
  - 只允许 `QWEN_MODE=api`
  - 启动时必须同时提供:
    - `QWEN_API_URL`
    - `QWEN_API_KEY`
    - `QWEN_MODEL`
  - 若缺少上述任一项，节点直接启动失败
  - 若远端请求报错、返回空 bbox、或 score 低于 `QWEN_MIN_SCORE`，直接抛错，不再输出任何占位 bbox
  - 已移除:
    - 自动退回中心框
    - 调试固定框回退
    - `QWEN_ALLOW_CENTER_FALLBACK`

- dataflow.yml 同步变化:
  - 已删除 `CAMERA_SIMULATE_IF_UNAVAILABLE`
  - 已删除 `QWEN_ALLOW_CENTER_FALLBACK`
  - 当前 `QWEN_API_URL / QWEN_API_KEY / QWEN_MODEL` 默认仍为空，这意味着在用户补齐之前，`dora-qwen` 将按预期直接启动失败

- 对后续模型的明确交接:
  - 之后不要再恢复 camera/qwen 的自动 fallback，除非用户明确要求
  - 当前系统设计优先级是:
    - 没有真实输入 -> 直接失败
    - 不让任何伪造 bbox / 伪造图像流继续流向机械臂
  - 若后续要做调试能力，应采用:
    - 显式的独立调试模式
    - 或完全独立的 mock dataflow
    - 而不是在正式节点内部静默回退

- 验证情况:
  - 已完成人工回读，确认 `camera` 与 `qwen` 的回退代码路径已被移除。
  - 当前终端环境仍缺可直接调用的 Python 解释器，未完成本机 `py_compile` 级别语法校验。

### [2026-03-26] 接入策略确定：qwen 优先走 ModelScope API-Inference
- 决策背景:
  - 用户确认暂不走本地 VL 模型，优先尝试网络调用。
  - 已调研 ModelScope / 魔搭社区:
    - 支持 API-Inference
    - 提供 OpenAI-compatible `/v1/chat/completions`
    - 也支持本地 `transformers + modelscope snapshot_download`，但当前主线不采用

- 本轮代码与配置调整:
  - `dora-qwen` 现在默认按 ModelScope 口径理解配置:
    - `QWEN_API_URL` 默认值改为 `https://api-inference.modelscope.cn/v1`
    - 代码会自动补全为 `/chat/completions`
  - `dora-qwen` 现在支持以下密钥别名:
    - `QWEN_API_KEY`
    - `MODELSCOPE_SDK_TOKEN`
    - `MODELSCOPE_API_TOKEN`
  - `dora-qwen` 现在支持以下模型名别名:
    - `QWEN_MODEL`
    - `MODELSCOPE_MODEL_ID`
  - `dataflow.yml` 当前默认模板:
    - `QWEN_API_URL: https://api-inference.modelscope.cn/v1`
    - `QWEN_MODEL: Qwen/Qwen2-VL-7B-Instruct`
    - `QWEN_API_KEY: ""` 仍需用户补

- 当前对用户的最小要求:
  - 至少补齐一项密钥:
    - `QWEN_API_KEY`
      或
    - `MODELSCOPE_SDK_TOKEN`
  - 若默认模型不可用或效果不佳，可改:
    - `QWEN_MODEL=Qwen/Qwen2-VL-2B-Instruct`
      或其他你在 ModelScope 控制台实际可调用的 VL 模型 ID

- 对后续模型的明确交接:
  - 当前 `dora-qwen` 仍保持 fail-fast:
    - 没有 token -> 启动失败
    - API 报错 -> 调用失败
    - bbox 不合法 / score 太低 -> 直接抛错
  - 若后续需要对接其他平台，不必重写节点，只需优先检查:
    - 是否兼容 OpenAI `/chat/completions`
    - 是否接受 `image_url` 中的 data URL
  - 在 ModelScope 真正跑通前，不要再引入任何 bbox 回退机制。

### [2026-03-26] 本地配置推进：ModelScope key 已写入 dataflow，camera/qwen 依赖声明补齐
- 本轮变更:
  - 用户提供了长期 ModelScope 访问令牌。
  - 当前工作区曾临时将 `QWEN_API_KEY` 写入 `Det_Single_Robot/dataflow.yml` 以便直接测试 ModelScope API-Inference。
  - 在准备迁移到 Ubuntu / 推送 git 前，已再次清空该字段，避免把明文密钥推到远端仓库。
  - 后续推荐通过环境变量提供:
    - `MODELSCOPE_SDK_TOKEN`
    - 或 `QWEN_API_KEY`
  - 为避免运行时缺少 `cv2`，已将以下节点的 `pyproject.toml` 补充 `opencv-python-headless`:
    - `python_nodes/dora-camera`
    - `python_nodes/dora-qwen`

- 重要说明:
  - 文档中不记录明文密钥。
  - 当前是“本地工作区已配置”的状态，不应把该密钥继续复制到其他文档或对话中。

- 对后续模型的明确交接:
  - 现在 `dora-qwen` 已不再卡在“缺 token”这一层。
  - 下一步优先验证的，不再是配置是否齐全，而是:
    - ModelScope 当前模型 ID 是否可直接调用
    - `image_url` 的 data URL 形式是否被接口接受
    - 相机节点在当前机器上能否成功导入并启动 Orbbec SDK

### [2026-03-26] 代码落实：rerun 调试可视化补全 + 上机标定前置判断
- 本轮修改文件:
  - Det_Single_Robot/python_nodes/dora-rerun/dora_rerun/main.py
  - Det_Single_Robot/CONTEXT_DORA.md

- rerun 本轮新增:
  - bbox 标签现在会显示:
    - `vision_stage`
    - `detector_source`
    - `detector_score`
  - `valve_geometry` 可视化现在会显示:
    - `center`
    - `junction`
    - `outer_ring`
    - `inner_ring`
    - `center -> junction` 连线
    - 由 `theta_pairs_deg` 反算出的 6 个候选点
    - `geometry_valid / confidence / gate_reason` 摘要标签
  - 当前目标:
    - 让现场调参时可以直接看出:
      - bbox 是否框对
      - 内外圆是否估对
      - 6 个候选点是否合理
      - 最终 `junction` 是否落在预期边缘
      - 当前几何 gate 为什么通过/为什么失败

- 当前是否可以开始上机做一些参数标定:
  - 结论:
    - 若指“视觉链路与几何链路”的首轮标定/联调，可以开始，但前提是先打通两个运行时阻塞:
      - `dora-camera` 能在当前机器上成功启动 Orbbec/Gemini
      - `dora-qwen` 能从 ModelScope API 正常返回 bbox
    - 若指“真实机械臂带工具去做接触式 motion 标定/插入标定/旋拧标定”，当前仍不建议直接开始，除非再满足:
      - 真手眼参数已填入 `HAND_EYE_RIGHT_R/T`
      - `RM_ENABLE_SDK=1`
      - 工具已实际安装
      - 先通过无接触 dry-run 验证 `init -> vision -> pre_insert -> insert`

- 现在仍存在的硬阻塞，主要不是代码缺失，而是运行环境/参数未落地:
  - Orbbec Python SDK 在当前机器上是否真可导入/驱动相机
  - ModelScope API 当前模型 ID 与返回格式是否可直接用于我们的 bbox prompt
  - 手眼标定真值是否已写入环境
  - RM 真机联机是否已开启

- 当前已不再是硬阻塞、可后移的项:
  - `box-to-pose` 的正视化与更稳内圆估计
    - 这会提升鲁棒性，但不阻止第一轮视觉联调
  - `rm63b` 的最终 tighten 阈值标定
    - 这会影响后续真拧紧策略，但不阻止先做视觉/插入/小角度试探前的准备工作

- 对后续模型的明确交接:
  - 现在最值得优先验证的是“运行时硬阻塞”而不是继续堆更多代码:
    - camera 是否出真实流
    - qwen 是否出真实 bbox
    - rerun 中这几层几何是否都能看到
  - 一旦这三件事跑通，就可以开始第一轮非危险参数标定:
    - bbox / geometry 观察
    - `pre_insert_distance`
    - `insert_depth`
    - `tangential_clearance`
    - 手眼结果 sanity check

### [2026-03-30] 迁移到 Ubuntu 前的最后交接与 Git 管理建议
- 当前主线状态:
  - `Det_Single_Robot` 已具备首轮上机联调所需的代码骨架:
    - `camera -> qwen -> box-to-pose -> rerun`
    - `state_machine -> rm63b`
  - 当前最重要的真实验证顺序仍然是:
    1. 相机真实出流
    2. ModelScope bbox 返回
    3. rerun 中确认 geometry
    4. 手眼参数生效
    5. `RM_ENABLE_SDK=1` 后做 dry-run
  - 当前最关键的剩余工程风险，仍是:
    - 视觉几何稳定性
    - 插入接触位是否正确
    - 小角度旋拧方向与安全停机

- Git 管理建议:
  - 当前仓库根目录 `demo/demo/demo` 已补 `.gitignore`
  - 当前 Windows 环境未发现可直接调用的 `git`
  - 当前目录此前也不是一个已初始化的 git 仓库
  - 因此迁移到 Ubuntu 的推荐做法是:
    - 在当前工程根目录初始化 git
    - 首次提交
    - 推送到远端仓库（GitHub / GitLab / Gitee / 自建）
    - 在 Ubuntu 上直接 `git clone`

- 推荐作为 git 仓库根目录的路径:
  - `demo/demo/demo`
  - 原因:
    - 这里包含 `Det_Single_Robot`
    - 也包含 `pyorbbecsdk`
    - 还包含 `hand_eye_calibration_gemini335_gen72`
    - 换系统后最不容易缺依赖目录

- Ubuntu 上首次拉取后的优先动作:
  1. 安装 git / python / pip / venv
  2. `git clone` 远端仓库
  3. 创建 venv 并安装各节点依赖
  4. 先单独验证:
     - `dora-camera`
     - `dora-qwen`
  5. 再启动整条 `dataflow.yml`

- 当前不建议在文档中继续保存的内容:
  - 明文 API key
  - 任何临时手工调试 token

- 换系统后优先检查项:
  - `pyorbbecsdk` 在 Ubuntu 上是否可正常 import
  - ModelScope API 是否能接受当前请求格式
  - `dora-rerun` 是否能正常显示外圆/内圆/候选点
  - `HAND_EYE_RIGHT_R/T` 是否已替换成真实值
  - `RM_ENABLE_SDK` 是否仍为 `0`

- 给后续模型的最后嘱咐:
  - 不要恢复 camera/qwen 的 fallback
  - 不要把“tighten 阈值”理解成阀门固定扭矩
  - 当前最值得先看的是:
    - 视觉结果是否可信
    - junction 是否选对
    - pre_insert / insert 是否对
  - 在没有完成上述验证前，不要过早扩展复杂重试状态机

### [2026-04-01] Ubuntu 环境引导完成：dora311 + Dora 0.3.12 + 本地 SDK 接入修复
- 需求背景:
  - 用户已切换到 Ubuntu 22.04，需要把当前主工程在本机环境中真正拉到“可运行准备态”。
  - 目标不是直接启动整条任务流，而是先完成当前主线所需的 Python 环境、Dora 版本、相机绑定和机械臂 Linux 库接入。

- 本轮修改文件:
  - `Det_Single_Robot/python_nodes/dora-rm63b/pyproject.toml`
  - `Det_Single_Robot/python_nodes/dora-camera/dora_camera/main.py`
  - `pyorbbecsdk/CMakeLists.txt`
  - `Det_Single_Robot/CONTEXT_DORA.md`

- 本轮环境与依赖动作:
  - 用户已创建 conda 环境:
    - `dora311`
    - Python `3.11.15`
  - 在 `dora311` 中安装并验证:
    - `dora-rs-cli==0.3.12`
    - `dora-rs==0.3.12`
    - `numpy==1.26.4`
    - `pyarrow`
    - `opencv-python-headless`
    - `rerun-sdk`
    - `pybind11==2.11.0`
    - `pybind11-global==2.11.0`
  - 当前确认:
    - `conda run -n dora311 dora --version` -> `dora-cli 0.3.12`
    - 该版本与仓库 README / build 文档保持一致

- 本轮代码与工程修复:
  - `dora-rm63b` 打包修复:
    - 显式声明 setuptools packages:
      - `dora_rm63b`
      - `Robotic_Arm`
    - 解决 Ubuntu 下 editable install 时 “Multiple top-level packages discovered” 问题
  - `pyorbbecsdk/CMakeLists.txt` 修复:
    - 删除对旧 conda 环境 `dora` 的硬编码
    - 改为通过当前 `Python3_EXECUTABLE` 动态解析 `pybind11.get_cmake_dir()`
    - 使其可在 `dora311` 中正确配置和编译
  - `dora-camera` 导入路径修复:
    - 优先将 `pyorbbecsdk/install/lib` 加入 `sys.path`
    - 避免仓库根目录同名 `pyorbbecsdk/` 文件夹以 namespace 形式遮蔽真实扩展模块

- 本轮 Linux 动态库接入:
  - 为当前仓库补齐 RM63B Linux 侧库目录:
    - `Det_Single_Robot/python_nodes/dora-rm63b/Robotic_Arm/libs/linux_x86/libapi_c.so`
  - 为当前仓库补齐 Orbbec SDK Linux 侧库目录:
    - `pyorbbecsdk/sdk/lib/linux_x64/*`
  - 说明:
    - 从用户机器上已有的同类工程中复用 Linux 版本库文件
    - `libOrbbecSDK.so` / `libOrbbecSDK.so.1.10` / `libdepthengine.so` 最初为文本形式的“伪链接文件”
    - 已在当前仓库中恢复为正确的 Linux 符号链接

- `pyorbbecsdk` 本轮结果:
  - 已在 `dora311` 下成功完成:
    - CMake configure
    - build
    - install
  - 产物已落到:
    - `pyorbbecsdk/install/lib/pyorbbecsdk.cpython-311-x86_64-linux-gnu.so`
    - 以及配套 `libOrbbecSDK.so* / libdepthengine.so* / liblive555.so / libob_usb.so`
  - 已将本地 `pyorbbecsdk` 安装进 `dora311`

- 本轮验证结果:
  - `conda run -n dora311 python -c "import dora, pyarrow, numpy, cv2, rerun"` 通过
  - `Det_Single_Robot/python_nodes` 全部通过 `compileall`
  - `conda run -n dora311 python -c "from pyorbbecsdk import Pipeline, Config, AlignFilter"` 通过
  - `conda run -n dora311 python -c "from dora_camera.main import ORBBEC_AVAILABLE"` 返回 `True`
  - `PYTHONPATH=Det_Single_Robot/python_nodes/dora-rm63b conda run -n dora311 python -c "from Robotic_Arm.rm_robot_interface import RoboticArm"` 通过
  - 当前主工程节点入口已确认存在:
    - `dora-camera`
    - `dora-qwen`
    - `dora-box-to-pose`
    - `dora-rm63b`
    - `dora-state-machine`
    - `dora-udp-bridge`
    - `dora-rerun`

- 关于 `dora build` 的当前状态:
  - 在 `PIP_NO_BUILD_ISOLATION=1` 前提下，`dora build Det_Single_Robot/dataflow.yml` 已不再受网络拉取 `setuptools` 阻塞
  - 仍观察到少量 editable reinstall 噪声:
    - `dora-box-to-pose`
    - `dora-state-machine`
  - 但当前实际入口脚本与 import 均已存在，说明环境主线已进入“可运行准备态”

- 当前仍未完成 / 仍需用户配置:
  - `Det_Single_Robot/dataflow.yml` 中 `QWEN_API_KEY` 仍为空
  - 未执行整条 dataflow 的实机启动验证
  - 未在当前机器上确认:
    - 相机物理连接与出流
    - RM63B 控制器网络连通
    - 真手眼参数 `HAND_EYE_RIGHT_R/T`

- 建议的下一步顺序（Ubuntu 主线）:
  1. 补 `MODELSCOPE_SDK_TOKEN` 或 `QWEN_API_KEY`
  2. 单独验证 `dora-camera`
  3. 单独验证 `dora-qwen`
  4. 打开 `dora-rerun` 检查 bbox / valve_geometry
  5. 回填 `HAND_EYE_RIGHT_R/T`
  6. 保持 `RM_ENABLE_SDK=0` 做 dry-run
  7. 最后再切 `RM_ENABLE_SDK=1`

- 风险与待办:
  - `dora build` 虽已可推进，但 editable reinstall 过程仍有脚本元数据噪声，后续若反复重建可再做一次 packaging 收敛
  - 当前相机 Python 绑定已可导入，不等于设备一定能正常出流
  - 当前机械臂 Python SDK 已可导入，不等于控制器一定在线

### [2026-04-03] 代码落实：eye-in-hand 改为 F0 冻结法兰局部规划，RM63B 持有 `base<-F0` 快照执行
- 背景:
  - 用户已完成“相机相对法兰”的 eye-in-hand 手眼标定。
  - 当前物理结构不是固定 `camera->base`，而是 `camera->flange`。
  - 需要把旧的“state_machine 直接把视觉点转到 base”改成:
    - state_machine 在冻结法兰局部系 `F0` 下规划
    - RM63B 在 init_pose 到位后冻结 `base<-F0` 快照并负责 lifting 到 base 执行

- 本轮修改文件:
  - `Det_Single_Robot/python_nodes/dora-state-machine/dora_state_machine/main.py`
  - `Det_Single_Robot/python_nodes/dora-rm63b/dora_rm63b/main.py`
  - `Det_Single_Robot/CONTEXT_DORA.md`

- state_machine 本轮实现:
  - `HAND_EYE_RIGHT_R/T` 的语义改为:
    - `camera -> flange`
    - 不再当作固定 `camera -> base`
  - `handle_valve_geometry()` 现在将 `center / junction / normal` 转为 `F0=flange0` 局部表达。
  - `pre_insert / insert` 仍按冻结公式构造:
    - `P_tcp_work = J + s(r+c_t)e_t - d_ins n_front`
  - 但输出的 `arm_target_pose` 不再是 base 系位姿，而是:
    - `frame=flange0`
    - `target_semantics=tcp_pose_in_f0`
  - `orbit_valve / retract` 的几何 metadata 也改为 `flange0` 局部表达。
  - 删除了旧版冗余的 `APPROACH_RPY_DEG` 依赖:
    - 当前版本保持“插入/旋拧姿态 = init_pose 冻结姿态”
    - 局部目标 pose 的 rpy 固定为 `0,0,0`

- rm63b 本轮实现:
  - `init_joint` 成功后立即冻结一次 `flange0` 快照:
    - 内部保存 `frozen_flange_pose_base`
  - 快照求解做了兼容处理:
    - 优先结合 `rm_get_current_arm_state()['pose']`
    - `rm_algo_forward_kinematics(joint)`
    - `rm_algo_tool2end(state_pose)`
    - 自动判别当前状态 pose 更像法兰还是 TCP，尽量回收到法兰 pose
  - 收到 `frame=flange0` 的 `arm_target_pose` 时:
    - 先把局部 TCP 目标 lifting 到 base
    - 再交给 `rm_movej_p / rm_movel`
  - 收到 `frame=flange0` 的 `orbit_valve / retract` 时:
    - 先把 `center / normal` 从局部系 lifting 到 base
    - 再复用原有 orbit / retract 执行逻辑
  - 仍保留控制器 tool frame:
    - `RM_USE_MANUAL_TOOL_FRAME=1`
    - `RM_TOOL_LENGTH_M=0.15`
    - 当前假设绝对 pose 指令按 TCP 解释，从而由控制器完成“法兰落后棍尖”的长度补偿

- 当前冻结后的坐标语义:
  - `F0`:
    - init_pose 到位、触发视觉那一刻的法兰局部系
  - `valve_geometry`:
    - 仍来自视觉/相机系
  - state_machine 内部:
    - 先做 `camera -> F0`
    - 再在 `F0` 中构造 TCP 工作位
  - rm63b 内部:
    - 用 `base <- F0` 快照把局部 TCP 目标 lifting 到 base
    - 交由控制器 tool frame 解释成真实法兰/关节执行

- 当前仍保留的实现边界:
  - 当前版本假设:
    - 插入/旋拧姿态与 init_pose 对齐
    - 不在局部系里再叠加额外相对转角
  - 若后续需要“局部系内再加姿态模板”，需补充:
    - 非零局部 rpy 的严格旋转合成语义
  - 当前版本尚未引入:
    - 插入后的 contact_probe
    - 重识别/重规划闭环

- 本轮本地验证:
  - `python -m py_compile Det_Single_Robot/python_nodes/dora-state-machine/dora_state_machine/main.py` 通过
  - `python -m py_compile Det_Single_Robot/python_nodes/dora-rm63b/dora_rm63b/main.py` 通过

### [2026-04-03] 代码补充：单阀门本机双通信测试脚本与 packet 驱动姿态模板
- 本轮新增:
  - `Det_Single_Robot/scripts/mock_chassis_single_valve.py`
  - `Det_Single_Robot/scripts/single_valve_packet.json`

- 目的:
  - 为 Ubuntu 本机联调提供“模拟底盘 -> UDP Bridge -> Dora 主链 -> UDP 回执”的完整闭环。
  - 当前仅覆盖单阀门测试。
  - 便于先验证:
    - `task_packet`
    - `init_joint`
    - `approach_rpy_rad`
    - `bridge_reply`

- 当前单阀门默认模板:
  - `valve_id = 1`
  - `init_joint = [-3.261, 102.128, -162.527, -0.188, -30.489, 0.600]`
  - `approach_rpy_rad = [-2.685, -1.554, 2.626]`
  - `init_pose_base(mm/rad)`:
    - `x = -147.277`
    - `y = 8.583`
    - `z = 350.429`
    - `rx = -2.685`
    - `ry = -1.554`
    - `rz = 2.626`
  - 默认 `direction = ccw`
  - 默认 `stop_policy = fixed_turn`
  - 默认 `target_turn_deg = 10.0`

- state_machine 本轮补充:
  - 新增 `approach_rpy_rad` 解析:
    - 优先从 `task_packet` 读取:
      - `approach_rpy_rad`
      - `approach_rpy`
      - `rpy_rad`
      - `rpy`
      - 或 `init_pose_base.rx/ry/rz`
    - 若缺失，则回退到 `DEFAULT_APPROACH_RPY_RAD`
  - `arm_target_pose` 现在会把目标 base 姿态模板写入 metadata:
    - `base_rx`
    - `base_ry`
    - `base_rz`
  - `arm_action` 也会显式携带同一组 `base_rx/base_ry/base_rz`
  - 这意味着当前版本的 `pre_insert / insert / orbit / retract` 执行姿态都由 packet 提供的 base-rpy 模板驱动，符合“每个阀门都有自己的先验正视姿态模板”的约束。

- dataflow 本轮补充:
  - `state_machine.env` 新增:
    - `DEFAULT_APPROACH_RPY_RAD = -2.685,-1.554,2.626`
    - `HAND_EYE_RIGHT_R = -0.0106993,-0.99978037,-0.01802042,0.99994178,-0.0106723,-0.00159389,0.00140122,-0.01803642,0.99983635`
    - `HAND_EYE_RIGHT_T = 0.09300458,-0.01020308,0.03546184`

- rm63b 本轮补充:
  - 收到 `arm_target_pose(frame=flange0)` 后:
    - 先做 `F0 -> base`
    - 再用 metadata 中的 `base_rx/ry/rz` 覆盖目标姿态
  - 收到 `arm_action(orbit_valve/retract)` 后:
    - 也会显式解析 metadata 中的 `base_rx/ry/rz`
    - `orbit` 圆弧段姿态与 `retract` 的平移姿态都保持同一组 base-rpy 模板
  - 因此当前执行语义是:
    - 位置来自 `F0` 局部几何 lifting
    - 姿态来自底盘 packet 的先验 base-rpy 模板

- 建议的单阀门联调方式:
  1. 启动 Dora 主链
  2. 确认 `dora-udp-bridge` 在监听 `9100`
  3. 查看可用阀门姿态:
     - `python Det_Single_Robot/scripts/mock_chassis_single_valve.py --list-valves`
  4. 选择目标阀门并发送:
     - 旧阀门姿态: `python Det_Single_Robot/scripts/mock_chassis_single_valve.py --valve-id 1`
     - 新阀门姿态: `python Det_Single_Robot/scripts/mock_chassis_single_valve.py --valve-id 2`
     - 只打印不发送: `python Det_Single_Robot/scripts/mock_chassis_single_valve.py --valve-id 2 --dry-run`
  5. 观察:
     - `task_packet` 是否被接收
     - `init_pose` 是否完成并回执
     - `vision_trigger / valve_geometry / pre_insert / insert / orbit / retract`
     - 最终 `bridge_reply`

- 本轮本地验证:
  - `python -m py_compile Det_Single_Robot/scripts/mock_chassis_single_valve.py` 通过
  - `single_valve_packet.json` 已通过本地 JSON 解析

### [2026-04-03] 相机排障补丁：修复 Orbbec depth buffer 非连续内存崩溃，并收紧 numpy/opencv 依赖
- 现象:
  - `dora build Det_Single_Robot/dataflow.yml` 后，环境被重新解析为:
    - `numpy = 2.4.4`
    - `opencv-python-headless = 4.13.0.92`
  - 随后运行 `pyorbbecsdk/examples/depth_viewer.py`，相机流已启动，但在:
    - `np.frombuffer(depth_frame.get_data(), dtype=np.uint16)`
    - 报错 `ValueError: ndarray is not C-contiguous`
  - 同时当前 `cv2` 构建信息为:
    - `GUI: NONE`
    - 说明即使 buffer 崩溃修掉，后续 `imshow` 也仍会因为 headless OpenCV 失去窗口能力

- 本轮代码修复:
  - `Det_Single_Robot/python_nodes/dora-camera/dora_camera/main.py`
    - 同样补齐深度帧 buffer 规范化逻辑
    - 避免正式 `dora-camera` 节点在读取深度时撞到同类错误
  - 保持 `pyorbbecsdk/examples/*` 示例代码不改
    - 这类 viewer 崩溃视为环境/SDK 示例兼容问题
    - 当前只修系统 dataflow 真正会用到的 `dora-camera`

- 本轮依赖约束收紧:
  - 以下节点的 `numpy` 统一改为:
    - `>=1.22.4, <2.0`
  - `dora-box-to-pose / dora-camera / dora-qwen` 的 OpenCV 依赖改为:
    - `opencv-python >=4.8.0, <4.12`
    - 不再声明 `opencv-python-headless`
  - 目的:
    - 避免 `dora build` 把当前工作环境抬到 `numpy 2.x`
    - 避免重新装回 headless OpenCV 导致本机 viewer 无法弹窗

- 当前判断:
  - 相机链路本身已经起来:
    - 日志中已到 `Pipeline start done`
  - 当前崩溃不在 SDK 发现设备阶段
  - 而在 Python 侧 depth buffer 取数方式与依赖版本漂移

### [2026-04-12] box-to-pose 几何纠偏：slot 改为 inside-corner 解析解，外圆拟合改为抗附着物鲁棒拟合
- 需求背景:
  - 恢复长对话后，当前主 blocker 已明确不是 DINO/SAM2 粗感知，而是 `dora-box-to-pose` 生成的 `slot_center` 仍会落进金属里。
  - 最新在线 run `019d75cf-e2a9-7b0a-af35-33a8252a781e` 的直接症状是:
    - `reason=slot_gap_0.00,slot_free_0.28`
  - 同时恢复摘要已指出:
    - `minEnclosingCircle` 会被底部支撑/附着物污染，带偏圆心和半径。

- 修改文件:
  - `Det_Single_Robot/python_nodes/dora-box-to-pose/dora_box_to_pose/main.py`

- 关键改动:
  - 外圆拟合:
    - 新增 `fit_circle_from_three_points()`
    - 新增 `fit_circle_least_squares()`
    - 新增 `robust_fit_outer_circle()`
    - `fit_outer_circle()` 不再只用 `minEnclosingCircle`，而是先用其给半径 hint，再对外轮廓做 `RANSAC + least squares` 圆拟合。
    - 新 metadata:
      - `circle_method`
      - `circle_inlier_ratio`
      - `circle_residual_px`
  - slot 几何:
    - `compute_slot_candidate()` 不再使用“从 junction 沿径向外推再加切向偏移”的旧近似。
    - 当前实现改为 `inner ring + spoke edge` 的 inside-corner 解析解:
      - 令圆棍中心同时满足:
        - 到 spoke edge 的距离为 `r + c_t`
        - 到 inner ring center 的半径为 `inner_radius - (r + c_t)`
    - `cw_side / ccw_side` 的切向符号也随之按 `e_t_cw = n x e_r` 重新对齐。
    - 新 metadata:
      - `slot_model = inner_ring_edge_inside_corner`
      - `inner_radius_m`
      - `target_radius_m`
      - `radial_component_m`
      - `clearance_m`
      - `tool_radius_px`
  - 候选点评分:
    - `slot_free_score` 的 disk probe 半径不再用纯经验 `0.40 * slot_delta_px`
    - 改为基于 `tool_radius_m` 和局部 `inner_radius_px / inner_radius_m` 估出的像素半径，更贴近圆棍真实占据。

- 行为变化:
  - `slot_center` 的几何语义现在更接近“圆棍中心落在内圆与条幅边形成的真实空隙里”，而不是在 junction 处做对角外推。
  - `outer circle` 对局部支撑/拖尾的敏感度下降，Rerun 里 `center/outer_r` 理论上会更接近肉眼轮心。
  - 下游 `state_machine` / `rm63b` 契约不变:
    - 仍消费 `center/junction/normal/orbit_radius/slot_center`
    - 不引入第二次工具长度补偿

- 本轮本地验证:
  - `python -m py_compile Det_Single_Robot/python_nodes/dora-box-to-pose/dora_box_to_pose/main.py` 通过
  - 合成“inner ring + spoke edge”角点测试:
    - 旧公式: `gap/free = 0.0 / 0.0`
    - 新公式: `gap/free = 1.0 / 1.0`
    - 说明旧公式确实把候选点推到金属里，而新公式落在空隙侧
  - 合成“圆环 + 外部附着物”轮廓测试:
    - `minEnclosingCircle` 的 center error 约 `39.431 px`
    - 新 `robust_fit_outer_circle` 的 center error 约 `0.076 px`
    - 说明鲁棒圆拟合能显著抑制附着物对圆心的拖拽

- 风险与待办:
  - 本轮仍属本地几何修正，尚未重新跑真实 Dora 在线链路验证 `slot_gap/slot_free` 是否稳定翻正。
  - `spoke boundary / inner ring` 的检测仍主要来自 mask 占据启发式，后续仍可继续往“矫正平面中的真实边线/圆弧解析”推进。
  - 若实机重新验证后仍见个别 `slot_center` 漂到金属里，应优先继续检查:
    - `junction theta` 是否落在 spoke 边内侧
    - `inner_radius_px` 是否仍被局部 mask 缺口拉偏
    - `SAM2` mask 是否把底部支撑并进了主轮廓
