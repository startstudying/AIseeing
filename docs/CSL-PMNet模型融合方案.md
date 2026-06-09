# CSL-PMNet 模型融合方案

## 1. 方案定位

项目名称建议：

**基于骨架-语言原型记忆网络的智能课堂学生行为识别与状态反馈系统**

模型名称：

**CSL-PMNet: Classroom Skeleton-Language Prototype Memory Network**

中文名称：

**面向智能课堂的骨架-语言原型记忆网络**

本方案面向“基于 AI 视觉的行业应用创新赛”，以教育场景中的课堂学生行为识别为应用对象。比赛要求作品具备明确的 AI 视觉任务、模型推理能力、现场演示能力和反馈机制；因此模型既要有实际可运行的检测与推理链路，也要具备足够的技术深度，能够支撑作品介绍、技术答辩和后续扩展。

当前 AIseeing 项目已经具备行为检测、时间窗聚合、规则式状态推断和报告生成链路。CSL-PMNet 的目标不是推翻现有项目，而是在现有链路上加入一个更高级的模型层，使系统从“固定类别课堂行为识别”升级为“开放词汇、多标签、在线时序的课堂微行为理解”。

需要强调的是，CSL-PMNet 不是宣称完整复现多篇 CVPR/ICCV/TPAMI 论文，而是吸收这些论文的关键机制，并将其改造成适合比赛现场部署的轻量模型。对外表达时应避免说“完全实现某某顶会模型”，而应表述为“借鉴开放词汇骨架识别、语义原型、多标签微动作和在线动作检测思想，构建适合智能课堂场景的模型架构”。

## 2. 比赛要求对模型的约束

根据赛项说明，决赛重点考核以下能力：

- 作品介绍、演示和答辩：PPT 介绍约 10 分钟，作品演示约 5 分钟，答辩约 5 分钟。
- 模型性能：规定时间 180 秒内完成 20 个检测样本的采集与推理全过程。
- 模型质量：现场对 20 个不完全重复的检测样本进行识别、检测或分析，每正确完成一个样本得分。
- 反馈机制：识别完成后需要具备清晰有效的反馈信号，例如诊断报告、报警弹窗、语音播报、教师端提示等。

因此，模型设计必须满足四点：

- 推理速度稳定，不能依赖现场难以部署的大型视频基础模型。
- 样本覆盖要清晰，至少能支撑 20 个不完全重复课堂样本。
- 输出不能只有类别标签，还要有状态解释、风险提示和反馈闭环。
- 技术表述要高于普通 YOLO 检测，能够体现创新性。

## 2.1 方案挑刺与修正原则

原方案的方向是对的，但如果直接拿去答辩，仍然有几个明显漏洞。

| 可能被质疑的问题 | 风险 | 修正方式 |
| --- | --- | --- |
| 名字很高级，但第一阶段没有真实骨架输入 | 评委可能认为只是把规则系统包装成新模型 | 明确分成“比赛可运行版”和“骨架增强版”，第一版用行为 token 跑通，第二版接入姿态骨架 |
| 论文很多，但每篇论文和模型模块的关系不够硬 | 容易被问“你到底用了哪篇论文的什么方法” | 每篇论文只保留一个可落地机制，并绑定到具体模块和输出字段 |
| 开放词汇和零样本能力容易被夸大 | 没有足够训练数据时，很难证明真正 zero-shot | 把表述改为“语义原型支持类别扩展”，先做可配置新行为，不直接承诺完整零样本泛化 |
| 多标签微行为缺少标注来源 | 微行为没有人工标注，训练目标站不住 | 采用弱监督标签生成，先从已有行为 label 推导微行为，再逐步人工校正 |
| 在线记忆模块如果太复杂会影响现场速度 | 比赛有 180 秒完成 20 样本的硬限制 | 默认使用轻量 GRU/因果时序池化，Transformer 作为增强版本，不作为现场唯一依赖 |
| 反馈机制还停留在报告文字 | 比赛单独给反馈机制分数，必须更直观 | 输出风险等级、证据链、教师建议，同时预留弹窗/语音播报/仪表盘接口 |

修正后的设计原则：

- **先保真，再高级**：先保证 20 个样本稳定推理，再叠加骨架和语义增强。
- **先闭环，再炫技**：检测、分析、反馈必须形成闭环，模型细节服务展示效果。
- **先可解释，再复杂**：每个状态判断都必须能说出证据，不做黑盒式“高级模型”。
- **先弱监督，再精标**：微行为先由规则弱标签生成，后续用人工样本修正。
- **先轻量部署，再论文增强**：现场版控制推理耗时，研究版保留可扩展接口。

## 3. 论文方法因子提炼

本方案重点融合以下论文方向，不是简单堆叠论文名称，而是将每篇论文拆成可落地的模型机制。

| 论文方向 | 核心思想 | 融入 CSL-PMNet 的方式 |
| --- | --- | --- |
| Neuron: Zero-Shot Skeleton Action Recognition | 模型需要识别未见过或定义变化的动作类别 | 构建开放词汇课堂行为原型，使新行为可以通过语义描述扩展 |
| Semantic-guided Cross-Modal Prompt Learning | 骨架动作识别可以引入文本语义和提示学习 | 构建骨架-语言语义原型库，将行为标签扩展为文本描述和微行为证据 |
| ProtoGCN | 相似骨架动作需要关注关键局部差异 | 增加易混行为原型对比头，专门区分低头写字、玩手机、阅读、趴桌等相似行为 |
| Heterogeneous Skeleton Representation | 不同姿态估计器输出关键点格式不同，需要统一表征 | 设计 SkeletonAdapter，兼容 YOLO-Pose、RTMPose、OpenPose 等格式 |
| MMAD: Multi-label Micro-Action Detection | 微动作细粒度、低幅度，并且可以多标签共存 | 引入 Multi-label MicroActionHead，同一时间窗可同时输出多个微行为 |
| Online Action Detection / InfoGCN++ | 在线动作识别只能使用过去和当前信息 | 引入 OnlineMemoryEncoder，实时推断当前状态和状态趋势 |
| Language Knowledge-Assisted / SG-CLR | 语义知识和对比学习能提升小样本、相似类别区分 | 用语义对齐损失和易混类别 margin 约束增强泛化能力 |

## 4. 模型总体架构

修正后的 CSL-PMNet 采用“三层模型架构”。这样做的原因是：比赛现场必须稳定运行，但技术方案又要体现骨架、语义和在线时序的高级性。因此模型不做“一步到位的大而全系统”，而是设计为可逐层启用。

### 4.1 L1 比赛可运行版：Action-Token Memory Model

L1 是必须完成、必须现场稳定运行的版本。它直接使用当前 AIseeing 项目已有的行为检测结果和时间窗输入，不依赖额外姿态估计器。

```text
YOLO / 已有行为检测结果
-> BehaviorTracker 时间窗聚合
-> ActionTokenEncoder 行为 token 编码
-> WeakMicroLabeler 弱微行为生成
-> MicroActionHead 多标签微行为预测
-> OnlineMemoryEncoder 在线状态记忆
-> ClassroomStateHead 状态输出
-> FeedbackHead 风险反馈
```

L1 的核心价值是稳定、快、能马上接入现有项目。它解决比赛现场的基本得分问题：20 个样本、180 秒内推理、每个样本输出状态和反馈。

### 4.2 L2 骨架增强版：Skeleton-Language Prototype Model

L2 是技术深度增强版本，在 L1 基础上接入姿态骨架。它不改变现有行为检测链路，而是给模型增加一条骨架证据分支。

```text
课堂图片/视频
-> 学生检测与行为检测
-> 姿态骨架提取
-> SkeletonAdapter 异构骨架标准化
-> PoseFeatureEncoder 骨架时序编码
-> MicroActionHead 多标签微行为检测
-> SemanticPrototypeBank 骨架-语言语义原型匹配
-> ConfusablePrototypeHead 易混行为原型对比
-> OnlineMemoryEncoder 在线状态记忆
-> ClassroomStateHead 学习状态推断
-> FeedbackHead 报告/预警/教师端反馈
```

L2 的核心价值是解决课堂行为中的细粒度和易混问题，例如：

- 低头写字 vs 低头玩手机
- 阅读 vs 趴桌
- 转头讨论 vs 转头分心
- 举手发言 vs 普通手部动作

### 4.3 L3 研究扩展版：Open-Vocabulary Classroom Action Understanding

L3 是后续扩展版本，重点体现开放词汇和类别扩展能力。它通过 `SemanticPrototypeBank` 和 `action_ontology.json` 支持新增行为描述。

```text
新增课堂行为语义描述
-> 正向/负向微行为证据
-> 语义原型向量
-> 与当前学生行为表示匹配
-> 输出新行为候选及置信度
```

L3 不作为第一版现场演示的唯一依据，而是作为作品创新性和后续可扩展性的展示点。对外应表述为“支持通过语义原型扩展新行为类别”，不应夸大为“无需数据即可识别任意动作”。

该架构最终支持两种实际运行输入：

- **行为 token 输入**：直接接当前 `actions`，确保比赛可运行。
- **行为 token + 骨架输入**：接姿态估计器，增强模型技术深度和细粒度识别能力。

## 5. 模型模块设计

### 5.1 SkeletonAdapter

作用：

将不同姿态估计器输出的关键点格式统一成课堂行为分析所需的标准骨架表示。

输入示例：

```text
YOLO-Pose / RTMPose / OpenPose / MediaPipe keypoints
```

输出示例：

```text
student_id
time_index
normalized_keypoints: [J, 3]
joint_mask: [J]
pose_quality
```

关键机制：

- 统一关键点名称，例如 nose、shoulder、elbow、wrist、hip。
- 使用肩宽或躯干高度做坐标归一化。
- 用置信度 mask 处理遮挡和缺失点。
- 输出 `pose_quality`，低质量骨架不强行参与状态判断。

比赛价值：

这能说明系统不是绑定单一检测模型，而是具备跨设备、跨姿态估计器和跨课堂场景的适配能力。

### 5.2 ActionTokenEncoder

作用：

将当前项目已有的行为事件转成模型 token，使 CSL-PMNet 能直接接入现有 `BehaviorTracker` 输出。

输入：

```json
[
  {"label": "writing", "duration": 6.0, "confidence": 0.86},
  {"label": "lecture", "duration": 4.0, "confidence": 0.79}
]
```

输出：

```text
action_token_t = label_embedding + duration_embedding + confidence_embedding + time_position_embedding
```

设计理由：

比赛现场需要稳定运行。如果真实姿态模型出现部署问题，系统仍然能基于 YOLO 行为检测结果和时间窗 token 完成高级状态推断。

### 5.3 MicroActionHead

作用：

从行为 token 和骨架序列中预测多标签微行为。

微行为集合建议：

```text
head_down
head_up
turn_left
turn_right
hand_raise
hand_on_desk
writing_motion
phone_like_pose
torso_bend
still_long
talking_motion
looking_board
looking_desk
attention_shift
interaction
```

输出形式：

```json
{
  "head_down": 0.76,
  "hand_on_desk": 0.88,
  "writing_motion": 0.82,
  "phone_like_pose": 0.18,
  "still_long": 0.22
}
```

论文对应：

该模块对应 MMAD 的多标签微动作检测思想。真实课堂中行为经常重叠，例如低头同时写字、转头同时说话，因此单标签分类不足以表达课堂状态。

### 5.4 SemanticPrototypeBank

作用：

将课堂行为从简单 label 升级为语义原型。

原型示例：

```json
{
  "writing": {
    "description": "学生低头或看向桌面，手部在桌面附近持续小幅运动，通常处于学习参与状态",
    "positive_micro_actions": ["head_down", "hand_on_desk", "writing_motion", "looking_desk"],
    "negative_micro_actions": ["phone_like_pose", "still_long"],
    "state_prior": "active_engaged"
  },
  "playing_phone": {
    "description": "学生低头，手部靠近胸前、桌下或手机区域，注意力偏离教师与黑板",
    "positive_micro_actions": ["head_down", "phone_like_pose", "attention_shift"],
    "negative_micro_actions": ["writing_motion", "looking_board"],
    "state_prior": "suspected_distracted"
  }
}
```

模型计算：

```text
semantic_score(action) = cosine(project(h_t), prototype(action))
```

论文对应：

该模块融合 zero-shot skeleton recognition、skeleton-text prompt learning 和 language knowledge-assisted representation learning。它使系统能够通过新增语义描述扩展新行为，而不是完全依赖重新训练分类头。

### 5.5 ConfusablePrototypeHead

作用：

专门处理课堂场景中的相似行为。

易混行为对：

```text
writing vs playing_phone
reading vs sleeping
discussing vs distracted_turning
raising_hand vs stretching
head_down_reading vs fatigued_head_down
```

机制：

- 对每组易混行为建立局部证据原型。
- 使用 margin ranking 或 contrastive loss 拉开相似类别。
- 输出冲突解释，例如“低头分数高，但 writing_motion 高、phone_like_pose 低，因此判定为写字而非玩手机”。

论文对应：

该模块对应 ProtoGCN 的“通过关键细节区分相似骨架动作”的思想。

### 5.6 OnlineMemoryEncoder

作用：

对学生最近多个时间窗的行为状态进行在线记忆建模。

输入：

```text
h_1, h_2, ..., h_t
```

约束：

只使用过去和当前窗口，不访问未来窗口，符合在线动作检测任务设定。

输出：

```json
{
  "current_state": "suspected_distracted",
  "trend": "sustained_distracted",
  "risk_level": "medium",
  "recent_windows": 3
}
```

可选实现：

- 第一版：GRU memory，轻量稳定。
- 第二版：causal Transformer encoder，技术表达更强。

论文对应：

该模块对应 Online Action Detection、Context-Enhanced Memory-Refined Transformer 和 InfoGCN++ 的在线时序识别思想。

### 5.7 ClassroomStateHead 与 FeedbackHead

ClassroomStateHead 输出四类状态：

```text
active_engaged
passive_engaged
suspected_distracted
suspected_fatigued
```

FeedbackHead 输出反馈闭环：

```json
{
  "state": "suspected_distracted",
  "risk_level": "medium",
  "feedback": [
    "连续 3 个时间窗出现 attention_shift 和 phone_like_pose",
    "建议教师关注该学生当前注意力状态"
  ],
  "report_summary": "学生在本时间段存在持续分心风险，主要证据为低头、注意力偏移和疑似手机姿态。"
}
```

该模块直接对应比赛中的“反馈机制”评分项。

## 6. 数学形式

对于第 t 个时间窗，模型输入由行为 token、骨架特征和上下文特征组成：

```text
x_t = concat(E_action(a_t), E_pose(p_t), E_time(t), q_t)
```

其中：

- `a_t` 为行为检测事件。
- `p_t` 为标准化骨架序列。
- `q_t` 为姿态质量、检测置信度、窗口长度等辅助特征。

在线记忆表示：

```text
h_t = MemoryEncoder(x_t, h_{t-1})
```

多标签微行为输出：

```text
m_t = sigmoid(W_m h_t)
```

语义原型匹配：

```text
s_k = cosine(W_p h_t, P_k)
```

课堂状态输出：

```text
y_t = softmax(W_s concat(h_t, m_t, s_t))
```

综合损失：

```text
L = L_state + lambda1 * L_micro + lambda2 * L_proto + lambda3 * L_contrast + lambda4 * L_temporal
```

其中：

- `L_state`：课堂状态交叉熵损失。
- `L_micro`：多标签微行为 BCE 损失。
- `L_proto`：骨架/行为表示与语义原型的对齐损失。
- `L_contrast`：易混行为对比损失。
- `L_temporal`：在线状态趋势平滑与一致性损失。

## 7. 与当前 AIseeing 项目的结合方式

当前项目已有链路：

```text
YOLO 检测行为
-> BehaviorTracker 时间窗聚合
-> ProxyStateEngine 规则推断
-> ReportGenerator 生成报告
-> FastAPI 输出接口
```

升级后链路：

```text
YOLO 检测行为 / 骨架输入
-> BehaviorTracker 时间窗聚合
-> CSL-PMNet 高级状态模型
-> ProxyStateEngine 规则解释与兜底
-> ReportGenerator 生成模型解释、趋势和反馈报告
-> FastAPI 输出接口
```

建议新增文件：

```text
AIseeing/models/csl_pmnet.py
AIseeing/models/classroom_prototypes.py
AIseeing/models/weak_micro_labels.py
AIseeing/models/online_memory.py
AIseeing/tests/test_csl_pmnet.py
```

建议保留现有文件职责：

```text
AIseeing/models/proxy_head.py        继续作为规则解释层和兜底推断层
AIseeing/models/behavior_tracker.py  继续做学生级时间窗聚合
AIseeing/pipeline/report_generator.py 继续做报告生成，增加高级模型字段
AIseeing/api/app.py                  增加 advanced 推理结果或新增 /infer/advanced
```

## 8. 分阶段实现路线

### 第一阶段：比赛可运行核心版

目标：

不依赖姿态估计器，基于现有 `actions` 输入实现 CSL-PMNet 的核心推理结构，并确保可以跑完 20 个比赛样本。

实现内容：

- `ActionTokenEncoder`
- `WeakMicroLabeler`
- `MicroActionHead`
- `SemanticPrototypeBank`
- `OnlineMemoryEncoder`
- `ClassroomStateHead`
- `FeedbackHead`
- `/infer/advanced` 或批量高级推理脚本

验收标准：

- 输入 20 个样本后，能够输出每个样本的行为、微行为、状态、证据链、风险等级和教师建议。
- 单样本模型层推理耗时控制在 1 秒以内，20 个样本总流程留足采集和展示时间。
- 现有 `ProxyStateEngine` 仍可作为兜底，任何高级模型异常都不影响基础状态输出。

这一阶段是比赛最低可交付版本，必须优先完成。

### 第二阶段：骨架增强与易混行为区分

目标：

接入 YOLO-Pose、RTMPose 或 OpenPose 的骨架输出，让模型真正具备“骨架-语言原型”的技术支撑。

实现内容：

- `SkeletonAdapter`
- `PoseFeatureEncoder`
- `pose_quality`
- 微行为从规则弱标签升级为骨架时序预测。
- `ConfusablePrototypeHead`
- 易混行为解释模板

验收标准：

- 至少完成 3 组易混行为对：`writing vs playing_phone`、`reading vs sleeping`、`discussing vs distracted_turning`。
- 每组易混行为都能输出区分证据，例如 `writing_motion`、`phone_like_pose`、`still_long`。
- 姿态质量低时自动降权，不让低质量骨架误导最终状态。

### 第三阶段：开放词汇和语义扩展

目标：

支持通过新增语义描述扩展新课堂行为，并将其作为作品创新点展示。

实现内容：

- 扩展 `data/action_ontology.json`
- 行为原型配置化
- 新增行为无需完全重新训练即可进入推断链路。
- 新增行为的正向/负向微行为证据配置。

示例：

```text
新增行为：偷看同桌
语义描述：学生头部偏向邻座，身体保持坐姿，手部无明显书写动作，注意力离开黑板和桌面任务
正向微行为：turn_left / turn_right / attention_shift
负向微行为：writing_motion / looking_board
```

验收标准：

- 至少演示 1 个新增行为配置，例如 `peer_peeking` 或 `off_task_looking_around`。
- 明确说明该能力是“语义原型扩展”，不是无条件识别任意行为。

### 第四阶段：比赛演示优化

目标：

围绕比赛 20 个样本和 180 秒限制优化推理流程。

实现内容：

- 准备 20 个不完全重复课堂样本。
- 批量推理脚本。
- 自动生成每个样本的状态、证据和反馈。
- 输出现场展示 JSON、报告和可视化结果。

验收标准：

- 20 个样本覆盖至少 4 类状态：高参与、正常参与、疑似分心、疑似疲劳。
- 至少包含 5 个易混样本，用于展示模型比普通检测更有解释力。
- 每个样本保留输入、输出、截图或推理结果，方便 PPT 和演示视频复用。

## 9. 训练数据与弱监督策略

由于课堂数据标注成本较高，第一版采用弱监督策略：

| 原始行为 label | 推导微行为 |
| --- | --- |
| writing / write | hand_on_desk, writing_motion, looking_desk |
| lecture / read / lookup | looking_board, head_up |
| play_phone / phone | phone_like_pose, head_down, attention_shift |
| sleeping / sleep | still_long, torso_bend, head_down |
| talking / discuss | talking_motion, interaction |
| turn_head | attention_shift, turn_left/turn_right |
| raise_hand | hand_raise |

弱监督优点：

- 能快速从现有行为数据构造微行为标签。
- 不需要一开始就做大量人工细标。
- 后续可以逐步加入人工校正，提高微行为准确率。

## 10. 评价指标

比赛现场指标：

- 20 个样本正确识别数量。
- 180 秒内完成采集与推理。
- 每个样本是否输出有效反馈。
- 现场演示流程是否稳定，无需临时手工修改输入。

模型质量指标：

- 行为识别准确率。
- 状态识别准确率。
- 微行为多标签 F1。
- 易混行为对准确率，例如 writing vs playing_phone。
- 单样本平均推理耗时。
- 低质量输入下的兜底成功率。

反馈质量指标：

- 是否输出状态。
- 是否输出风险等级。
- 是否输出证据链。
- 是否输出教师端建议。
- 教师端反馈是否能被非技术评委直接理解。

建议增加消融实验：

| 实验组 | 目的 | 预期结论 |
| --- | --- | --- |
| YOLO/行为标签 + 规则引擎 | 作为现有 baseline | 能完成基本状态推断，但易混行为解释不足 |
| L1 Action-Token Memory | 验证在线记忆是否有效 | 连续分心、疲劳上升等趋势判断更稳定 |
| L1 + MicroActionHead | 验证多标签微行为价值 | 对低头写字、玩手机、睡觉等组合行为解释更清楚 |
| L2 + SkeletonAdapter | 验证骨架增强价值 | 易混行为区分更有证据 |
| L2 + SemanticPrototypeBank | 验证语义原型价值 | 新行为配置和类别扩展更自然 |

比赛 20 个样本建议分布：

| 样本类型 | 数量 | 目的 |
| --- | --- | --- |
| 正常听讲/看黑板 | 4 | 验证 passive_engaged |
| 书写/记笔记 | 4 | 验证 active_engaged |
| 举手/讨论 | 3 | 验证主动参与和互动行为 |
| 转头/环顾/注意力偏移 | 3 | 验证 suspected_distracted |
| 低头玩手机/疑似手机 | 2 | 验证易混行为区分 |
| 睡觉/趴桌/长时间静止 | 2 | 验证 suspected_fatigued |
| 混合场景/多人场景 | 2 | 验证系统鲁棒性和多学生隔离 |

这个分布既覆盖比赛模型质量评分，也能在答辩中展示模型处理复杂课堂场景的能力。

## 11. 对外展示话术

可以在 PPT 中这样描述：

> 本作品面向智能课堂场景，构建了 CSL-PMNet 骨架-语言原型记忆网络。系统不仅能够识别学生听讲、书写、低头、玩手机、睡觉等课堂行为，还进一步将粗粒度行为拆解为多标签微行为，并通过语义原型和在线记忆机制判断学生学习状态变化。相比传统单帧 YOLO 检测，本系统能够处理课堂行为重叠、动作细微、类别扩展和实时反馈等问题，最终为教师提供可解释的课堂状态报告和风险预警。

答辩中可强调：

- 我们不是只做目标检测，而是做课堂行为理解。
- 我们不是只输出标签，而是输出状态、趋势和反馈。
- 我们不是只识别固定类别，而是设计了语义原型，支持新行为扩展。
- 我们不是只看单帧，而是通过在线记忆建模连续课堂状态。
- 我们没有把复杂论文模型生搬硬套，而是把其关键思想压缩成可部署的比赛版本。
- 现场演示采用轻量模型保证速度，骨架和语义分支作为增强模块逐步启用。

面对可能追问时的回答：

| 评委追问 | 回答要点 |
| --- | --- |
| 你们和普通 YOLO 检测有什么区别？ | YOLO 只给行为标签，CSL-PMNet 会进一步输出微行为、状态趋势、证据链和反馈建议 |
| 你们真的实现 zero-shot 吗？ | 当前版本实现语义原型扩展能力，支持配置新行为；完整零样本泛化作为后续研究方向 |
| 没有骨架输入时模型是否还成立？ | 成立。L1 使用行为 token 和在线记忆完成比赛推理；L2 接入骨架后增强细粒度区分 |
| 为什么不用大型 VideoMAE/InternVideo？ | 比赛有 180 秒推理限制，现场部署优先稳定；大模型可作为离线增强，不作为现场唯一依赖 |
| 微行为标签从哪里来？ | 第一阶段用弱监督从已有行为 label 推导，第二阶段加入人工校正和骨架证据 |

## 12. 风险与控制

风险一：真实姿态模型部署不稳定。

控制方式：

第一版模型支持仅使用 `actions` 输入运行，姿态分支作为增强项，不作为现场演示唯一依赖。

风险二：高级模型训练数据不足。

控制方式：

先用弱标签和现有行为数据训练微行为头，再逐步加入人工校正样本。

风险三：现场推理时间超出。

控制方式：

使用轻量 GRU 记忆模型作为默认推理版本，causal Transformer 作为展示和后续增强版本。

风险四：模型过于学术，比赛评委不易理解。

控制方式：

对外表达聚焦“识别、分析、反馈闭环”，技术细节放在答辩和报告中展开。

风险五：高级模型效果不如规则兜底稳定。

控制方式：

最终系统采用“双轨推理”：CSL-PMNet 给出高级模型判断，`ProxyStateEngine` 给出规则兜底判断。当两者一致时提高置信度；当两者冲突时输出冲突提示并保留规则兜底结果，避免现场演示出现不可解释错误。

风险六：微行为弱标签存在噪声。

控制方式：

弱标签只作为第一阶段训练起点，不作为最终事实标签。对 20 个比赛样本进行人工复核，形成小规模高质量校正集，用于调参和展示。

风险七：方案看起来像“论文拼盘”。

控制方式：

每篇论文只对应一个模型机制，并在 PPT 中画成一张映射表：论文思想 -> 模型模块 -> 输出结果 -> 比赛价值。避免逐篇介绍论文，重点讲系统如何解决课堂场景问题。

## 13. 最终建议

建议采用以下实施策略：

```text
主线：CSL-PMNet 高级状态模型
底座：现有 YOLO/行为检测与 BehaviorTracker
兜底：ProxyStateEngine 规则解释层
反馈：ReportGenerator 课堂状态报告
展示：20 个样本批量推理 + 教师端风险提示
```

第一阶段优先完成：

- `csl_pmnet.py`
- `classroom_prototypes.py`
- `weak_micro_labels.py`
- `online_memory.py`
- `test_csl_pmnet.py`

完成后，系统就具备一个可以讲清楚、跑起来、继续接姿态模型的高级模型核心。

最终推荐版本不是“全量论文复现版”，而是：

```text
比赛现场版：L1 Action-Token Memory + 微行为弱监督 + 反馈闭环
技术增强版：L2 SkeletonAdapter + ConfusablePrototypeHead
创新展示版：L3 SemanticPrototypeBank + 新行为语义扩展
```

这样既能保证比赛现场稳定得分，又能在技术答辩中讲出模型深度。

## 14. 参考论文方向

- Neuron: Learning Context-Aware Evolving Representations for Zero-Shot Skeleton Action Recognition, CVPR 2025.
- Semantic-guided Cross-Modal Prompt Learning for Skeleton-based Zero-shot Action Recognition, CVPR 2025.
- Revealing Key Details to See Differences: A Novel Prototypical Perspective for Skeleton-based Action Recognition / ProtoGCN, CVPR 2025.
- Heterogeneous Skeleton-Based Action Representation Learning, CVPR 2025.
- MMAD: Multi-label Micro-Action Detection in Videos, ICCV 2025.
- Context-Enhanced Memory-Refined Transformer for Online Action Detection, CVPR 2025.
- InfoGCN++: Learning Representation by Predicting the Future for Online Skeleton-Based Action Recognition, TPAMI 2025.
- Language Knowledge-Assisted Representation Learning for Skeleton-Based Action Recognition, IEEE Transactions on Multimedia 2025.
- SG-CLR: Semantic representation-guided contrastive learning for skeleton-based action recognition, Pattern Recognition 2025.
