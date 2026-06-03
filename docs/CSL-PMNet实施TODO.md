# CSL-PMNet 实施 TODO List

> 依据：`docs/CSL-PMNet模型融合方案.md`
>
> 目标：先做出比赛现场稳定可运行的 L1 版本，再逐步增强到 L2 骨架版和 L3 语义扩展版。

## 优先级说明

- `P0`：必须完成，直接影响比赛现场能否跑通。
- `P1`：强烈建议完成，直接影响模型高级感和答辩质量。
- `P2`：加分项，用于后续增强或 PPT 展示。

## 阶段 0：项目基线与小问题修正

- [ ] `P0` 跑通当前测试基线  
  命令：`python -m pytest tests/ -q`  
  目标：确认现有 38 个测试全部通过。

- [ ] `P0` 修正 `/aggregate/timeline` 旧状态名问题  
  文件：`AIseeing/api/app.py`  
  问题：当前部分风险统计仍使用 `focused/distracted/warning`。  
  目标：统一支持 `active_engaged/passive_engaged/suspected_distracted/suspected_fatigued`。

- [ ] `P0` 修正 `train.py` 没有真正调用训练的问题  
  文件：`AIseeing/train.py`  
  问题：构造了 `train_kwargs`，但没有执行 `model.train(**train_kwargs)`。  
  目标：让 `train.py` 和 `train_detection.py` 行为一致，避免答辩时被问到训练入口失效。

- [ ] `P0` 修正 `utils/ontology.py` 与 `action_ontology.json` 字段不一致  
  文件：`AIseeing/utils/ontology.py`、`AIseeing/data/action_ontology.json`  
  问题：工具期望 `unified_actions`，但当前本体使用 `behavior_labels`。  
  目标：`get_unified_actions()` 能从当前本体正确返回行为列表。

## 阶段 1：L1 比赛可运行版

### 1.1 弱监督微行为标签

- [ ] `P0` 新建弱标签模块  
  文件：`AIseeing/models/weak_micro_labels.py`  
  目标：把现有行为 label 映射为微行为分数。

- [ ] `P0` 支持核心微行为集合  
  微行为包括：
  - `head_down`
  - `head_up`
  - `turn_left`
  - `turn_right`
  - `hand_raise`
  - `hand_on_desk`
  - `writing_motion`
  - `phone_like_pose`
  - `torso_bend`
  - `still_long`
  - `talking_motion`
  - `looking_board`
  - `looking_desk`
  - `attention_shift`
  - `interaction`

- [ ] `P0` 写弱标签测试  
  文件：`AIseeing/tests/test_weak_micro_labels.py`  
  目标：
  - `writing` 能推出 `writing_motion`、`hand_on_desk`。
  - `play_phone` 能推出 `phone_like_pose`、`attention_shift`。
  - `sleeping` 能推出 `still_long`、`torso_bend`。
  - 未知 label 不导致崩溃。

### 1.2 语义原型库

- [ ] `P0` 新建课堂行为原型模块  
  文件：`AIseeing/models/classroom_prototypes.py`  
  目标：定义语义行为、正向微行为、负向微行为和状态先验。

- [ ] `P0` 内置第一批语义行为原型  
  行为包括：
  - `writing`
  - `reading`
  - `listening`
  - `raising_hand`
  - `discussing`
  - `playing_phone`
  - `sleeping`
  - `distracted_turning`
  - `fatigued_head_down`

- [ ] `P1` 支持从 `action_ontology.json` 加载原型  
  目标：后续可以通过配置新增行为，而不是硬编码在 Python 里。

- [ ] `P0` 写原型匹配测试  
  文件：`AIseeing/tests/test_classroom_prototypes.py`  
  目标：
  - `head_down + hand_on_desk + writing_motion` 更接近 `writing`。
  - `head_down + phone_like_pose + attention_shift` 更接近 `playing_phone`。
  - `still_long + torso_bend + head_down` 更接近 `sleeping`。

### 1.3 CSL-PMNet 主模型

- [ ] `P0` 新建主模型文件  
  文件：`AIseeing/models/csl_pmnet.py`  
  目标：实现 L1 版 `CSLPMNet`，输入 `actions` 时间窗，输出微行为、语义行为、状态和趋势。

- [ ] `P0` 实现 `ActionTokenEncoder`  
  输入：`label`、`duration`、`confidence`。  
  输出：固定维度行为 token。

- [ ] `P0` 实现 `MicroActionHead`  
  输入：行为 token 聚合表示。  
  输出：多标签微行为分数。

- [ ] `P0` 实现 `SemanticPrototypeMatcher`  
  输入：微行为分数。  
  输出：语义行为分数和最相近行为。

- [ ] `P0` 实现 `ClassroomStateHead`  
  输出状态：
  - `active_engaged`
  - `passive_engaged`
  - `suspected_distracted`
  - `suspected_fatigued`

- [ ] `P0` 写主模型测试  
  文件：`AIseeing/tests/test_csl_pmnet.py`  
  目标：
  - 模型能处理单窗口 actions。
  - 模型返回 `micro_actions`。
  - 模型返回 `semantic_behaviors`。
  - 模型返回 `state`。
  - 模型返回 `evidence`。

### 1.4 在线记忆与趋势

- [ ] `P0` 新建在线记忆模块  
  文件：`AIseeing/models/online_memory.py`  
  目标：基于最近 N 个窗口输出状态趋势。

- [ ] `P0` 实现第一版轻量趋势规则  
  趋势包括：
  - `stable_engaged`
  - `sustained_distracted`
  - `fatigue_rising`
  - `attention_recovered`
  - `unstable`

- [ ] `P1` 预留 GRU/causal Transformer 接口  
  目标：后续可以替换规则趋势为轻量神经网络时序模型。

- [ ] `P0` 写在线记忆测试  
  文件：`AIseeing/tests/test_online_memory.py`  
  目标：
  - 连续 3 个 `suspected_distracted` 输出 `sustained_distracted`。
  - `active_engaged -> suspected_distracted -> suspected_fatigued` 输出 `fatigue_rising`。
  - `suspected_distracted -> passive_engaged -> active_engaged` 输出 `attention_recovered`。

## 阶段 2：接入现有 API 和报告

- [ ] `P0` 在 API 中增加高级推理响应字段  
  文件：`AIseeing/api/app.py`  
  建议新增字段：
  - `micro_actions`
  - `semantic_behaviors`
  - `advanced_state`
  - `advanced_confidence`
  - `trend`
  - `risk_level`
  - `feedback`

- [ ] `P0` 新增 `/infer/advanced` 接口  
  文件：`AIseeing/api/app.py`  
  目标：保留原 `/infer` 不破坏现有测试，新接口输出 CSL-PMNet 结果。

- [ ] `P0` 高级模型异常时回退到 `ProxyStateEngine`  
  文件：`AIseeing/api/app.py`  
  目标：高级模型出错时仍能输出基础状态，保证现场稳定。

- [ ] `P0` 更新报告生成器  
  文件：`AIseeing/pipeline/report_generator.py`  
  目标：报告中加入微行为证据、语义行为、趋势和教师建议。

- [ ] `P0` 写 API 测试  
  文件：`AIseeing/tests/test_api_advanced.py`  
  目标：
  - `/infer/advanced` 返回 200。
  - 返回微行为、语义行为、趋势和反馈。
  - 高级输出不影响原 `/infer` 测试。

## 阶段 3：比赛 20 样本演示链路

- [ ] `P0` 准备 20 个不完全重复样本清单  
  文件：`AIseeing/docs/比赛20样本清单.md`  
  分布建议：
  - 正常听讲/看黑板：4 个
  - 书写/记笔记：4 个
  - 举手/讨论：3 个
  - 转头/注意力偏移：3 个
  - 低头玩手机/疑似手机：2 个
  - 睡觉/趴桌：2 个
  - 混合场景/多人场景：2 个

- [ ] `P0` 新增批量高级推理脚本  
  文件：`AIseeing/tools/run_advanced_demo.py`  
  目标：一条命令跑完 20 个样本并生成结果。

- [ ] `P0` 输出比赛演示结果 JSON  
  文件：`AIseeing/output/advanced_demo_results.json`  
  目标：每个样本包含状态、置信度、微行为、证据链和反馈建议。

- [ ] `P1` 输出演示报告 Markdown  
  文件：`AIseeing/output/advanced_demo_report.md`  
  目标：可直接复制到 PPT 或演示讲稿。

- [ ] `P1` 统计 20 样本总耗时  
  目标：证明满足 180 秒限制，并留出采集/展示时间。

## 阶段 4：L2 骨架增强版

- [ ] `P1` 新建骨架标准化模块  
  文件：`AIseeing/models/skeleton_adapter.py`  
  目标：统一 YOLO-Pose、RTMPose、OpenPose 等关键点格式。

- [ ] `P1` 定义标准课堂骨架格式  
  关键点建议：
  - `nose`
  - `left_shoulder`
  - `right_shoulder`
  - `left_elbow`
  - `right_elbow`
  - `left_wrist`
  - `right_wrist`
  - `left_hip`
  - `right_hip`

- [ ] `P1` 输出 `pose_quality`  
  目标：低质量骨架自动降权，不误导状态判断。

- [ ] `P1` 新建易混行为对比模块  
  文件：`AIseeing/models/confusable_actions.py`  
  易混对：
  - `writing vs playing_phone`
  - `reading vs sleeping`
  - `discussing vs distracted_turning`

- [ ] `P1` 写骨架增强测试  
  文件：`AIseeing/tests/test_skeleton_adapter.py`、`AIseeing/tests/test_confusable_actions.py`

## 阶段 5：L3 语义扩展版

- [ ] `P2` 扩展 `action_ontology.json`  
  文件：`AIseeing/data/action_ontology.json`  
  增加：
  - `micro_actions`
  - `semantic_behaviors`
  - `positive_micro_actions`
  - `negative_micro_actions`
  - `state_prior`

- [ ] `P2` 增加一个可演示新行为  
  建议行为：`peer_peeking` 或 `off_task_looking_around`。  
  目标：展示“语义原型扩展新行为”的能力。

- [ ] `P2` 写语义扩展测试  
  文件：`AIseeing/tests/test_ontology_prototypes.py`  
  目标：新增行为配置后能进入原型匹配流程。

## 阶段 6：消融实验与答辩材料

- [ ] `P1` 准备消融实验表  
  文件：`AIseeing/docs/CSL-PMNet消融实验设计.md`  
  实验组：
  - baseline：YOLO/行为标签 + ProxyStateEngine
  - L1：Action-Token Memory
  - L1 + MicroActionHead
  - L2 + SkeletonAdapter
  - L2 + SemanticPrototypeBank

- [ ] `P1` 准备答辩追问回答  
  文件：`AIseeing/docs/CSL-PMNet答辩问答.md`  
  必须覆盖：
  - 和普通 YOLO 的区别
  - 是否真正 zero-shot
  - 没有骨架输入时模型是否成立
  - 为什么不用大型视频模型
  - 微行为标签从哪里来

- [ ] `P1` 准备 5 分钟 Demo 脚本  
  文件：`AIseeing/docs/比赛现场演示脚本.md`  
  内容：
  - 打开系统
  - 导入 20 样本
  - 批量推理
  - 展示单个样本证据链
  - 展示风险反馈
  - 展示总耗时

## 阶段 7：最终验收清单

- [ ] `P0` `python -m pytest tests/ -q` 全部通过。
- [ ] `P0` 原 `/infer` 接口保持兼容。
- [ ] `P0` `/infer/advanced` 能返回高级模型结果。
- [ ] `P0` 20 个样本能批量跑完。
- [ ] `P0` 每个样本都有状态、证据链、风险等级和教师建议。
- [ ] `P0` 高级模型失败时能回退到规则推断。
- [ ] `P1` 至少 3 组易混行为有解释。
- [ ] `P1` 文档、PPT、Demo 脚本能统一使用同一套术语：CSL-PMNet、微行为、语义原型、在线记忆、反馈闭环。

## 推荐开工顺序

1. 先修阶段 0 的小问题。
2. 做 `weak_micro_labels.py` 和对应测试。
3. 做 `classroom_prototypes.py` 和对应测试。
4. 做 `csl_pmnet.py` 和 `online_memory.py`。
5. 接 `/infer/advanced`。
6. 准备 20 样本批量演示脚本。
7. 再做骨架增强和语义扩展。
