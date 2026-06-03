# CSL-PMNet v2 高级模型开发 TODO List

> 当前阶段只做模型，不做比赛演示、现场样本材料、展示文稿、答辩脚本和教师端 UI。
>
> 模型目标：把 CSL-PMNet 从“规则式微行为推理器”升级为“可训练的多任务时序原型网络”。模型应能基于课堂行为序列，学习微行为、语义行为、课堂状态和在线趋势，并预留骨架分支。

## 0. 重新定位

上一版 TODO 偏稳，但确实偏简单：它主要依赖弱标签、手写原型和规则趋势，适合快速跑通，不够像高级模型。

v2 版本必须具备以下特征：

- 有真正的 `torch.nn.Module` 主干。
- 输入不是单个标签统计，而是行为时间序列。
- 微行为、语义行为、课堂状态、趋势是多任务联合输出。
- 语义原型不是纯规则，而是可学习 prototype embedding。
- 易混行为有 contrastive / margin 约束。
- 弱标签只作为训练信号来源，不作为最终模型本体。
- 规则引擎只做兜底和解释，不再是核心模型。

## 1. CSL-PMNet v2 总体结构

模型主链路：

```text
Action Window Sequence
-> ActionSequenceEncoder
-> Optional SkeletonFeatureEncoder
-> CrossModalFusion
-> TemporalMemoryEncoder
-> LearnablePrototypeBank
-> MultiLabelMicroActionHead
-> SemanticBehaviorHead
-> ConfusableContrastiveHead
-> StateTrendMultiTaskHead
-> CSLPMNetResult
```

第一版高级模型先实现 action-only 路线：

```text
actions sequence
-> ActionSequenceEncoder
-> TemporalMemoryEncoder
-> LearnablePrototypeBank
-> MicroActionHead / SemanticHead / StateHead / TrendHead
```

骨架路线作为接口预留：

```text
skeleton sequence
-> SkeletonFeatureEncoder
-> CrossModalFusion
```

## 2. 文件结构

### P0 必须新增

```text
AIseeing/models/model_outputs.py
AIseeing/models/weak_micro_labels.py
AIseeing/models/classroom_prototypes.py
AIseeing/models/csl_pmnet.py
AIseeing/models/csl_losses.py
AIseeing/models/online_memory.py
AIseeing/tests/test_weak_micro_labels.py
AIseeing/tests/test_classroom_prototypes.py
AIseeing/tests/test_csl_pmnet_forward.py
AIseeing/tests/test_csl_losses.py
AIseeing/tests/test_online_memory.py
```

### P1 训练评估新增

```text
AIseeing/tools/build_csl_pmnet_dataset.py
AIseeing/train_csl_pmnet.py
AIseeing/evaluate_csl_pmnet.py
AIseeing/tests/test_csl_dataset_builder.py
AIseeing/tests/test_train_csl_pmnet_smoke.py
```

### P2 骨架增强预留

```text
AIseeing/models/skeleton_adapter.py
AIseeing/models/confusable_actions.py
AIseeing/tests/test_skeleton_adapter.py
AIseeing/tests/test_confusable_actions.py
```

## 3. P0：模型常量与输出结构

- [ ] 新建 `AIseeing/models/model_outputs.py`

- [ ] 定义行为、微行为、语义行为、状态和趋势常量

  行为标签：

  ```text
  read
  write
  lookup
  raise_hand
  turn_head
  stand
  discuss
  sleep
  phone
  head_down
  drinking
  lecture
  play_phone
  sleeping
  talking
  watch_computer
  writing
  unknown
  ```

  微行为：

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

  语义行为：

  ```text
  writing
  reading
  listening
  raising_hand
  discussing
  playing_phone
  sleeping
  distracted_turning
  fatigued_head_down
  ```

  状态：

  ```text
  active_engaged
  passive_engaged
  suspected_distracted
  suspected_fatigued
  ```

  趋势：

  ```text
  stable_engaged
  sustained_distracted
  fatigue_rising
  attention_recovered
  unstable
  ```

- [ ] 定义 `CSLPMNetResult`

  字段：

  ```python
  micro_actions: dict[str, float]
  semantic_behaviors: dict[str, float]
  state: str
  state_scores: dict[str, float]
  confidence: float
  trend: str
  trend_scores: dict[str, float]
  evidence: list[str]
  prototype_scores: dict[str, float]
  debug: dict[str, object]
  ```

- [ ] 定义 `CSLPMNetBatchOutput`

  用于训练 forward：

  ```python
  micro_logits: torch.Tensor
  semantic_logits: torch.Tensor
  state_logits: torch.Tensor
  trend_logits: torch.Tensor
  prototype_logits: torch.Tensor
  sequence_embedding: torch.Tensor
  ```

- [ ] 写测试 `AIseeing/tests/test_csl_pmnet_forward.py`

  验证：

  - 常量长度稳定。
  - `CSLPMNetResult` 可实例化。
  - `confidence`、分数字段使用 0-1 范围。

## 4. P0：弱监督标签生成器

弱标签不是模型本体，只负责把现有行为数据转成训练目标。

- [ ] 新建 `AIseeing/models/weak_micro_labels.py`

- [ ] 实现 `build_micro_targets(actions, window_seconds)`

  输出固定顺序的 multi-hot / soft target：

  ```python
  torch.Tensor shape = [num_micro_actions]
  ```

- [ ] 实现 `build_semantic_targets(actions, micro_targets)`

  输出语义行为 soft target：

  ```python
  torch.Tensor shape = [num_semantic_behaviors]
  ```

- [ ] 实现 `build_state_target(actions)`

  输出状态 class index。

- [ ] 实现 `build_trend_target(state_sequence)`

  输出趋势 class index。

- [ ] 写测试 `AIseeing/tests/test_weak_micro_labels.py`

  必测：

  - `writing` 产生 `writing_motion` 和 `hand_on_desk`。
  - `play_phone` 产生 `phone_like_pose` 和 `attention_shift`。
  - `sleeping` 产生 `still_long` 和 `torso_bend`。
  - 目标 tensor shape 固定。
  - 未知 label 不崩溃。

## 5. P0：语义原型与可学习 PrototypeBank

- [ ] 新建 `AIseeing/models/classroom_prototypes.py`

- [ ] 定义 `BehaviorPrototype`

  字段：

  ```python
  name: str
  description: str
  positive_micro_actions: tuple[str, ...]
  negative_micro_actions: tuple[str, ...]
  state_prior: str
  confusable_with: tuple[str, ...]
  ```

- [ ] 定义 `DEFAULT_PROTOTYPES`

  至少包含：

  ```text
  writing
  reading
  listening
  raising_hand
  discussing
  playing_phone
  sleeping
  distracted_turning
  fatigued_head_down
  ```

- [ ] 实现 `prototype_target_matrix()`

  输出：

  ```python
  shape = [num_semantic_behaviors, num_micro_actions]
  ```

  用于初始化可学习原型。

- [ ] 在 `AIseeing/models/csl_pmnet.py` 中实现 `LearnablePrototypeBank`

  机制：

  - 用 `prototype_target_matrix()` 初始化原型。
  - 原型是 `nn.Parameter`，训练时可更新。
  - 输入序列表示后，计算与每个 prototype 的 cosine similarity。

- [ ] 写测试 `AIseeing/tests/test_classroom_prototypes.py`

  必测：

  - 原型矩阵 shape 正确。
  - `writing` 原型包含 `writing_motion`。
  - `playing_phone` 原型包含 `phone_like_pose`。
  - `sleeping` 原型包含 `still_long`。

## 6. P0：ActionSequenceEncoder

- [ ] 在 `AIseeing/models/csl_pmnet.py` 中实现 `ActionSequenceEncoder`

  输入：

  ```python
  action_ids: LongTensor [batch, seq_len]
  durations: FloatTensor [batch, seq_len]
  confidences: FloatTensor [batch, seq_len]
  mask: BoolTensor [batch, seq_len]
  ```

  输出：

  ```python
  token_embeddings: FloatTensor [batch, seq_len, hidden_dim]
  ```

- [ ] 编码组成

  ```text
  label_embedding
  + duration_projection
  + confidence_projection
  + position_embedding
  ```

- [ ] 测试 `test_action_sequence_encoder_shapes`

  验证：

  - 输入 batch=2、seq_len=5。
  - 输出 shape = `[2, 5, hidden_dim]`。
  - mask 不改变 shape。

## 7. P0：TemporalMemoryEncoder

- [ ] 在 `AIseeing/models/csl_pmnet.py` 中实现 `TemporalMemoryEncoder`

  第一版使用 GRU。

  输入：

  ```python
  token_embeddings: [batch, seq_len, hidden_dim]
  mask: [batch, seq_len]
  ```

  输出：

  ```python
  sequence_embedding: [batch, hidden_dim]
  contextual_tokens: [batch, seq_len, hidden_dim]
  ```

- [ ] 支持 `encoder_type`

  ```text
  gru
  transformer
  ```

  第一版必须实现 `gru`，`transformer` 可以先实现轻量 `nn.TransformerEncoder`。

- [ ] 测试 `test_temporal_memory_encoder_uses_order`

  验证：

  - `[writing, play_phone]` 和 `[play_phone, writing]` 输出不同 embedding。
  - 证明模型不是简单平均。

## 8. P0：多任务预测头

- [ ] 实现 `MultiLabelMicroActionHead`

  输入：

  ```python
  sequence_embedding: [batch, hidden_dim]
  ```

  输出：

  ```python
  micro_logits: [batch, num_micro_actions]
  ```

- [ ] 实现 `SemanticBehaviorHead`

  输入：

  ```python
  sequence_embedding + prototype_logits
  ```

  输出：

  ```python
  semantic_logits: [batch, num_semantic_behaviors]
  ```

- [ ] 实现 `StateTrendMultiTaskHead`

  输出：

  ```python
  state_logits: [batch, 4]
  trend_logits: [batch, 5]
  ```

- [ ] 测试 `test_multitask_heads_shapes`

  验证所有输出 shape 正确。

## 9. P0：CSLPMNet 主模型 forward

- [ ] 实现 `CSLPMNet(nn.Module)`

  初始化参数：

  ```python
  num_actions: int
  num_micro_actions: int
  num_semantic_behaviors: int
  num_states: int
  num_trends: int
  hidden_dim: int = 128
  max_seq_len: int = 32
  encoder_type: str = "gru"
  ```

- [ ] 实现 `forward(batch)`

  输入 batch：

  ```python
  {
      "action_ids": LongTensor [B, T],
      "durations": FloatTensor [B, T],
      "confidences": FloatTensor [B, T],
      "mask": BoolTensor [B, T],
  }
  ```

  输出 `CSLPMNetBatchOutput`。

- [ ] 实现 `predict(actions, student_id=1, window_seconds=20.0)`

  用于单窗口推理，返回 `CSLPMNetResult`。

- [ ] 测试 `test_csl_pmnet_forward_outputs_all_tasks`

  验证：

  - `micro_logits` shape 正确。
  - `semantic_logits` shape 正确。
  - `state_logits` shape 正确。
  - `trend_logits` shape 正确。
  - `prototype_logits` shape 正确。

- [ ] 测试 `test_csl_pmnet_predict_returns_readable_result`

  输入：

  ```python
  [{"label": "writing", "duration": 6.0, "confidence": 0.9}]
  ```

  验证返回：

  - `micro_actions`
  - `semantic_behaviors`
  - `state`
  - `confidence`
  - `evidence`

## 10. P0：训练损失

- [ ] 新建 `AIseeing/models/csl_losses.py`

- [ ] 实现 `CSLPMNetLoss`

  损失组成：

  ```text
  total_loss =
    state_ce
    + micro_bce
    + semantic_bce
    + trend_ce
    + prototype_alignment
    + confusable_margin
    + temporal_smoothness
  ```

- [ ] 第一版必须实现

  ```text
  state_ce
  micro_bce
  semantic_bce
  trend_ce
  prototype_alignment
  ```

- [ ] `confusable_margin` 第一版支持三组

  ```text
  writing vs playing_phone
  reading vs sleeping
  discussing vs distracted_turning
  ```

- [ ] `temporal_smoothness` 可先对同一学生连续窗口的 state logits 做 KL/均方约束。

- [ ] 测试 `AIseeing/tests/test_csl_losses.py`

  必测：

  - loss 是标量。
  - 每个 loss component 都在返回 dict 中。
  - backward 能成功执行。
  - 缺少 optional loss target 时不崩溃。

## 11. P1：训练数据构建

- [ ] 新建 `AIseeing/tools/build_csl_pmnet_dataset.py`

- [ ] 支持输入现有 JSON actions

  来源：

  ```text
  AIseeing/examples/timeline_actions.json
  AIseeing/examples/mock_actions.json
  ```

- [ ] 输出 JSONL

  格式：

  ```json
  {
    "student_id": 1,
    "window_seconds": 20,
    "actions": [
      {"label": "writing", "duration": 6.0, "confidence": 0.9}
    ],
    "micro_targets": [0.0, 1.0],
    "semantic_targets": [0.0, 1.0],
    "state_target": "active_engaged",
    "trend_target": "stable_engaged"
  }
  ```

- [ ] 实现 padding/collate 工具

  输出训练 batch：

  ```python
  action_ids
  durations
  confidences
  mask
  micro_targets
  semantic_targets
  state_targets
  trend_targets
  ```

- [ ] 测试 `AIseeing/tests/test_csl_dataset_builder.py`

  验证：

  - 能从 examples 生成 JSONL。
  - action 序列 padding 正确。
  - target shape 正确。

## 12. P1：训练脚本

- [ ] 新建 `AIseeing/train_csl_pmnet.py`

- [ ] 支持参数

  ```text
  --train-jsonl
  --val-jsonl
  --epochs
  --batch-size
  --lr
  --hidden-dim
  --encoder-type
  --output-dir
  --device
  ```

- [ ] 训练循环

  必须包含：

  - seed 固定。
  - train loss。
  - val state accuracy。
  - val micro macro F1。
  - 保存 `best.pt`。
  - 保存 `train_args.json`。
  - 保存 `history.json`。

- [ ] 测试 `AIseeing/tests/test_train_csl_pmnet_smoke.py`

  用极小 fake JSONL 跑 1 epoch，验证：

  - 训练脚本退出码为 0。
  - 输出目录存在。
  - `best.pt` 存在。
  - `history.json` 存在。

## 13. P1：评估脚本

- [ ] 新建 `AIseeing/evaluate_csl_pmnet.py`

- [ ] 支持参数

  ```text
  --checkpoint
  --data-jsonl
  --output
  --device
  ```

- [ ] 输出评估指标

  ```text
  state_accuracy
  micro_macro_f1
  semantic_macro_f1
  trend_accuracy
  confusion_matrix
  ```

- [ ] 支持保存 JSON 报告

  输出文件：

  ```text
  AIseeing/output/csl_pmnet_eval.json
  ```

## 14. P1：规则引擎融合

- [ ] 实现 `combine_with_proxy(csl_result, proxy_decision)`

  位置：

  ```text
  AIseeing/models/csl_pmnet.py
  ```

- [ ] 融合策略

  ```text
  if csl.state == proxy.state:
      final_state = csl.state
      final_confidence = min(csl.confidence + 0.08, 0.99)
  elif csl.confidence < 0.55:
      final_state = proxy.state
      evidence += ["CSL-PMNet confidence low; fallback to ProxyStateEngine"]
  else:
      final_state = csl.state
      evidence += ["conflict with ProxyStateEngine: ..."]
  ```

- [ ] 测试 `AIseeing/tests/test_csl_proxy_fusion.py`

  验证：

  - 一致时置信度上调。
  - CSL 低置信度时使用 proxy。
  - 冲突时 evidence 包含 conflict。

## 15. P2：骨架增强预留

这一阶段仍然只做模型接口，不部署完整姿态估计器。

- [ ] 新建 `AIseeing/models/skeleton_adapter.py`

- [ ] 定义标准骨架张量

  ```python
  keypoints: FloatTensor [batch, frames, joints, 3]
  joint_mask: BoolTensor [batch, frames, joints]
  pose_quality: FloatTensor [batch, frames]
  ```

- [ ] 实现 `SkeletonFeatureEncoder`

  输入标准骨架张量，输出：

  ```python
  skeleton_embedding: [batch, hidden_dim]
  ```

- [ ] 实现 `CrossModalFusion`

  输入：

  ```python
  action_embedding
  skeleton_embedding
  ```

  输出：

  ```python
  fused_embedding
  ```

- [ ] 测试 shape 和低质量骨架降权。

## 16. P2：易混行为对比模块独立化

- [ ] 新建 `AIseeing/models/confusable_actions.py`

- [ ] 定义易混行为对

  ```text
  writing / playing_phone
  reading / sleeping
  discussing / distracted_turning
  ```

- [ ] 实现 `ConfusableMarginLoss`

  要求：

  - 正类 prototype score 高于负类。
  - margin 可配置。
  - 返回每组 pair 的 loss。

- [ ] 写测试 `AIseeing/tests/test_confusable_actions.py`

## 17. 模型验收标准

- [ ] `python -m pytest tests/test_weak_micro_labels.py -q` 通过。
- [ ] `python -m pytest tests/test_classroom_prototypes.py -q` 通过。
- [ ] `python -m pytest tests/test_csl_pmnet_forward.py -q` 通过。
- [ ] `python -m pytest tests/test_csl_losses.py -q` 通过。
- [ ] `python -m pytest tests/test_online_memory.py -q` 通过。
- [ ] `python -m pytest tests/ -q` 全部通过。
- [ ] `CSLPMNet.forward()` 能返回所有任务 logits。
- [ ] `CSLPMNet.predict()` 能返回可读结果。
- [ ] `CSLPMNetLoss` 能 backward。
- [ ] 训练脚本能在 tiny dataset 上跑完 1 epoch。
- [ ] 模型可以保存和加载权重。
- [ ] action-only 路线不依赖真实姿态估计器。
- [ ] 骨架路线有清晰接口预留。

## 18. 推荐开工顺序

1. `model_outputs.py`
2. `weak_micro_labels.py`
3. `classroom_prototypes.py`
4. `csl_pmnet.py` 中的 `ActionSequenceEncoder`
5. `TemporalMemoryEncoder`
6. `LearnablePrototypeBank`
7. 多任务 heads
8. `CSLPMNet.forward`
9. `CSLPMNet.predict`
10. `csl_losses.py`
11. dataset builder
12. train script
13. evaluate script
14. proxy fusion
15. skeleton adapter
16. confusable margin 独立模块
