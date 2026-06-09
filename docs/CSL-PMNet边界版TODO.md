# CSL-PMNet 边界版 TODO List

> 当前目标：只完成 CSL-PMNet 模型核心。  
> 这份清单的作用是收边界，防止任务膨胀。

## 0. 边界结论

### 本轮必须做

- 可训练的 `torch.nn.Module` 模型主干。
- 行为序列编码。
- 可学习语义原型。
- 多标签微行为预测。
- 课堂状态预测。
- 在线趋势预测。
- 训练损失函数。
- 最小训练/评估闭环。
- 单元测试和 smoke test。

### 本轮只预留接口，不做完整实现

- 骨架输入分支。
- 易混行为对比模块。
- 与 `ProxyStateEngine` 融合。

### 本轮明确不做

- FastAPI 接口。
- 报告生成器改造。
- 比赛样本准备。
- PPT / 答辩材料。
- 教师端 UI。
- 语音播报和弹窗。
- YOLO / RTMPose / OpenPose 部署。
- 大型视频模型训练。

## 1. 模型核心边界

CSL-PMNet 本轮只接受一种稳定输入：

```python
{
    "action_ids": LongTensor[B, T],
    "durations": FloatTensor[B, T],
    "confidences": FloatTensor[B, T],
    "mask": BoolTensor[B, T],
}
```

本轮只输出模型级结果：

```python
{
    "micro_logits": Tensor[B, M],
    "semantic_logits": Tensor[B, S],
    "state_logits": Tensor[B, C],
    "trend_logits": Tensor[B, R],
    "prototype_logits": Tensor[B, S],
    "sequence_embedding": Tensor[B, H],
}
```

不在模型内部做：

- 图片/视频读取。
- YOLO 推理。
- 姿态估计。
- API 请求解析。
- 报告文本生成。

## 2. 文件边界

### 必须新增

- [ ] `AIseeing/models/model_outputs.py`  
  只放常量、label 顺序、dataclass 输出结构。

- [ ] `AIseeing/models/weak_micro_labels.py`  
  只做弱监督 target 生成，不参与模型 forward。

- [ ] `AIseeing/models/classroom_prototypes.py`  
  只定义语义原型和初始化矩阵，不做训练循环。

- [ ] `AIseeing/models/csl_pmnet.py`  
  只放模型结构：encoder、memory、prototype bank、heads、forward、predict。

- [ ] `AIseeing/models/csl_losses.py`  
  只放 loss 计算，不放模型结构。

- [ ] `AIseeing/train_csl_pmnet.py`  
  只训练 CSL-PMNet，不处理 YOLO 或姿态模型。

- [ ] `AIseeing/evaluate_csl_pmnet.py`  
  只评估 CSL-PMNet 输出指标。

### 暂不修改

- [ ] `AIseeing/api/app.py`  
  暂不接 API。

- [ ] `AIseeing/pipeline/report_generator.py`  
  暂不接报告。

- [ ] `AIseeing/models/proxy_head.py`  
  暂不改规则引擎。

## 3. P0：常量与输出结构

- [ ] 定义行为标签顺序 `ACTION_LABELS`
- [ ] 定义微行为顺序 `MICRO_ACTIONS`
- [ ] 定义语义行为顺序 `SEMANTIC_BEHAVIORS`
- [ ] 定义状态顺序 `CLASSROOM_STATES`
- [ ] 定义趋势顺序 `TRENDS`
- [ ] 定义 `CSLPMNetBatchOutput`
- [ ] 定义 `CSLPMNetPrediction`
- [ ] 写测试：常量长度稳定、输出结构可实例化

验收：

```powershell
python -m pytest tests/test_csl_pmnet_forward.py -q
```

## 4. P0：弱监督 target 生成

- [ ] 实现 `label_to_micro_target(label)`
- [ ] 实现 `build_micro_targets(actions, window_seconds)`
- [ ] 实现 `build_semantic_targets(micro_targets)`
- [ ] 实现 `build_state_target(actions)`
- [ ] 实现 `build_trend_target(state_sequence)`
- [ ] 写测试：`writing`、`play_phone`、`sleeping`、未知 label

边界：

- 只生成训练 target。
- 不参与模型推理。
- 不写入文件。

验收：

```powershell
python -m pytest tests/test_weak_micro_labels.py -q
```

## 5. P0：语义原型初始化

- [ ] 定义 `BehaviorPrototype`
- [ ] 定义默认原型 `DEFAULT_PROTOTYPES`
- [ ] 实现 `prototype_target_matrix()`
- [ ] 实现 `state_prior_matrix()`
- [ ] 写测试：原型矩阵 shape、核心微行为存在

边界：

- 原型文件只提供初始化和配置。
- 可学习参数在 `csl_pmnet.py` 的 `LearnablePrototypeBank` 里。

验收：

```powershell
python -m pytest tests/test_classroom_prototypes.py -q
```

## 6. P0：ActionSequenceEncoder

- [ ] 实现 `ActionSequenceEncoder`
- [ ] 使用 label embedding
- [ ] 使用 duration projection
- [ ] 使用 confidence projection
- [ ] 使用 position embedding
- [ ] 输出 `[B, T, H]`
- [ ] 写 shape 测试

边界：

- 不做状态预测。
- 不做 weak label。
- 不做 prototype matching。

验收：

```powershell
python -m pytest tests/test_csl_pmnet_forward.py::test_action_sequence_encoder_shapes -q
```

## 7. P0：TemporalMemoryEncoder

- [ ] 实现 GRU 版 `TemporalMemoryEncoder`
- [ ] 输入 `[B, T, H]`
- [ ] 输出 `sequence_embedding [B, H]`
- [ ] 输出 `contextual_tokens [B, T, H]`
- [ ] 支持 mask
- [ ] 写顺序敏感测试

边界：

- 第一版必须实现 GRU。
- Transformer 只作为可选参数，不作为 P0 必须项。

验收：

```powershell
python -m pytest tests/test_csl_pmnet_forward.py::test_temporal_memory_encoder_uses_order -q
```

## 8. P0：LearnablePrototypeBank

- [ ] 用 `prototype_target_matrix()` 初始化 prototype embedding
- [ ] prototype 是 `nn.Parameter`
- [ ] 输入 `sequence_embedding [B, H]`
- [ ] 输出 `prototype_logits [B, S]`
- [ ] 使用 cosine similarity
- [ ] 写 shape 和初始化测试

边界：

- 不在这里写 loss。
- 不在这里写语义行为最终分类。

验收：

```powershell
python -m pytest tests/test_csl_pmnet_forward.py::test_learnable_prototype_bank_shapes -q
```

## 9. P0：多任务 heads

- [ ] 实现 `MultiLabelMicroActionHead`
- [ ] 实现 `SemanticBehaviorHead`
- [ ] 实现 `StateHead`
- [ ] 实现 `TrendHead`
- [ ] 所有 head 都只吃 tensor，不吃原始 actions
- [ ] 写输出 shape 测试

输出：

```text
micro_logits: [B, M]
semantic_logits: [B, S]
state_logits: [B, C]
trend_logits: [B, R]
```

验收：

```powershell
python -m pytest tests/test_csl_pmnet_forward.py::test_multitask_heads_shapes -q
```

## 10. P0：CSLPMNet.forward

- [ ] 组合 encoder、memory、prototype bank、heads
- [ ] 实现 `forward(batch)`
- [ ] 返回 `CSLPMNetBatchOutput`
- [ ] 写完整 forward 测试
- [ ] 确保 CPU 可运行

边界：

- `forward()` 不返回中文解释。
- `forward()` 不调用规则引擎。
- `forward()` 不读写磁盘。

验收：

```powershell
python -m pytest tests/test_csl_pmnet_forward.py::test_csl_pmnet_forward_outputs_all_tasks -q
```

## 11. P0：CSLPMNet.predict

- [ ] 实现 `predict(actions, window_seconds=20.0)`
- [ ] 内部把 actions 转成 batch tensor
- [ ] 调用 `forward()`
- [ ] 把 logits 转成可读结果
- [ ] 返回 `CSLPMNetPrediction`
- [ ] 生成简短 evidence

边界：

- 只做模型级解释。
- 不生成完整报告。
- 不调用 FastAPI。

验收：

```powershell
python -m pytest tests/test_csl_pmnet_forward.py::test_csl_pmnet_predict_returns_readable_result -q
```

## 12. P0：Loss

- [ ] 新建 `CSLPMNetLoss`
- [ ] 实现 `state_ce`
- [ ] 实现 `micro_bce`
- [ ] 实现 `semantic_bce`
- [ ] 实现 `trend_ce`
- [ ] 实现 `prototype_alignment`
- [ ] 返回 `total_loss` 和 `components`
- [ ] 写 backward 测试

边界：

- `confusable_margin` 暂时只预留接口。
- `temporal_smoothness` 暂时只预留接口。
- P0 先保证主 loss 可训练。

验收：

```powershell
python -m pytest tests/test_csl_losses.py -q
```

## 13. P1：Dataset 与 collate

- [ ] 新建 `tools/build_csl_pmnet_dataset.py`
- [ ] 支持从 actions JSON 生成 JSONL
- [ ] 实现 `CSLDataset`
- [ ] 实现 `collate_csl_batch`
- [ ] 输出 padded batch
- [ ] 写 dataset builder 测试

边界：

- 只处理 actions。
- 不处理图片。
- 不处理视频。
- 不处理姿态文件。

验收：

```powershell
python -m pytest tests/test_csl_dataset_builder.py -q
```

## 14. P1：训练脚本

- [ ] 新建 `train_csl_pmnet.py`
- [ ] 支持 train/val JSONL
- [ ] 支持 CPU/GPU 自动选择
- [ ] 固定 seed
- [ ] 保存 `best.pt`
- [ ] 保存 `history.json`
- [ ] 保存 `train_args.json`
- [ ] 写 1 epoch smoke test

边界：

- 只训练 CSL-PMNet。
- 不训练 YOLO。
- 不训练姿态模型。

验收：

```powershell
python -m pytest tests/test_train_csl_pmnet_smoke.py -q
```

## 15. P1：评估脚本

- [ ] 新建 `evaluate_csl_pmnet.py`
- [ ] 加载 checkpoint
- [ ] 加载 JSONL
- [ ] 输出 state accuracy
- [ ] 输出 micro macro F1
- [ ] 输出 semantic macro F1
- [ ] 输出 trend accuracy
- [ ] 保存 JSON 评估报告

边界：

- 不做可视化。
- 不生成比赛报告。

## 16. P2：后续接口预留

### 骨架接口

- [ ] 新建 `skeleton_adapter.py`
- [ ] 定义标准骨架 tensor shape
- [ ] 定义 `SkeletonFeatureEncoder` 空壳和 shape test
- [ ] 不接真实姿态估计器

### 易混行为接口

- [ ] 新建 `confusable_actions.py`
- [ ] 定义易混 pair
- [ ] 定义 `ConfusableMarginLoss`
- [ ] 第一版不强制接入主 loss

### 规则融合接口

- [ ] 暂不改 `proxy_head.py`
- [ ] 后续单独做 `combine_with_proxy`

## 17. 总体验收

- [ ] `python -m pytest tests/test_weak_micro_labels.py -q`
- [ ] `python -m pytest tests/test_classroom_prototypes.py -q`
- [ ] `python -m pytest tests/test_csl_pmnet_forward.py -q`
- [ ] `python -m pytest tests/test_csl_losses.py -q`
- [ ] `python -m pytest tests/test_csl_dataset_builder.py -q`
- [ ] `python -m pytest tests/test_train_csl_pmnet_smoke.py -q`
- [ ] `python -m pytest tests/ -q`

模型能力验收：

- [ ] `CSLPMNet.forward()` 输出所有 logits。
- [ ] `CSLPMNet.predict()` 输出可读状态。
- [ ] `CSLPMNetLoss` 能 backward。
- [ ] tiny dataset 能训练 1 epoch。
- [ ] checkpoint 能保存。
- [ ] checkpoint 能加载评估。
- [ ] 当前模型不依赖图片、视频、YOLO、姿态估计器、API。

## 18. 推荐开工顺序

1. `model_outputs.py`
2. `weak_micro_labels.py`
3. `classroom_prototypes.py`
4. `ActionSequenceEncoder`
5. `TemporalMemoryEncoder`
6. `LearnablePrototypeBank`
7. 多任务 heads
8. `CSLPMNet.forward`
9. `CSLPMNet.predict`
10. `CSLPMNetLoss`
11. dataset/collate
12. train script
13. evaluate script
14. P2 接口预留
## 2026-06-05 Supervision Status

- [x] Focused model plan tests passed: 44 tests.
- [x] Full local test suite passed: 138 tests.
- [x] `CSLPMNet.forward()` outputs all model logits.
- [x] `CSLPMNet.predict()` returns readable prediction output.
- [x] `CSLPMNetLoss` supports backward training.
- [x] Tiny dataset can train for 1 epoch and save checkpoints.
- [x] Checkpoint loading/evaluation path is covered by the test suite.
- [x] Current CSL-PMNet model core does not depend on images, videos, YOLO, pose estimators, or API code.
- [ ] Remote YOLO/CSL training status check is blocked until `AISEEING_SSH_PASSWORD` is available in the thread environment.
