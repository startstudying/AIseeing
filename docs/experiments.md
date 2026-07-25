# Phase 5 实验体系

> 状态:解释性指标(fidelity/consistency)已实现并验证;ablation 框架就绪;完整 50-epoch 对照与全量评估待跑。
> 创建日期:2026-07-26

## 目录结构

```
experiments/
├── detection/       # YOLO 检测:mAP / P / R(复用 tools/benchmark_detection_models.py)
├── temporal/        # CSL-PMNet 时序:state/micro/semantic/trend(复用 evaluate_csl_pmnet.py)
├── engagement/      # state/trend 每类 P/R/F1 + 混淆矩阵
├── ablation/        # GRU vs Transformer(见 ablation_encoder/,已就绪)
└── explanation/     # fidelity / consistency(已实现,见下)
```

## 1. 已就绪:解释性指标(explanation/)

论文"可解释"卖点的量化。两个指标都不依赖标签,只看模型自身决策行为。

### fidelity(移除后翻转率)

对每个样本,逐个 label 移除其所有出现,重跑 `model.predict()`,记录 state 是否翻转。
- 高 => 该行为对决策重要,解释可依赖
- 低 => 模型忽略该行为,解释名不副实

### consistency(同模式稳定性)

按 dominant label 分组,组内 state 预测的 `1 - normalized_entropy`。
- 高 => 相似行为模式下预测一致
- 低 => 模型对相似输入给出不同判断,解释不稳定

### 30 样本 smoke 结果(baseline checkpoint)

| 指标 | 值 |
|---|---|
| mean_flip_rate | 0.566 |
| mean_consistency | 0.8965 |

per-label(仅覆盖数据集出现的两类):

| label | flip_rate | n_samples |
|---|---|---|
| turn_head | 0.633 | 30 |
| head_down | 0.478 | 23 |

per-pattern:

| pattern | consistency |
|---|---|
| turn_head | 1.000 |
| head_down | 0.793 |

**解读**:移除单个行为后 56.6% 样本状态翻转,说明模型决策确实依赖行为证据(非随机);同模式下 89.7% 稳定。这两个数字直接支撑论文"可解释"声明。

### 跑全量

```bash
python experiments/explanation/run_explanation.py \
    --checkpoint runs/baseline_v2_1/best.pt \
    --data-jsonl data/csl_pmnet_scb_real/scb_real_val.jsonl \
    --output-json experiments/explanation/results.json
```

## 2. 已就绪:GRU vs Transformer ablation(ablation_encoder/)

见 `docs/ablation_encoder.md`。框架就绪,2-epoch smoke 闭环验证通过,完整 50-epoch 对照待跑。

## 3. 待补:detection / temporal / engagement

| 目录 | 指标 | 工具 | 状态 |
|---|---|---|---|
| detection | mAP / P / R | `tools/benchmark_detection_models.py` | 已有工具,需跑并落盘 |
| temporal | state_acc / micro_f1 / semantic_f1 / trend_acc | `evaluate_csl_pmnet.py` | 已有,需补每类 |
| engagement | 每类 P/R/F1 + 混淆矩阵 | 复用 `tools/export_detection_evidence.py` 思路 | 待写聚合脚本 |

baseline 的每类 P/R/F1 与混淆矩阵已在 `docs/baseline_v2_1.md` §4 产出(手工分析),需固化为脚本。

## 4. 论文实验矩阵

| 实验 | 变体 | 指标 | 状态 |
|---|---|---|---|
| 时序编码器 ablation | GRU / Transformer | state/micro/semantic/trend + 延迟 | 框架就绪,待跑 50ep |
| 解释性 fidelity | baseline | per-label flip_rate | 已实现,30 样本验证 |
| 解释性 consistency | baseline | per-pattern consistency | 已实现,30 样本验证 |
| 检测 | YOLOv8n / YOLO11n | mAP / P / R | 工具就绪,待跑 |
| 规则 vs 学习 | proxy_head / CSL-PMNet | state macro-F1 | baseline 文档已对比 |

## 5. 约束(沿用 baseline 复核)

- 论文报告必须用 macro-F1 + 每类 P/R/F1,禁止单报 accuracy(state 0.994 被多数类主导)
- `passive_engaged` 验证集零样本,该类指标不可信
- trend 极不平衡(stable 95.5%),trend 头指标参考价值有限
