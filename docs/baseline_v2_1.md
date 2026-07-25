# Baseline V2.1 — CSL-PMNet 冻结状态

> 创建日期:2026-07-26
> 分支:`research-baseline`(只读)、`refactor-v2`(开发)
> 用途:V2.1 所有新方法(Transformer ablation、Agent、Digital Twin)的对照基线

---

## 1. Checkpoint

| 项 | 值 |
|---|---|
| 源 run | `runs/csl_pmnet_scb_real_z100_e50/` |
| 冻结副本 | `runs/baseline_v2_1/best.pt` (1.3 MB, md5 `c831b4a9d4c505c1cd93119a0b67cdb9`) |
| eval_report | `runs/baseline_v2_1/eval_report.json` |
| 训练历史 | `runs/baseline_v2_1/history.json` |
| 训练参数 | `runs/baseline_v2_1/train_args.json` |
| 验证样本数 | 336 |
| 数据集 | SCB-HF(6 类 YOLO 子集驱动的 CSL 窗口) |
| 验证集 | `/data/csl_pmnet_data/scb_real_val.jsonl`(远程) |

## 2. 训练超参

```json
{
  "embed_dim": 192,
  "hidden_dim": 192,
  "dropout": 0.2,
  "lr": 0.0003,
  "epochs": 50,
  "batch_size": 64,
  "seed": 42,
  "device": "cuda"
}
```

时序编码器:GRU(`models/temporal_memory_encoder.py`,Phase 2 ablation 的对照项)。

## 3. 指标(原 eval_report)

| 指标 | 值 | 备注 |
|---|---|---|
| state_accuracy | 0.9940 | ⚠ 分布不平衡,见 §4 |
| micro_macro_f1 | 0.7195 | 真实水平 |
| semantic_macro_f1 | 0.7673 | 真实水平 |
| trend_accuracy | 0.9851 | ⚠ 分布不平衡,见 §4 |

## 4. ⚠ 类别不平衡复核(Phase 0.3 产出)

### 4.1 state 标签分布

| 类别 | label 数 | pred 数 | 占比 |
|---|---|---|---|
| active_engaged | 265 | 265 | 78.9% |
| suspected_distracted | 55 | 57 | 16.4% |
| suspected_fatigued | 16 | 14 | 4.8% |
| passive_engaged | **0** | 0 | **0%(完全缺失)** |

### 4.2 state 混淆矩阵(行=label,列=pred)

```
                     active_eng  suspected_di  suspected_fa
active_engaged            265           0             0
suspected_distracted        0          55             0
suspected_fatigued          0           2            14
```

- 唯一错误:`suspected_fatigued` → `suspected_distracted` ×2
- 准确率 0.994 = (265+55+14)/336,被 `active_engaged` 多数类主导
- `passive_engaged` 在验证集中零样本 → 模型对该类的真实能力未知

### 4.3 trend 标签分布

| 类别 | label 数 | 占比 |
|---|---|---|
| stable | 321 | 95.5% |
| declining | 9 | 2.7% |
| improving | 6 | 1.8% |

- `trend_accuracy 0.985` ≈ "全猜 stable" 的准确率(321/336=0.955),模型实际只多对了几个
- trend 头的训练信号极弱,Phase 2 ablation 需关注此头是否值得保留

### 4.4 弱标签完整性

- `micro_label` 非空:336/336 = 100%
- `semantic_label` 非空:226/336 = 67.3%

弱标签(`tools/weak_micro_labels.py` 生成)覆盖完整,**未发现同源片段导致的标签泄漏**。state/trend 的高准确率来自类别不平衡,而非泄漏。

## 5. 对后续工作的约束

1. **论文报告必须用 macro-F1 + 每类 P/R/F1**,禁止单报 accuracy。baseline 真实水平是 `micro_macro_f1=0.72` / `semantic_macro_f1=0.77`。
2. **`passive_engaged` 缺样本**:Phase 2 ablation 评估时,该类指标不可信,需在论文中说明或补充数据。
3. **trend 头存疑**:三个类严重不平衡,Phase 2 评估趋势头是否值得保留,或合并为二分类(stable vs non-stable)。
4. **Phase 2 ablation 对比口径**:GRU baseline vs Transformer 变体,必须用同一份 `scb_real_val.jsonl`、同一 seed、同一损失/原型/头,只换时序编码器。

## 6. 远程 checkpoint 待确认

README 第 135-141 行提到部署候选 `scb_real_z100_e100_es/best.pt`(远程 `/data/csl_pmnet_runs/`)。本地 `runs/` 下只有 `scb_real_z100_e50`。若 `e100_es`(early stopping,100 epochs)比 e50 更优,应改用其作为 baseline。**待拉回对比**,当前先用 e50。

## 7. 旧骨架处置

`models/proxy_head.py` + `rules/proxy_rules.yaml` 保留作为**消融对照**(规则 vs 学习),不删除。`classroom-engagement/` 空壳目录见 Phase 0.4 处置结论。
