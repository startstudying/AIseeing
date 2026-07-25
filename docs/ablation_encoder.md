# Phase 2 Ablation:GRU vs Transformer 时序编码器

> 状态:框架就绪,闭环已验证(2-epoch smoke)。完整 50-epoch 对照实验待跑。
> 创建日期:2026-07-26

## 1. 实验设计

在 CSL-PMNet 统一框架下,只换时序编码器,其余完全一致:

| 变体 | 时序编码器 | 其余组件 |
|---|---|---|
| baseline | GRU(`GRUTemporalEncoder`)| 数据 / 损失 / 原型 / 四个头 / 评估 全部相同 |
| variant-T | Transformer(`TransformerTemporalEncoder`,1 层,4 head,GELU)| 同上 |

唯一改动:`models/temporal_memory_encoder.py` 抽出 `TemporalEncoderBase`,`CSLPMNet.__init__` 通过 `temporal_type` 参数用工厂 `build_temporal_encoder` 选择编码器。

### 评估口径(与 baseline 同)

- state_accuracy + 每类 P/R/F1(不再只看 macro,因 baseline 类别不平衡)
- micro_macro_f1 / semantic_macro_f1
- trend_accuracy
- 单窗口推理延迟(CPU,batch=1,20 次平均)

## 2. 实现关键点

### 2.1 向后兼容(规避目录迁移风险)

- `GRUTemporalEncoder` 的 state_dict 键路径保持 `temporal.gru.*` / `temporal.layer_norm.*`,旧 GRU checkpoint 可直接加载(已回归验证 baseline `runs/baseline_v2_1/best.pt`)
- `TemporalMemoryEncoder` 保留为 `GRUTemporalEncoder` 的别名,旧 import 不破
- `temporal_type` 默认 `'gru'`,未传入时行为与重构前完全一致

### 2.2 Transformer 变体设计

- 输入线性投影 `input_proj` + 可学习位置编码 `pos_embedding`
- `nn.TransformerEncoder`(1 层,nhead=4,FFN=4×hidden,GELU)
- sequence_embedding 用 mask 意义下的 mean-pool(GRU 用最后有效隐藏状态)
- 全 False mask 输出零特征,沿用项目 Phase 2 升级的空 mask 语义

### 2.3 训练 / 评估接入

- `train_csl_pmnet.py` 加 `--temporal-type {gru,transformer}`,写入 checkpoint args
- `evaluate_csl_pmnet.py` 和 `tools/fuse_yolo_csl_pmnet.py` 的 `load_csl_model` 读 `temporal_type` 重建模型

## 3. 闭环验证结果(2-epoch smoke)

用 `data/csl_pmnet_scb_real/`(1086 训练 / 336 验证),2 epoch,seed=42,CPU:

| 变体 | state_acc | micro_f1 | semantic_f1 | trend_acc |
|---|---|---|---|---|
| GRU baseline(50 epoch,已冻结) | 0.9940 | 0.7195 | 0.7673 | 0.9851 |
| Transformer(2 epoch smoke) | 0.9643 | 0.3729 | 0.3825 | 0.9554 |

Transformer 2-epoch 指标低于 GRU baseline 属预期(训练步数差 25 倍)。闭环验证项:
- 训练脚本 `--temporal-type transformer` 正常收敛(val_loss 1.245 → 0.950)
- checkpoint 的 `temporal_type` 正确写入 train_args
- `evaluate_csl_pmnet.py` 正确读出并重建为 `TransformerTemporalEncoder`
- `fuse` 的 `load_csl_model` 正确加载 Transformer checkpoint 并 predict

## 4. 待跑:完整对照实验

```bash
python experiments/ablation_encoder/run_ablation.py \
    --train-jsonl data/csl_pmnet_scb_real/scb_real_train.jsonl \
    --val-jsonl data/csl_pmnet_scb_real/scb_real_val.jsonl \
    --output-dir experiments/ablation_encoder/results \
    --epochs 50 --batch-size 64 --lr 3e-4 \
    --embed-dim 192 --hidden-dim 192 --dropout 0.2 \
    --seed 42 --device cpu
```

产出 `experiments/ablation_encoder/results/ablation_summary.json`,含两个变体的指标 + 推理延迟。

## 5. 论文叙事

创新点不是"提出了 Engagement Transformer",而是"在 CSL-PMNet 统一框架下,对比 GRU 与 Transformer 在课堂行为时序建模上的表现"。可能结论:
- Transformer 显著优于 GRU → 时序自注意力对行为序列建模有帮助
- 两者相当 → GRU 已足够,参数效率更高
- Transformer 不如 GRU → 数据规模或序列长度不足以发挥自注意力优势

三种结论都有论文价值,以数据为准。

## 6. 已知约束(来自 baseline 复核)

- `passive_engaged` 在验证集零样本,该类指标不可信
- trend 极不平衡(stable 95.5%),trend 头指标参考价值有限
- 论文报告必须用 macro-F1 + 每类 P/R/F1,禁止单报 accuracy
