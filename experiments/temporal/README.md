# Temporal 实验

CSL-PMNet 时序建模的整体指标:state_accuracy / micro_macro_f1 / semantic_macro_f1 / trend_accuracy。

## 入口

```bash
python evaluate_csl_pmnet.py \
  --checkpoint runs/baseline_v2_1/best.pt \
  --data-jsonl data/csl_pmnet_scb_real/scb_real_val.jsonl \
  --output-json experiments/temporal/baseline_eval.json \
  --device cpu
```

baseline 数字见 `docs/baseline_v2_1.md`。论文需补每类 P/R/F1(见 engagement/)。
