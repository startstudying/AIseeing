# Engagement 实验

课堂状态(state)与趋势(trend)的每类 P/R/F1 + 混淆矩阵。

## 背景

baseline 的 state_accuracy 0.994 / trend_accuracy 0.985 被类别不平衡主导
(active_engaged 79%、stable 95.5%),论文必须报每类指标与混淆矩阵。
手工分析见 `docs/baseline_v2_1.md` §4。

## 待写

固化为脚本:从 `eval_report.json` 的 `per_sample_predictions` 计算
每类 precision/recall/f1 + 混淆矩阵,输出 CSV。
