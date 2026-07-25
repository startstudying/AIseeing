# Detection 实验

YOLO 行为检测的 mAP / Precision / Recall。

## 入口

```bash
python tools/benchmark_detection_models.py \
  --data data/scbehavior/SCB_HF_YOLO/data.yaml \
  --models yolov8n.pt yolov8s.pt \
  --epochs 1 --batch 2 --imgsz 640 --fraction 0.01
```

证据导出(每类 P/R/F1 + 混淆矩阵):

```bash
python tools/export_detection_evidence.py \
  --weights runs/detect/local_scb_hf_once/weights/best.pt \
  --data data/scb_hf_yolo/data.yaml \
  --run-dir runs/detect/local_scb_hf_once \
  --device 0 --batch 4 --workers 0
```

结果落盘到对应 run 的 `evaluation/` 目录。
