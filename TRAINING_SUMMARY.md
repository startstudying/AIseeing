# 训练模型 - 完整指南

## 当前可用数据

| 数据源 | 数量 | 状态 | 标注情况 |
|:---|:---:|:---:|:---:|
| **youku_frames_v2** | 2,520 帧 | ✅ 可用 | ❌ 需标注 |
| **SAV videos** | 339 视频 | ✅ 可用 | ❌ 需提取+标注 |
| **SCB-dataset** | 0 图片 | ⚠️ 需下载 | - |

---

## 训练方案

### 方案 A: 使用 youku_frames_v2（最快开始）

**已有数据**: 2,520 帧（来自 3 个优酷视频）

```bash
# 1. 标注数据
pip install labelImg
labelImg data/youku_frames_v2/frames/ data/classes.txt

# 2. 划分数据集
python tools/split_dataset.py \
    --input data/youku_frames_v2/frames \
    --output data/youku_train \
    --train-ratio 0.8

# 3. 训练
python train.py \
    --data data/youku_train/data.yaml \
    --epochs 50 \
    --imgsz 640 \
    --batch 16 \
    --name youku_v1
```

### 方案 B: 下载 SCB-dataset3（推荐，有百度网盘）

**数据规模**: 5,686 图片 + 45,578 标注

```bash
# 1. 下载（手动）
# 访问: https://pan.baidu.com/s/1keysWqSPnVCftQqDogKb4w?pwd=SCB5
# 提取码: SCB5

# 2. 转换格式
python tools/convert_scbehavior.py \
    --src data/scb_download/annotations.json \
    --image-root data/scb_download/images \
    --out-root data/scbehavior \
    --format yolo

# 3. 训练
python train.py \
    --data data/scbehavior/data.yaml \
    --epochs 100 \
    --name scb_v1
```

### 方案 C: 处理更多优酷视频

```bash
# 处理全部 758 个视频（预计产出 ~570,000 帧）
python tools/stream_process_videos_v2.py \
    --links /root/video_link.txt \
    --output data/youku_all \
    --interval 2.0

# 然后标注 → 划分 → 训练
```

### 方案 D: 合成数据（测试用）

```bash
# 生成合成数据
python tools/generate_synthetic_data.py \
    --output data/synthetic \
    --num-images 1000 \
    --num-classes 10

# 训练
python train.py \
    --data data/synthetic/data.yaml \
    --epochs 10 \
    --name synthetic_test
```

---

## 一键训练

```bash
# 使用脚本快速开始
./scripts/quick_train.sh
```

---

## 训练参数建议

### 小规模数据 (<1000张)
```bash
python train.py \
    --data data.yaml \
    --epochs 50 \
    --imgsz 640 \
    --batch 16 \
    --weights yolov8n.pt  # 小模型，防止过拟合
```

### 中规模数据 (1000-5000张)
```bash
python train.py \
    --data data.yaml \
    --epochs 100 \
    --imgsz 640 \
    --batch 16 \
    --weights yolov8s.pt  # 中等模型
```

### 大规模数据 (>5000张)
```bash
python train.py \
    --data data.yaml \
    --epochs 150 \
    --imgsz 640 \
    --batch 32 \
    --weights yolov8m.pt  # 大模型
```

---

## 数据增强

```bash
python train.py \
    --data data.yaml \
    --epochs 100 \
    --hsv_h 0.015 \
    --hsv_s 0.7 \
    --hsv_v 0.4 \
    --degrees 5.0 \
    --translate 0.1 \
    --scale 0.5 \
    --fliplr 0.5
```

---

## 类别映射

AIseeing 使用统一标签系统:

| ID | 标签 | 说明 |
|:---:|:---|:---|
| 0 | read | 阅读/看书 |
| 1 | write | 书写/写字 |
| 2 | lookup | 抬头看 |
| 3 | raise_hand | 举手 |
| 4 | turn_head | 扭头/转头 |
| 5 | stand | 站立 |
| 6 | discuss | 讨论/交流 |
| 7 | sleep | 睡觉/趴桌 |
| 8 | phone | 玩手机 |
| 9 | head_down | 低头 |

---

## 训练流程图

```
┌─────────────────┐     ┌─────────────┐     ┌─────────────┐
│  优酷视频链接    │────▶│  下载视频    │────▶│  提取帧      │
│  (758个)        │     │  (yt-dlp)   │     │  (2秒间隔)   │
└─────────────────┘     └─────────────┘     └──────┬──────┘
                                                   │
┌─────────────────┐     ┌─────────────┐           │
│  百度网盘 SCB    │────▶│  下载解压    │           │
│  (5,686张)      │     │  (SCB5)     │           │
└─────────────────┘     └──────┬──────┘           │
                               │                  ▼
                               │           ┌─────────────┐
                               │           │  人工标注    │
                               │           │  (LabelImg) │
                               │           └──────┬──────┘
                               │                  │
                               ▼                  ▼
                        ┌─────────────┐     ┌─────────────┐
                        │  格式转换    │     │  划分训练/   │
                        │  (YOLO)     │     │  验证集      │
                        └──────┬──────┘     └──────┬──────┘
                               │                  │
                               └────────┬─────────┘
                                        ▼
                                 ┌─────────────┐
                                 │   训练模型   │
                                 │  (YOLOv8)   │
                                 └──────┬──────┘
                                        ▼
                                 ┌─────────────┐
                                 │   模型评估   │
                                 │  (infer.py) │
                                 └─────────────┘
```

---

## 推荐下一步

1. **立即开始**: 使用现有的 `youku_frames_v2/` (2,520帧) 进行标注训练
2. **扩充数据**: 继续处理更多优酷视频
3. **获取标注数据**: 下载 SCB-dataset3（如有百度网盘）

**当前最佳选择**: 先使用 youku_frames_v2 训练一个基础模型，然后逐步扩充数据。

---

## Local Evidence Export

The local one-epoch smoke run at `runs/detect/local_scb_hf_once` is intended to
prove the training/evaluation pipeline, not to claim final model quality. For
judge-facing materials, export and cite the following evidence:

- `evaluation/evaluation_summary.json`
- `evaluation/per_class_metrics.csv`
- `evaluation/class_sample_counts.csv`
- `evaluation/state_sample_counts.csv`
- `evaluation/confusion_matrix.csv`
- `confusion_matrix.png`
- `confusion_matrix_normalized.png`
- `BoxF1_curve.png`
- `BoxPR_curve.png`

Required interpretation: discuss per-class Precision/Recall/F1 and raw sample
support. Do not report only a headline accuracy or mAP value. The class/state
sample counts are raw YOLO label support, while Ultralytics may remove
duplicate labels or ignore corrupt validation images before calculating metrics.
