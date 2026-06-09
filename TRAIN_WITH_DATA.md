# 使用现有数据训练模型

## 当前可用数据概览

```
/root/AIseeing/data/
├── youku_frames_v2/          # ✅ 2,520 帧（从优酷视频提取）
│   └── frames/
├── sav/videos/               # ✅ 339 个视频
├── scbehavior/               # ⚠️ 仅 README，无图片（需百度网盘）
└── classroom_format/         # ✅ 合成数据格式示例
```

---

## 方案 1: 使用 youku_frames 训练（推荐）

### 数据状态
- **来源**: 优酷课堂视频
- **数量**: 2,520 帧（来自 3 个视频）
- **格式**: JPG 图片
- **状态**: ⚠️ **需要人工标注**

### 步骤 1: 准备标注

```bash
# 安装标注工具
pip install labelImg

# 启动标注
labelImg data/youku_frames_v2/frames/ data/classes.txt
```

**标注说明**:
- 每个图片需要标注学生行为边界框
- 类别选择（按 AIseeing 标准）:
  - 0: read (阅读)
  - 1: write (书写)
  - 2: lookup (抬头看)
  - 3: raise_hand (举手)
  - 4: turn_head (扭头)
  - 5: stand (站立)
  - 6: discuss (讨论)
  - 7: sleep (睡觉)
  - 8: phone (玩手机)
  - 9: head_down (低头)

### 步骤 2: 组织数据集

标注完成后，数据应组织为：

```
data/youku_train/
├── images/
│   ├── train/          # 80% 图片
│   └── val/            # 20% 图片
├── labels/
│   ├── train/          # 对应的 YOLO 标签
│   └── val/            # 对应的 YOLO 标签
└── classes.txt         # 类别名称
```

### 步骤 3: 创建 data.yaml

```bash
cat > data/youku_train/data.yaml << 'EOF'
train: ./data/youku_train/images/train
val: ./data/youku_train/images/val

nc: 10
names: ['read', 'write', 'lookup', 'raise_hand', 'turn_head', 
        'stand', 'discuss', 'sleep', 'phone', 'head_down']
EOF
```

### 步骤 4: 训练

```bash
python train.py \
    --data data/youku_train/data.yaml \
    --epochs 50 \
    --imgsz 640 \
    --batch 16 \
    --weights yolov8n.pt \
    --name youku_v1
```

---

## 方案 2: 使用 SAV 视频数据

### 数据状态
- **来源**: SAV 课堂动作视频数据集
- **数量**: 339 个视频片段
- **状态**: ⚠️ **需要提取帧 + 标注**

### 步骤 1: 提取帧

```bash
# 从 SAV 视频中提取帧
python tools/extract_video_frames.py \
    --video-dir data/sav/videos \
    --output data/sav_frames \
    --interval 1.0 \
    --delete-after false
```

### 步骤 2-4: 同方案 1

标注 → 组织数据 → 训练

---

## 方案 3: 下载 SCB-dataset3（推荐，如果有百度网盘）

### 下载链接

- **链接**: https://pan.baidu.com/s/1keysWqSPnVCftQqDogKb4w?pwd=SCB5
- **提取码**: **SCB5**
- **规模**: 5,686 张图片 + 45,578 标注

### 步骤 1: 下载并解压

1. 访问百度网盘链接
2. 输入提取码: SCB5
3. 下载所有文件到本地
4. 解压到 `data/scb_download/`

### 步骤 2: 转换格式

```bash
python tools/convert_scbehavior.py \
    --src data/scb_download/annotations.json \
    --image-root data/scb_download/images \
    --out-root data/scbehavior \
    --format yolo
```

### 步骤 3: 训练

```bash
python train.py \
    --data data/scbehavior/data.yaml \
    --epochs 100 \
    --imgsz 640 \
    --batch 16 \
    --name scb_v1
```

---

## 方案 4: 合成数据训练（测试用）

项目包含合成数据生成器，用于测试训练流程：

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

## 快速开始脚本

```bash
#!/bin/bash
# train_with_youku.sh - 使用优酷帧训练

cd /root/AIseeing

echo "=== 步骤 1: 检查数据 ==="
FRAME_COUNT=$(ls data/youku_frames_v2/frames/*.jpg 2>/dev/null | wc -l)
echo "找到 $FRAME_COUNT 帧"

if [ $FRAME_COUNT -eq 0 ]; then
    echo "错误: 没有找到帧图片"
    echo "请先运行: python tools/stream_process_videos_v2.py --links /root/video_link.txt"
    exit 1
fi

echo ""
echo "=== 步骤 2: 准备数据集 ==="
echo "请使用 LabelImg 标注数据:"
echo "  labelImg data/youku_frames_v2/frames/ data/classes.txt"
echo ""
read -p "标注完成后按回车继续..."

echo ""
echo "=== 步骤 3: 划分训练/验证集 ==="
python tools/split_dataset.py \
    --input data/youku_frames_v2/frames \
    --output data/youku_train \
    --train-ratio 0.8

echo ""
echo "=== 步骤 4: 训练模型 ==="
python train.py \
    --data data/youku_train/data.yaml \
    --epochs 50 \
    --imgsz 640 \
    --batch 16 \
    --name youku_v1

echo ""
echo "=== 完成 ==="
echo "模型保存在: runs/train/youku_v1/weights/best.pt"
```

---

## 训练参数建议

| 场景 | epochs | imgsz | batch | 建议 |
|:---|:---:|:---:|:---:|:---|
| 快速测试 | 10 | 640 | 16 | 验证流程 |
| 小规模 (<1000张) | 50 | 640 | 16 | 基础训练 |
| 中规模 (1000-5000张) | 100 | 640 | 16 | 标准训练 |
| 大规模 (>5000张) | 150+ | 640 | 32 | 充分训练 |

---

## 数据增强建议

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

## 当前推荐

由于 SCB-dataset 需要百度网盘下载，**推荐方案**:

1. **短期**: 使用已有的 `youku_frames_v2/` (2,520帧) 进行标注和训练
2. **中期**: 继续处理更多优酷视频（758个链接）获取更多数据
3. **长期**: 下载 SCB-dataset3 结合使用

**下一步**: 
- 标注 youku_frames_v2/ 中的帧
- 或继续处理更多优酷视频
