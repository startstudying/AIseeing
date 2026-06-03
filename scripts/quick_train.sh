#!/bin/bash
# 快速训练脚本 - 使用 youku_frames_v2 数据

set -e

cd /root/AIseeing

echo "=============================================="
echo "  AIseeing 快速训练"
echo "=============================================="
echo ""

# 检查数据
FRAME_DIR="data/youku_frames_v2/frames"
FRAME_COUNT=$(find $FRAME_DIR -name "*.jpg" 2>/dev/null | wc -l)

echo "数据状态:"
echo "  帧目录: $FRAME_DIR"
echo "  帧数量: $FRAME_COUNT"
echo ""

if [ $FRAME_COUNT -eq 0 ]; then
    echo "错误: 没有找到帧图片"
    echo ""
    echo "请先提取优酷视频帧:"
    echo "  python tools/stream_process_videos_v2.py \\"
    echo "      --links /root/video_link.txt \\"
    echo "      --output data/youku_frames \\"
    echo "      --limit 10"
    exit 1
fi

# 收集所有帧到一个目录（方便标注）
echo "步骤 1: 收集帧到统一目录..."
COLLECT_DIR="data/youku_frames_all"
mkdir -p $COLLECT_DIR

# 复制所有jpg文件（展平目录结构）
find $FRAME_DIR -name "*.jpg" -exec cp {} $COLLECT_DIR/ \;

COLLECT_COUNT=$(ls $COLLECT_DIR/*.jpg 2>/dev/null | wc -l)
echo "已收集: $COLLECT_COUNT 帧到 $COLLECT_DIR/"

# 检查标注
echo ""
echo "步骤 2: 检查标注..."
LABEL_COUNT=$(ls $COLLECT_DIR/*.txt 2>/dev/null | wc -l)
echo "  标签文件: $LABEL_COUNT"

if [ $LABEL_COUNT -eq 0 ]; then
    echo ""
    echo "⚠️  没有找到标注文件！"
    echo ""
    echo "你需要先标注数据:"
    echo "  1. 安装标注工具: pip install labelImg"
    echo "  2. 启动标注: labelImg $COLLECT_DIR data/classes.txt"
    echo ""
    echo "标注完成后重新运行此脚本"
    exit 1
fi

# 划分数据集
echo ""
echo "步骤 3: 划分训练/验证集..."
python tools/split_dataset.py \
    --input $COLLECT_DIR \
    --output data/youku_train \
    --train-ratio 0.8

# 检查 data.yaml
if [ ! -f "data/youku_train/data.yaml" ]; then
    echo "错误: 未生成 data.yaml"
    exit 1
fi

# 开始训练
echo ""
echo "步骤 4: 开始训练..."
echo ""

python train.py \
    --data data/youku_train/data.yaml \
    --epochs 50 \
    --imgsz 640 \
    --batch 16 \
    --weights yolov8n.pt \
    --name youku_v1 \
    --device 0

echo ""
echo "=============================================="
echo "  训练完成!"
echo "=============================================="
echo ""
echo "模型权重: runs/train/youku_v1/weights/"
echo "  - best.pt (最佳模型)"
echo "  - last.pt (最新模型)"
echo ""
echo "测试模型:"
echo "  python infer.py \\"
echo "      --source data/youku_train/images/val \\"
echo "      --weights runs/train/youku_v1/weights/best.pt \\"
echo "      --save-json"
