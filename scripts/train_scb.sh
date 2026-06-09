#!/bin/bash
# SCB-Dataset3 训练脚本

set -e

cd /root/AIseeing

echo "=============================================="
echo "  SCB-Dataset3 模型训练"
echo "=============================================="
echo ""

# 检查数据
if [ ! -f "data/scb_all/data.yaml" ]; then
    echo "❌ 错误: data/scb_all/data.yaml 不存在"
    echo "请先运行: ./scripts/convert_scb.sh"
    exit 1
fi

# 统计训练数据
TRAIN_COUNT=$(ls data/scb_all/images/train/ 2>/dev/null | wc -l)
VAL_COUNT=$(ls data/scb_all/images/val/ 2>/dev/null | wc -l)

echo "训练数据:"
echo "  训练集: $TRAIN_COUNT 张"
echo "  验证集: $VAL_COUNT 张"
echo ""

# 选择模型大小
if [ $TRAIN_COUNT -lt 1000 ]; then
    WEIGHTS="yolov8n.pt"
    EPOCHS=50
    echo "使用轻量级模型 (yolov8n) - 小数据集"
elif [ $TRAIN_COUNT -lt 5000 ]; then
    WEIGHTS="yolov8s.pt"
    EPOCHS=100
    echo "使用小型模型 (yolov8s) - 中等数据集"
else
    WEIGHTS="yolov8m.pt"
    EPOCHS=150
    echo "使用中型模型 (yolov8m) - 大数据集"
fi

echo ""
echo "=== 开始训练 ==="
echo "模型: $WEIGHTS"
echo "轮数: $EPOCHS"
echo ""

python train.py \
    --data data/scb_all/data.yaml \
    --epochs $EPOCHS \
    --imgsz 640 \
    --batch 16 \
    --weights $WEIGHTS \
    --name scb_v1 \
    --device 0

echo ""
echo "=============================================="
echo "  训练完成!"
echo "=============================================="
echo ""
echo "模型权重: runs/train/scb_v1/weights/"
echo "  - best.pt (最佳模型)"
echo "  - last.pt (最新模型)"
echo ""
echo "测试模型:"
echo "  python infer.py \\"
echo "      --source data/scb_all/images/val \\"
echo "      --weights runs/train/scb_v1/weights/best.pt \\"
echo "      --save-json"
