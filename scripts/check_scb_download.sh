#!/bin/bash
# 检查 SCB-Dataset3 下载状态

cd /root/AIseeing

echo "=============================================="
echo "  SCB-Dataset3 下载检查"
echo "=============================================="
echo ""

# 检查目录
SCB_DIR="data/scb_v3"
YOLO_DIR="data/scb_yolo"

echo "检查目录: $SCB_DIR"

if [ ! -d "$SCB_DIR" ]; then
    echo "❌ 目录不存在"
    echo ""
    echo "请先下载 SCB-Dataset3:"
    echo "  链接: https://pan.baidu.com/s/1keysWqSPnVCftQqDogKb4w"
    echo "  提取码: SCB5"
    echo ""
    echo "下载后解压到: $SCB_DIR/"
    exit 1
fi

# 检查图片
echo ""
echo "检查图片文件..."
IMAGE_COUNT=$(find $SCB_DIR -name "*.jpg" -o -name "*.png" 2>/dev/null | wc -l)
echo "  找到图片: $IMAGE_COUNT 张"

if [ $IMAGE_COUNT -eq 0 ]; then
    echo "❌ 没有找到图片"
    echo "请检查解压后的目录结构"
    exit 1
fi

if [ $IMAGE_COUNT -lt 5000 ]; then
    echo "⚠️  图片数量不足 (期望: 5686, 实际: $IMAGE_COUNT)"
    echo "可能只下载了部分数据"
fi

# 检查标注文件
echo ""
echo "检查标注文件..."
if [ -f "$SCB_DIR/annotations/instances_train.json" ]; then
    echo "✅ 训练集标注: instances_train.json"
else
    echo "❌ 缺少训练集标注文件"
fi

if [ -f "$SCB_DIR/annotations/instances_val.json" ]; then
    echo "✅ 验证集标注: instances_val.json"
else
    echo "⚠️  缺少验证集标注文件"
fi

# 显示目录结构
echo ""
echo "目录结构:"
tree -L 2 $SCB_DIR 2>/dev/null || find $SCB_DIR -maxdepth 2 -type d

# 检查是否已转换YOLO格式
echo ""
echo "检查 YOLO 格式..."
if [ -d "$YOLO_DIR/images/train" ]; then
    YOLO_TRAIN=$(ls $YOLO_DIR/images/train/*.jpg 2>/dev/null | wc -l)
    echo "✅ YOLO 训练集: $YOLO_TRAIN 张"
else
    echo "❌ 尚未转换为 YOLO 格式"
    echo ""
    echo "运行转换命令:"
    echo "  python tools/convert_scbehavior.py \\"
    echo "      --src data/scb_v3/annotations/instances_train.json \\"
    echo "      --image-root data/scb_v3/images/train \\"
    echo "      --out-root data/scb_yolo \\"
    echo "      --format yolo"
fi

# 总结
echo ""
echo "=============================================="
echo "  检查结果"
echo "=============================================="

if [ $IMAGE_COUNT -ge 5000 ] && [ -f "$SCB_DIR/annotations/instances_train.json" ]; then
    echo "✅ 数据完整，可以进行训练！"
    echo ""
    echo "下一步:"
    echo "  1. 转换格式: ./scripts/convert_scb.sh"
    echo "  2. 开始训练: ./scripts/train_scb.sh"
else
    echo "⚠️  数据不完整，请检查下载"
fi
