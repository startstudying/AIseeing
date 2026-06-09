#!/bin/bash
# SCB-Dataset3 格式转换脚本

set -e

cd /root/AIseeing

echo "=============================================="
echo "  SCB-Dataset3 格式转换"
echo "=============================================="
echo ""

SCB_DIR="data/scb_v3"
OUT_DIR="data/scb_yolo"

# 检查数据是否存在
if [ ! -d "$SCB_DIR" ]; then
    echo "❌ 错误: $SCB_DIR 不存在"
    echo "请先下载 SCB-Dataset3"
    exit 1
fi

# 创建输出目录
mkdir -p $OUT_DIR

echo "=== 转换训练集 ==="
if [ -f "$SCB_DIR/annotations/instances_train.json" ]; then
    python tools/convert_scbehavior.py \
        --src $SCB_DIR/annotations/instances_train.json \
        --image-root $SCB_DIR/images/train \
        --out-root $OUT_DIR \
        --train-ratio 0.9 \
        --format yolo
else
    echo "⚠️  跳过: instances_train.json 不存在"
fi

echo ""
echo "=== 转换验证集 ==="
if [ -f "$SCB_DIR/annotations/instances_val.json" ]; then
    python tools/convert_scbehavior.py \
        --src $SCB_DIR/annotations/instances_val.json \
        --image-root $SCB_DIR/images/val \
        --out-root ${OUT_DIR}_val \
        --train-ratio 1.0 \
        --format yolo
else
    echo "⚠️  跳过: instances_val.json 不存在"
fi

echo ""
echo "=== 合并数据集 ==="
mkdir -p data/scb_all/images/train data/scb_all/images/val
mkdir -p data/scb_all/labels/train data/scb_all/labels/val

# 复制训练集
if [ -d "$OUT_DIR/images/train" ]; then
    cp $OUT_DIR/images/train/* data/scb_all/images/train/ 2>/dev/null || true
    cp $OUT_DIR/labels/train/* data/scb_all/labels/train/ 2>/dev/null || true
fi

# 复制验证集
if [ -d "${OUT_DIR}_val/images/train" ]; then
    cp ${OUT_DIR}_val/images/train/* data/scb_all/images/val/ 2>/dev/null || true
    cp ${OUT_DIR}_val/labels/train/* data/scb_all/labels/val/ 2>/dev/null || true
fi

# 创建 data.yaml
cat > data/scb_all/data.yaml << 'EOF'
train: ./data/scb_all/images/train
val: ./data/scb_all/images/val

nc: 10
names: ['raise_hand', 'read', 'write', 'phone', 'sleep', 
        'lookup', 'head_down', 'stand', 'turn_head', 'discuss']
EOF

# 统计
echo ""
echo "=== 转换完成 ==="
echo "训练集图片: $(ls data/scb_all/images/train/ 2>/dev/null | wc -l)"
echo "训练集标签: $(ls data/scb_all/labels/train/ 2>/dev/null | wc -l)"
echo "验证集图片: $(ls data/scb_all/images/val/ 2>/dev/null | wc -l)"
echo "验证集标签: $(ls data/scb_all/labels/val/ 2>/dev/null | wc -l)"
echo ""
echo "配置文件: data/scb_all/data.yaml"
