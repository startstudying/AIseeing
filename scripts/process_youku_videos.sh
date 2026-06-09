#!/bin/bash
# 优酷视频流式处理快速启动脚本
# 用于处理 758 个优酷视频链接，自动管理存储空间

set -e

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}==============================================${NC}"
echo -e "${GREEN}  AIseeing 优酷视频流式处理工具${NC}"
echo -e "${GREEN}==============================================${NC}"
echo ""

# 检查参数
LINKS_FILE="${1:-/root/video_link.txt}"
OUTPUT_DIR="${2:-data/youku_frames}"
LIMIT="${3:-}"

if [ ! -f "$LINKS_FILE" ]; then
    echo -e "${RED}错误: 链接文件不存在: $LINKS_FILE${NC}"
    echo "使用方法: $0 [链接文件] [输出目录] [限制数量]"
    echo "  示例: $0 /root/video_link.txt data/frames 10"
    exit 1
fi

# 统计链接数量
TOTAL_LINKS=$(wc -l < "$LINKS_FILE")
echo -e "${YELLOW}视频链接文件:${NC} $LINKS_FILE"
echo -e "${YELLOW}总链接数量:${NC} $TOTAL_LINKS"
echo -e "${YELLOW}输出目录:${NC} $OUTPUT_DIR"
if [ -n "$LIMIT" ]; then
    echo -e "${YELLOW}处理限制:${NC} $LIMIT 个"
fi
echo ""

# 检查 Python
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}错误: 未找到 python3${NC}"
    exit 1
fi

# 检查并安装依赖
echo -e "${GREEN}[1/3] 检查依赖...${NC}"
pip install -q you-get opencv-python tqdm 2>/dev/null || true

# 检查下载工具
if command -v you-get &> /dev/null; then
    echo -e "${GREEN}✓ you-get 已安装${NC}"
else
    echo -e "${YELLOW}⚠ you-get 未安装，尝试安装...${NC}"
    pip install you-get
fi

echo ""
echo -e "${GREEN}[2/3] 开始流式处理...${NC}"
echo -e "${YELLOW}提示: 处理完一个视频后会立即删除，节省存储空间${NC}"
echo ""

# 构建命令
CMD="python3 tools/stream_process_videos.py \
    --links \"$LINKS_FILE\" \
    --output \"$OUTPUT_DIR\" \
    --interval 2.0"

if [ -n "$LIMIT" ]; then
    CMD="$CMD --limit $LIMIT"
fi

# 执行处理
eval $CMD

echo ""
echo -e "${GREEN}[3/3] 处理完成!${NC}"
echo ""
echo -e "${GREEN}==============================================${NC}"
echo -e "${GREEN}  下一步: 标注${NC}"
echo -e "${GREEN}==============================================${NC}"
echo ""
echo "提取的帧保存在: $OUTPUT_DIR/frames/"
echo ""
echo "请使用 LabelImg 进行标注:"
echo "  pip install labelImg"
echo "  labelImg $OUTPUT_DIR/frames/ data/classes.txt"
echo ""
echo "标注完成后运行训练:"
echo "  python train.py --data dataset.yaml --epochs 50"
