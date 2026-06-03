# AIseeing 模型训练指南

## 一、训练数据需求分析

### 1.1 支持的标签（10类行为）

| 标签 | 中文 | 说明 | 训练优先级 |
|:---|:---|:---|:---:|
| `read` | 阅读 | 看书、看屏幕 | ⭐⭐⭐ |
| `write` | 书写 | 写字、记笔记 | ⭐⭐⭐ |
| `lookup` | 抬头看 | 抬头看前方 | ⭐⭐⭐ |
| `raise_hand` | 举手 | 主动举手 | ⭐⭐ |
| `turn_head` | 扭头 | 转头看别处 | ⭐⭐⭐ |
| `stand` | 站立 | 起立、离座 | ⭐⭐ |
| `discuss` | 讨论 | 与同学交流 | ⭐⭐ |
| `sleep` | 睡觉 | 闭眼、趴桌 | ⭐⭐ |
| `phone` | 玩手机 | 使用手机 | ⭐⭐⭐ |
| `head_down` | 低头 | 低头看桌面 | ⭐⭐ |

### 1.2 数据格式要求

YOLO 格式目录结构：
```
data/scbehavior/SCBehavior_YOLO/
├── images/
│   ├── train/          # 训练集图片
│   └── val/            # 验证集图片
├── labels/
│   ├── train/          # 训练集标注 (.txt)
│   └── val/            # 验证集标注 (.txt)
└── classes.txt         # 类别名称
```

YOLO 标注格式（每行一个框）：
```
<class_id> <x_center> <y_center> <width> <height>
```

## 二、公开数据集获取

### 2.1 推荐数据集

| 数据集 | 图片数 | 标签格式 | 下载链接 |
|:---|:---:|:---:|:---|
| **SCB-Dataset3** | 5,686 | COCO/JSON | [GitHub](https://github.com/Whiffe/SCB-dataset) |
| **EduAction** | 4,065 | YOLO | [CSDN](https://download.csdn.net) |
| **课堂行为检测** | 5,622 | VOC+YOLO | [腾讯云](https://cloud.tencent.com) |

### 2.2 SCB-Dataset3 下载

```bash
# 方法1：GitHub（推荐）
git clone --depth 1 https://github.com/Whiffe/SCB-dataset.git data/scb_download

# 方法2：百度网盘（国内更快）
# 链接: https://pan.baidu.com/s/1xxxx 提取码: xxxx
```

### 2.3 数据集转换

```bash
# 将 SCB-Dataset3 转换为 YOLO 格式
python tools/convert_scbehavior.py \
    --src data/scb_download/annotations.json \
    --image-root data/scb_download/images \
    --out-root data/scbehavior \
    --format yolo
```

## 三、优酷视频处理流程

### 3.1 安装下载工具

```bash
# 安装 you-get（支持优酷）
pip install you-get

# 或使用 yt-dlp
pip install yt-dlp

# 验证安装
you-get --version
yt-dlp --version
```

### 3.2 快速开始（推荐）

使用**流式处理脚本**，自动实现"下载→提取→删除"循环：

```bash
# 处理全部 758 个视频（自动删除视频节省存储）
python tools/stream_process_videos.py \
    --links /root/video_link.txt \
    --output data/youku_frames \
    --interval 2.0

# 只处理前 10 个视频（测试用）
python tools/stream_process_videos.py \
    --links /root/video_link.txt \
    --output data/youku_frames \
    --limit 10
```

### 3.3 分步操作（高级）

#### 方法1：批量下载后处理

```bash
# 1. 创建下载目录
mkdir -p data/youku_videos

# 2. 批量下载所有视频
python tools/download_youku_videos.py \
    --file /root/video_link.txt \
    --output data/youku_videos

# 3. 提取帧（删除原视频）
python tools/extract_video_frames.py \
    --video-dir data/youku_videos \
    --output data/extracted_frames \
    --interval 2.0 \
    --delete-after
```

#### 方法2：全自动训练流水线

```bash
# 自动下载→提取→积累数据→触发训练提示
python tools/auto_training_pipeline.py \
    --file /root/video_link.txt \
    --output data/training_data \
    --interval 2.0 \
    --train-interval 500 \
    --max-videos 100
```

### 3.4 下载单个视频

```bash
# 使用 you-get
python tools/download_youku_videos.py \
    --url "https://v.youku.com/v_show/id_Xxxxxx.html" \
    --output data/youku_videos

# 或使用 yt-dlp
python tools/download_youku_videos.py \
    --url "https://v.youku.com/v_show/id_Xxxxxx.html" \
    --output data/youku_videos \
    --downloader yt-dlp
```

### 3.5 人工标注

使用 [LabelImg](https://github.com/tzutalin/labelImg) 或 [CVAT](https://cvat.org/) 进行标注：

```bash
# 安装 LabelImg
pip install labelImg

# 启动标注（标注提取的帧）
labelImg data/youku_frames/frames data/classes.txt
```

标注完成后，将 `.txt` 标签文件放入 `data/youku_frames/labels/` 目录。

## 四、训练流程

### 4.1 准备数据集

```bash
# 1. 初始化数据集目录
python tools/init_datasets.py --dataset scbehavior

# 2. 验证数据
python tools/validate_datasets.py
```

### 4.2 训练模型

```bash
# 基础训练（50轮）
python train.py \
    --data dataset.yaml \
    --epochs 50 \
    --imgsz 640 \
    --batch 16 \
    --weights yolov8n.pt \
    --name classroom_v1

# 高级训练（带数据增强）
python train.py \
    --data dataset.yaml \
    --epochs 100 \
    --imgsz 640 \
    --batch 16 \
    --weights yolov8n.pt \
    --name classroom_v2 \
    --hsv_h 0.015 \
    --hsv_s 0.7 \
    --hsv_v 0.4 \
    --degrees 5.0 \
    --translate 0.1 \
    --scale 0.5 \
    --fliplr 0.5
```

### 4.3 评估模型

```bash
# 验证
python infer.py \
    --source data/scbehavior/images/val \
    --weights runs/train/classroom_v1/weights/best.pt \
    --save-json

# 查看指标
cat runs/infer/exp/results.json
```

## 五、存储管理（重要）

### 5.1 优酷视频处理策略

由于视频文件较大，**必须使用流式处理**来避免存储爆掉：

```bash
# 流式处理流程（推荐）
python tools/stream_process_videos.py \
    --links /root/video_link.txt \
    --output data/youku_frames
```

处理流程：
1. 下载1个视频（临时存储）
2. 提取关键帧（JPG图片）
3. **立即删除视频**（释放空间）
4. 处理下一个视频

### 5.2 存储估算

| 数据类型 | 单文件大小 | 758个文件总计 |
|:---|:---:|:---:|
| 原始视频 (1080p) | ~50 MB | **~38 GB** |
| 提取帧 (2秒间隔) | ~100 KB/帧 | ~1.9 GB |
| YOLO标注 | ~1 KB | ~1 MB |

**节省效果**：流式处理只需 **~2GB** 存储，而非 **38GB**。

### 5.3 脚本对比

| 脚本 | 适用场景 | 存储占用 | 速度 |
|:---|:---|:---:|:---:|
| `stream_process_videos.py` | 大量视频流式处理 | **极低** | 中等 |
| `download_youku_videos.py` | 先全部下载 | 高 | 快 |
| `auto_training_pipeline.py` | 完整流水线 | 中 | 慢 |

**推荐**：758个优酷视频使用 `stream_process_videos.py`

## 六、快速开始脚本

### 6.1 优酷视频流式处理（推荐）

```bash
#!/bin/bash
# 处理全部 758 个优酷视频

cd /root/AIseeing

# 安装依赖
pip install you-get opencv-python tqdm -q

# 流式处理（下载→提取→删除循环）
python tools/stream_process_videos.py \
    --links /root/video_link.txt \
    --output data/youku_frames \
    --interval 2.0

echo "帧提取完成！保存在 data/youku_frames/frames/"
echo "接下来需要人工标注后训练"
```

### 6.2 测试处理（10个视频）

```bash
#!/bin/bash
# 快速测试流程

cd /root/AIseeing

# 只处理前10个视频
python tools/stream_process_videos.py \
    --links /root/video_link.txt \
    --output data/youku_frames_test \
    --limit 10 \
    --interval 2.0

# 查看提取的帧
ls -lh data/youku_frames_test/frames/
```

### 6.3 完整训练流程

```bash
#!/bin/bash
# 从优酷视频到模型训练的完整流程

set -e

cd /root/AIseeing

echo "=== 步骤1: 提取帧 ==="
python tools/stream_process_videos.py \
    --links /root/video_link.txt \
    --output data/training_data \
    --interval 2.0

echo ""
echo "=== 步骤2: 标注提示 ==="
echo "请使用 LabelImg 标注提取的帧:"
echo "  labelImg data/training_data/frames/ data/classes.txt"
echo ""
echo "标注完成后，将 .txt 文件放入 data/training_data/labels/"
echo ""
read -p "按回车键继续（标注完成后）..."

echo ""
echo "=== 步骤3: 训练模型 ==="
python train.py \
    --data dataset.yaml \
    --epochs 50 \
    --imgsz 640 \
    --batch 16 \
    --name classroom_from_youku

echo ""
echo "=== 完成 ==="
echo "模型保存在: runs/train/classroom_from_youku/weights/best.pt"
```

## 七、常见问题

### Q1: 训练需要多少数据？
- 最少：每类 100 张图片
- 推荐：每类 500+ 张图片
- 理想：每类 1000+ 张图片

### Q2: 如何处理 758 个优酷视频而不爆存储？
使用流式处理脚本：
```bash
python tools/stream_process_videos.py --links /root/video_link.txt --output data/frames
```
- 只保留提取的帧（JPG，~100KB/帧）
- 视频下载后立即删除
- 处理完 758 个视频仅需 ~2GB 空间

### Q3: 优酷视频下载失败怎么办？
1. 检查网络连接
2. 更换下载工具：
   ```bash
   # 尝试 yt-dlp
   python tools/stream_process_videos.py --downloader yt-dlp ...
   
   # 或 you-get
   python tools/stream_process_videos.py --downloader you-get ...
   ```
3. 部分视频可能受版权保护，会跳过处理

### Q4: 提取的帧如何标注？
使用 LabelImg：
```bash
pip install labelImg
labelImg data/youku_frames/frames/ data/classes.txt
```
标注完成后，标签会自动保存在 `data/youku_frames/labels/` 目录。

### Q5: 如何提升模型精度？
1. 增加训练数据量
2. 使用数据增强
3. 调整学习率和批次大小
4. 使用更大的模型（yolov8s/m/l/x）

### Q6: 如何处理类别不平衡？
1. 使用 `class_weights` 参数
2. 使用过采样（复制少数类样本）
3. 使用 Focal Loss

## 八、联系支持

如有问题，请查看：
- 项目文档：`README.md`
- 交付文档：`DELIVERY.md`
- 运行指南：`README_run.md`
