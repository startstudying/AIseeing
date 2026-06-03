# 数据集下载指南

## 项目预留的数据集下载功能

项目已内置数据集下载器: `tools/download_datasets.py`

### 使用方法

```bash
# 查看所有可用数据集
python tools/download_datasets.py --dry-run

# 下载特定数据集
python tools/download_datasets.py --dataset scbehavior

# 下载所有数据集
python tools/download_datasets.py --dataset all
```

### 支持的数据集

| 数据集 | 类型 | 状态 | 说明 |
|:---|:---|:---:|:---|
| **SCB-dataset** | Git | ✅ 可用 | 从 GitHub 克隆 |
| **SCB-dataset3** | Manual | ⚠️ 需手动 | 需从百度网盘下载 |
| **SAV** | Manual | ⚠️ 未公开 | 暂无公开下载链接 |
| **EduAction** | Manual | ⚠️ 未公开 | 暂无公开下载链接 |
| **DAiSEE** | Manual | ⚠️ 需申请 | 需填写申请表 |

---

## 实际可用数据源

### 1. SCB-dataset (GitHub)

**已配置自动下载**:
```bash
python tools/download_datasets.py --dataset scbehavior
```

**包含内容**:
- 标注文件 (YOLO 格式)
- 训练/验证/测试集划分
- 类别: hand-raising, reading, writing

**限制**: GitHub 仓库仅包含标注，图片需从百度网盘下载

### 2. SCB-dataset3 (百度网盘)

**下载链接**:
- 链接: https://pan.baidu.com/s/1keysWqSPnVCftQqDogKb4w?pwd=SCB5
- 提取码: **SCB5**

**数据规模**:
- 5,686 张图片
- 45,578 个标注
- 10 个行为类别

**类别映射**:
| 原始标签 | AIseeing 标签 |
|:---|:---|
| hand-raising | raise_hand |
| reading | read |
| writing | write |
| ... | ... |

### 3. 优酷视频 (758个链接)

**文件位置**: `/root/video_link.txt`

**处理方式**:
```bash
# 流式处理（推荐，节省存储）
python tools/stream_process_videos_v2.py \
    --links /root/video_link.txt \
    --output data/youku_frames \
    --interval 2.0
```

**预估产出**:
- 758 个视频
- ~570,000 帧 (2秒间隔)
- ~60 GB 存储

---

## 数据集对比

| 数据源 | 图片数 | 标注 | 获取难度 | 质量 |
|:---|:---:|:---:|:---:|:---:|
| SCB-dataset (GitHub) | ❌ 无图片 | ✅ 有 | 低 | - |
| SCB-dataset3 (百度盘) | 5,686 | ✅ | 中 | ⭐⭐⭐⭐ |
| 优酷视频 | ~570,000 | ❌ 需标注 | 高 | ⭐⭐⭐ |

---

## 推荐策略

### 方案1: 快速开始（使用已有数据）

项目已包含合成数据用于测试:
```bash
python train.py --epochs 10 --name demo
```

### 方案2: 使用优酷视频（推荐）

1. 流式处理优酷视频提取帧
2. 使用 LabelImg 标注
3. 训练模型

```bash
# 1. 处理前 100 个视频测试
python tools/stream_process_videos_v2.py \
    --links /root/video_link.txt \
    --output data/youku_train \
    --limit 100

# 2. 标注
pip install labelImg
labelImg data/youku_train/frames/ data/classes.txt

# 3. 训练
python train.py --data dataset.yaml --epochs 50
```

### 方案3: 混合数据（最佳）

1. 下载 SCB-dataset3（如有百度网盘访问）
2. 转换格式到 YOLO
3. 结合优酷视频增加数据量

---

## 数据集格式转换

### SCB-dataset3 → YOLO

```bash
python tools/convert_scbehavior.py \
    --src data/scb_download/annotations.json \
    --image-root data/scb_download/images \
    --out-root data/scbehavior \
    --format yolo
```

---

## 手动下载步骤

### SCB-dataset3

1. 访问 https://pan.baidu.com/s/1keysWqSPnVCftQqDogKb4w?pwd=SCB5
2. 输入提取码: **SCB5**
3. 下载所有文件
4. 解压到 `data/scbehavior/`

### DAiSEE（需要申请）

1. 访问 https://iith.ac.in/~daisee/
2. 填写申请表
3. 等待邮件回复
4. 下载数据

---

## 数据验证

下载完成后验证数据集:

```bash
python tools/validate_datasets.py
```

---

## 当前状态

```bash
$ python tools/download_datasets.py --dry-run

[scbehavior] GitHub 仓库（仅标注，无图片）
[scbehavior_v3] 百度网盘（需手动下载）
[sav] 未找到公开链接
[eduaction] 未找到公开链接
[daisee] 需要申请
```

**结论**: 目前最可行的方案是 **使用优酷视频链接自行提取和标注**。
