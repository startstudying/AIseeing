# 课堂行为识别 — 快速上手指南

基于 **SCBehavior** 数据集，使用 YOLOv8 完成课堂行为检测，
并通过规则映射输出专注状态（focused / neutral / distracted / warning）。

> 适合第一次运行的同学，按顺序执行即可。

---

## 目录

1. [环境安装](#1-环境安装)
2. [数据准备](#2-数据准备)
3. [训练模型](#3-训练模型)
4. [推理检测](#4-推理检测)
5. [专注状态映射](#5-专注状态映射)
6. [启动 API 服务（可选）](#6-启动-api-服务可选)
7. [一键快速验证](#7-一键快速验证)
8. [目录结构说明](#8-目录结构说明)
9. [常见问题](#9-常见问题)

---

## 1. 环境安装

> 推荐 Python 3.9 ~ 3.11，建议使用虚拟环境。

```bash
# 创建并激活虚拟环境
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

# 安装所有依赖
pip install -r requirements.txt
```

---

## 2. 数据准备

### 2-A 初始化目录结构

```bash
python tools/init_datasets.py --dataset all
```

执行后会在 `data/` 下创建 SCBehavior 等子目录及清单文件。

### 2-B 下载数据集

```bash
# 只下载 SCBehavior
python tools/download_datasets.py --dataset scbehavior

# 下载全部数据集
python tools/download_datasets.py --dataset all

# 仅预览，不实际下载
python tools/download_datasets.py --dataset all --dry-run
```

### 2-C 转换为 YOLO 训练格式

SCBehavior 原始标注需要转成 YOLO 格式（每张图对应一个 `.txt` 标注文件）：

```bash
python tools/convert_scbehavior.py \
  --src        data/scbehavior/annotations/raw_annotations.json \
  --image-root data/scbehavior/images \
  --out-root   data/scbehavior \
  --ontology   data/action_ontology.json
```

转换后目录结构：

```
data/scbehavior/
  images/
    train/    <- 训练图片
    val/      <- 验证图片
  labels/
    train/    <- YOLO 格式 .txt 标注
    val/
```

### 2-D 校验数据（推荐）

```bash
# 快速校验关键文件
python tools/validate_data.py

# 完整数据集结构校验
python tools/validate_datasets.py --dataset scbehavior
```

---

## 3. 训练模型

确保 `data/scbehavior/images/train/` 和 `data/scbehavior/labels/train/` 有数据后执行：

```bash
python train.py
```

**训练参数说明**（修改 `train.py` 顶部）：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `epochs` | 50 | 训练轮数，数据少可改为 20 |
| `batch` | 16 | 批大小，显存不足改为 8 或 4 |
| `device` | 0 | GPU 编号；无 GPU 改为 `'cpu'` |
| `imgsz` | 640 | 输入分辨率 |

训练结果保存在：

```
runs/detect/scbehavior_yolov8/
  weights/
    best.pt     <- 最佳模型（推理用这个）
    last.pt     <- 最后一轮
  results.csv   <- 训练曲线数据
```

---

## 4. 推理检测

### 对单张图片推理

```bash
python infer.py --source test.jpg
```

### 对文件夹批量推理

```bash
python infer.py --source data/scbehavior/images/val
```

### 推理并保存 JSON 结果（供下一步使用）

```bash
python infer.py \
  --source   data/scbehavior/images/val \
  --weights  runs/detect/scbehavior_yolov8/weights/best.pt \
  --conf     0.25 \
  --save-json
```

**输出文件：**

```
output/infer/results/
  *.jpg              <- 带检测框的可视化图片
  detections.json    <- 每张图的检测结果（类别、置信度、bbox）
```

**JSON 格式示例：**

```json
[
  {
    "image": "data/scbehavior/images/val/img001.jpg",
    "detections": [
      {"class_id": 0, "class_name": "read", "confidence": 0.87, "bbox": [120, 45, 310, 280]}
    ]
  }
]
```

---

## 5. 专注状态映射

基于检测结果，按以下规则映射专注状态：

| 行为类别 | 专注状态 |
|----------|----------|
| read、write、raise_hand、discuss | **focused**（专注）|
| lookup | **neutral**（中性）|
| turn_head | **distracted**（分心）|
| stand | **warning**（警告）|

### 运行映射脚本

```bash
# 基础映射，输出文字结果
python attention_rules.py --json output/infer/results/detections.json

# 同时生成柱状图可视化
python attention_rules.py \
  --json output/infer/results/detections.json \
  --plot
```

**输出文件：**

```
output/attention/
  attention_results.json          <- 每张图的专注状态分析
  attention_distribution.png      <- 状态分布柱状图（--plot 时生成）
```

**控制台输出示例：**

```
===== 专注状态分析结果 =====

图片: img001.jpg
  状态汇总: {'focused': 2, 'distracted': 1}
  - 行为=read         -> 状态=focused     置信度=0.87
  - 行为=write        -> 状态=focused     置信度=0.82
  - 行为=turn_head    -> 状态=distracted  置信度=0.76
```

---

## 6. 启动 API 服务（可选）

项目内置 FastAPI 服务，支持代理状态推理、批量推理和时序聚合分析。

```bash
# 启动服务（默认端口 8000）
make api
# 或者
python -m uvicorn api.app:app --reload
```

### 接口列表

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/health` | 健康检查 |
| POST | `/infer` | 单条行为序列推理 |
| POST | `/infer/batch` | 批量推理 |
| POST | `/aggregate/timeline` | 时序窗口聚合 |
| GET | `/rules` | 查看当前规则摘要 |

### 快速测试

```bash
# 健康检查
curl http://127.0.0.1:8000/health

# 单条推理
curl -X POST http://127.0.0.1:8000/infer \
  -H "Content-Type: application/json" \
  --data @examples/infer_single.json

# 批量推理
curl -X POST http://127.0.0.1:8000/infer/batch \
  -H "Content-Type: application/json" \
  --data @examples/infer_batch.json

# 时间轴聚合
curl -X POST http://127.0.0.1:8000/aggregate/timeline \
  -H "Content-Type: application/json" \
  --data @examples/timeline.json

# 查看规则摘要
curl http://127.0.0.1:8000/rules
```

---

## 7. 一键快速验证

不训练模型，只验证脚本和数据是否可用：

```bash
# 运行全部测试
make test

# 校验数据与示例文件
make validate-data
```

---

## 8. 目录结构说明

```
d:\AI seeing\
  train.py              <- YOLOv8 行为检测训练入口
  train_detection.py    <- YOLOv8 检测训练（语义化别名）
  train_action.py       <- 时序行为识别训练入口（VideoMAE / r2plus1d）
  infer.py              <- 推理脚本（图片/文件夹）
  attention_rules.py    <- 行为 -> 专注状态 映射
  dataset.yaml          <- YOLO 数据集配置
  requirements.txt      <- 项目依赖
  README_run.md         <- 本文件
  Makefile              <- 常用命令快捷方式
  api/
    app.py              <- FastAPI 推理服务
  configs/
    det_scbehavior.py   <- SCBehavior 检测配置
  data/
    scbehavior/
      images/train|val/ <- 训练/验证图片
      labels/train|val/ <- YOLO 格式标注
  models/
    proxy_head.py       <- 规则式代理状态头
  rules/
    proxy_rules.yaml    <- 状态映射规则
  tools/
    convert_scbehavior.py  <- 标注格式转换
    download_datasets.py   <- 数据集下载
    init_datasets.py       <- 目录初始化
    validate_datasets.py   <- 数据校验
  output/
    infer/results/      <- 推理输出图片和 JSON
    attention/          <- 专注状态分析结果
  runs/
    detect/             <- YOLOv8 训练结果
```

---

## 9. 常见问题

**Q: 训练时提示 CUDA out of memory？**  
A: 在 `train.py` 中将 `batch=16` 改为 `batch=8` 或 `batch=4`，或将 `imgsz=640` 改为 `imgsz=416`。

**Q: 没有 GPU，能用 CPU 训练吗？**  
A: 可以，在 `train.py` 中将 `device=0` 改为 `device='cpu'`，速度会较慢，建议先用小数据集验证流程。

**Q: `infer.py` 找不到模型权重？**  
A: 确认已完成训练，权重路径默认为 `runs/detect/scbehavior_yolov8/weights/best.pt`。  
也可通过 `--weights` 参数手动指定路径：
```bash
python infer.py --source test.jpg --weights path/to/your/best.pt
```

**Q: `attention_rules.py` 提示 JSON 文件不存在？**  
A: 需要先执行推理并加 `--save-json` 参数：
```bash
python infer.py --source data/scbehavior/images/val --save-json
```

**Q: 行为类别顺序和我的标注对不上？**  
A: 检查 `dataset.yaml` 中的 `names` 顺序是否与标注文件的 class id 一致，两者必须完全对应。

**Q: 如何只跑流程验证，不训练？**  
A: 可以使用 YOLOv8 预训练权重直接推理（跳过训练步骤）：
```bash
# 用官方预训练权重做推理（行为类别会不对，但可验证脚本是否正常运行）
python infer.py --source data/scbehavior/images/val --weights yolov8n.pt
```

---

## 完整最小闭环命令汇总

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 初始化 + 下载数据
python tools/init_datasets.py --dataset scbehavior
python tools/download_datasets.py --dataset scbehavior

# 3. 转换标注格式
python tools/convert_scbehavior.py \
  --src data/scbehavior/annotations/raw_annotations.json \
  --image-root data/scbehavior/images \
  --out-root data/scbehavior \
  --ontology data/action_ontology.json

# 4. 训练
python train.py

# 5. 推理（保存 JSON）
python infer.py \
  --source data/scbehavior/images/val \
  --save-json

# 6. 专注状态映射 + 可视化图
python attention_rules.py \
  --json output/infer/results/detections.json \
  --plot

# 查看结果
# output/infer/results/     <- 带检测框的图片
# output/attention/         <- 状态分析 JSON + 分布柱状图
```
