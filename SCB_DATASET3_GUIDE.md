# SCB-Dataset3 下载与使用指南

## 数据集概览

| 属性 | 详情 |
|:---|:---|
| **全称** | Student Classroom Behavior Dataset 3 |
| **机构** | 成都东软学院 |
| **规模** | 5,686 张图片，45,578 个标注 |
| **类别** | 10 种课堂行为 |
| **格式** | COCO JSON |
| **下载** | 百度网盘 |

---

## 下载信息

### 百度网盘链接

- **链接**: https://pan.baidu.com/s/1keysWqSPnVCftQqDogKb4w
- **提取码**: `SCB5`
- **备用链接**: https://pan.baidu.com/s/14L87G1ACF--vG7sNjKB77w
- **备用提取码**: `qg8k`

### 数据类别

| ID | 原始标签 | AIseeing映射 | 说明 |
|:---:|:---|:---|:---|
| 0 | hand-raising | raise_hand | 举手 |
| 1 | reading | read | 阅读 |
| 2 | writing | write | 书写 |
| 3 | using phone | phone | 玩手机 |
| 4 | sleeping | sleep | 睡觉 |
| 5 | listening | lookup | 听讲/抬头看 |
| 6 | looking down | head_down | 低头 |
| 7 | standing | stand | 站立 |
| 8 | turning head | turn_head | 扭头 |
| 9 | talking | discuss | 讨论/说话 |

---

## 下载步骤

### 步骤 1: 访问网盘

1. 打开浏览器访问: https://pan.baidu.com/s/1keysWqSPnVCftQqDogKb4w
2. 输入提取码: **SCB5**
3. 点击"提取文件"

### 步骤 2: 下载文件

网盘中应包含以下文件：
```
SCB-Dataset3/
├── images/                 # 图片目录
│   ├── train/             # 训练集图片
│   ├── val/               # 验证集图片
│   └── test/              # 测试集图片
├── annotations/           # 标注文件
│   ├── instances_train.json
│   ├── instances_val.json
│   └── instances_test.json
└── README.md
```

### 步骤 3: 解压到项目目录

```bash
# 在项目根目录执行
mkdir -p data/scb_v3
cd data/scb_v3

# 解压下载的文件
unzip /path/to/SCB-Dataset3.zip

# 或使用 tar
tar -xzf /path/to/SCB-Dataset3.tar.gz
```

---

## 格式转换

### 转换为 YOLO 格式

```bash
cd /root/AIseeing

# 转换训练集
python tools/convert_scbehavior.py \
    --src data/scb_v3/annotations/instances_train.json \
    --image-root data/scb_v3/images/train \
    --out-root data/scb_yolo \
    --train-ratio 1.0 \
    --format yolo

# 转换验证集
python tools/convert_scbehavior.py \
    --src data/scb_v3/annotations/instances_val.json \
    --image-root data/scb_v3/images/val \
    --out-root data/scb_yolo_val \
    --train-ratio 1.0 \
    --format yolo
```

### 合并训练集和验证集

```bash
# 创建统一的数据集目录
mkdir -p data/scb_all/images/train data/scb_all/images/val
mkdir -p data/scb_all/labels/train data/scb_all/labels/val

# 复制训练集
cp data/scb_yolo/images/train/* data/scb_all/images/train/
cp data/scb_yolo/labels/train/* data/scb_all/labels/train/

# 复制验证集
cp data/scb_yolo_val/images/train/* data/scb_all/images/val/
cp data/scb_yolo_val/labels/train/* data/scb_all/labels/val/

# 创建 data.yaml
cat > data/scb_all/data.yaml << 'EOF'
train: ./data/scb_all/images/train
val: ./data/scb_all/images/val

nc: 10
names: ['raise_hand', 'read', 'write', 'phone', 'sleep', 
        'lookup', 'head_down', 'stand', 'turn_head', 'discuss']
EOF
```

---

## 训练模型

### 基础训练

```bash
python train.py \
    --data data/scb_all/data.yaml \
    --epochs 100 \
    --imgsz 640 \
    --batch 16 \
    --weights yolov8n.pt \
    --name scb_v1
```

### 高级训练（推荐）

```bash
python train.py \
    --data data/scb_all/data.yaml \
    --epochs 150 \
    --imgsz 640 \
    --batch 16 \
    --weights yolov8s.pt \
    --name scb_v2 \
    --hsv_h 0.015 \
    --hsv_s 0.7 \
    --hsv_v 0.4 \
    --degrees 5.0 \
    --translate 0.1 \
    --scale 0.5 \
    --fliplr 0.5
```

---

## 验证结果

```bash
python infer.py \
    --source data/scb_all/images/val \
    --weights runs/train/scb_v1/weights/best.pt \
    --save-json
```

---

## 常见问题

### Q1: 百度网盘下载速度慢？

- 使用百度网盘客户端下载
- 或开通百度网盘会员
- 尝试备用链接

### Q2: 数据解压后缺少文件？

```bash
# 检查文件完整性
find data/scb_v3/images -name "*.jpg" | wc -l
# 应输出: 5686

# 检查标注文件
ls -lh data/scb_v3/annotations/
```

### Q3: 转换格式出错？

```bash
# 确保 Python 依赖已安装
pip install numpy pillow

# 检查标注文件格式
python -c "import json; json.load(open('data/scb_v3/annotations/instances_train.json'))"
```

---

## 引用

如果使用 SCB-Dataset3，请引用：

```bibtex
@article{yang2023scb,
  title={SCB-dataset: A dataset for detecting student classroom behavior},
  author={Yang, Fan},
  journal={arXiv preprint arXiv:2304.02488},
  year={2023}
}
```

---

## 相关链接

- **GitHub**: https://github.com/Whiffe/SCB-dataset
- **论文**: https://arxiv.org/abs/2304.02488
- **知乎**: https://zhuanlan.zhihu.com/p/620440900

---

## 快速开始脚本

```bash
#!/bin/bash
# download_and_train_scb.sh

echo "=== SCB-Dataset3 下载与训练脚本 ==="
echo ""
echo "请手动完成以下步骤:"
echo ""
echo "1. 访问百度网盘: https://pan.baidu.com/s/1keysWqSPnVCftQqDogKb4w"
echo "2. 输入提取码: SCB5"
echo "3. 下载 SCB-Dataset3 到本地"
echo "4. 解压到 data/scb_v3/"
echo ""
read -p "完成后按回车继续..."

cd /root/AIseeing

echo ""
echo "=== 转换格式 ==="
python tools/convert_scbehavior.py \
    --src data/scb_v3/annotations/instances_train.json \
    --image-root data/scb_v3/images/train \
    --out-root data/scb_train \
    --train-ratio 1.0 \
    --format yolo

echo ""
echo "=== 开始训练 ==="
python train.py \
    --data data/scb_train/data.yaml \
    --epochs 100 \
    --imgsz 640 \
    --batch 16 \
    --name scb_v1

echo ""
echo "=== 完成 ==="
echo "模型保存在: runs/train/scb_v1/weights/best.pt"
```

---

**注意**: 由于百度网盘需要手动下载，请按照上述步骤操作。下载完成后即可进行自动格式转换和训练！
