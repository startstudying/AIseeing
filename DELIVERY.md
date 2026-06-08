# 课堂行为识别与学习状态分析系统 — 交付文档

**项目代号**：AIseeing  
**交付版本**：MVP v1.0  
**交付日期**：2026-05-10  
**交付状态**：✅ 已完成  

---

## 一、项目概述

### 1.1 项目背景

传统课堂参与度评估依赖主观打分（如"专注度 1-10 分"），存在以下问题：
- **主观性强**：不同观察者标准不一致
- **不可解释**：无法说明"为什么给 6 分"
- **难以追溯**：无法还原判断依据

### 1.2 核心创新

本项目采用**"动作识别 → 状态映射"**的二阶段框架：

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  输入数据    │ ──→ │  行为识别    │ ──→ │  状态推断    │
│ (图片/视频)  │     │ (YOLO/人工)  │     │ (规则引擎)   │
└─────────────┘     └─────────────┘     └─────────────┘
                                              ↓
                                         ┌─────────────┐
                                         │  可解释报告  │
                                         │ (行为+依据)  │
                                         └─────────────┘
```

**关键差异化**：
- 不输出黑盒分数，而是输出**可观察行为 + 推断状态 + 判断依据**
- 例如："学生 A：疑似分心 —— 连续扭头 3 次（共 3.2 秒）+ 无书写/阅读行为"

### 1.3 适用场景

- 智慧教室：课堂行为自动分析
- 在线教育：学习状态监测
- 教学研究：课堂参与度量化分析
- 特殊教育：注意力障碍辅助评估

---

## 二、系统架构

### 2.1 两阶段架构

#### 第一阶段：行为识别（Behavior Detection）

| 行为标签 | 中文 | 说明 |
|:---|:---|:---|
| `read` | 阅读 | 看书、看屏幕、阅读材料 |
| `write` | 书写 | 写字、记笔记、做题 |
| `lookup` | 抬头看 | 抬头看前方（非黑板特定） |
| `raise_hand` | 举手 | 主动举手发言/提问 |
| `turn_head` | 扭头 | 转头看别处（左/右/后） |
| `stand` | 站立 | 起立、离开座位 |
| `discuss` | 讨论 | 与同学交流讨论 |
| `sleep` | 睡觉 | 闭眼、趴在桌上 |
| `phone` | 玩手机 | 使用手机/电子设备 |
| `head_down` | 低头 | 低头看桌面（非书写） |

#### 第二阶段：状态推断（State Inference）

| 状态标签 | 中文 | 含义 | 典型行为组合 |
|:---|:---|:---|:---|
| `active_engaged` | 高参与 | 主动学习状态 | 阅读+书写+举手+讨论 |
| `passive_engaged` | 正常参与 | 被动接收状态 | 抬头看+偶尔阅读 |
| `suspected_distracted` | 疑似分心 | 注意力分散 | 频繁扭头+玩手机 |
| `suspected_fatigued` | 疑似困倦 | 疲劳/困倦状态 | 睡觉+长时间低头+站立 |

### 2.2 技术栈

| 层级 | 技术 | 说明 |
|:---|:---|:---|
| 行为检测 | YOLOv8 (ultralytics) | 单帧行为目标检测 |
| 时序模型（预留） | VideoMAE / TSM / MMAction2 | 视频片段行为识别 |
| 状态引擎 | 规则评分式代理头 | 可解释的规则推理 |
| API 服务 | FastAPI + Pydantic | RESTful 接口 |
| 测试 | pytest | 单元测试 + 集成测试 |

---

## 三、交付清单

### 3.1 代码文件

#### 核心模块

| 文件路径 | 功能 | 状态 |
|:---|:---|:---|
| `models/proxy_head.py` | 规则式代理状态引擎 | ✅ 已交付 |
| `models/behavior_tracker.py` | 行为时序追踪器 | ✅ 已交付 |
| `pipeline/report_generator.py` | 可解释报告生成器 | ✅ 已交付 |
| `pipeline/image_to_report.py` | 端到端流水线 | ✅ 已交付 |
| `rules/proxy_rules.yaml` | 状态推断规则配置 | ✅ 已交付 |
| `utils/ontology.py` | 统一标签本体管理 | ✅ 已交付 |

#### 训练与推理

| 文件路径 | 功能 | 状态 |
|:---|:---|:---|
| `train.py` | YOLOv8 训练入口 | ✅ 已交付 |
| `train_detection.py` | YOLOv8 检测训练入口（语义化别名） | ✅ 已交付 |
| `train_action.py` | 时序行为识别训练入口（VideoMAE/r2plus1d） | ✅ 已交付 |
| `infer.py` | YOLOv8 推理入口 | ✅ 已交付 |
| `dataset.yaml` | YOLO 数据集配置 | ✅ 已交付 |

#### API 服务

| 文件路径 | 功能 | 状态 |
|:---|:---|:---|
| `api/app.py` | FastAPI 服务 | ✅ 已交付 |

#### 数据集工具

| 文件路径 | 功能 | 状态 |
|:---|:---|:---|
| `tools/convert_scbehavior.py` | SCBehavior 格式转换 | ✅ 已交付 |
| `tools/download_datasets.py` | 数据集下载 | ✅ 已交付 |
| `tools/init_datasets.py` | 目录初始化 | ✅ 已交付 |
| `tools/validate_datasets.py` | 数据校验 | ✅ 已交付 |
| `tools/generate_video_splits.py` | 视频 split 生成 | ✅ 已交付 |

#### 配置与数据

| 文件路径 | 功能 | 状态 |
|:---|:---|:---|
| `data/action_ontology.json` | 统一行为标签本体 | ✅ 已交付 |
| `configs/det_scbehavior.py` | MMDet 配置（预留） | ✅ 已交付 |
| `configs/action_sav_videomae.py` | MMAction 配置（预留） | ✅ 已交付 |

### 3.2 测试文件

| 文件路径 | 测试内容 | 用例数 | 状态 |
|:---|:---|:---:|:---|
| `tests/test_proxy_head.py` | 代理状态引擎 | 11 | ✅ 全部通过 |
| `tests/test_api.py` | API 接口 | 9 | ✅ 全部通过 |
| `tests/test_pipeline.py` | 端到端流水线 | 6 | ✅ 全部通过 |
| `tests/test_report_generator.py` | 报告生成器 | 6 | ✅ 全部通过 |
| `tests/test_generate_video_splits.py` | 视频 split 生成 | 2 | ✅ 全部通过 |
| **合计** | | **34** | **✅ 全部通过** |

### 3.3 文档文件

| 文件路径 | 内容 | 状态 |
|:---|:---|:---|
| `README.md` | 项目总览、Quick Start、架构说明 | ✅ 已交付 |
| `README_run.md` | 详细上手指南、常见问题 | ✅ 已交付 |
| `DELIVERY.md` | 本交付文档 | ✅ 已交付 |
| `Makefile` | 常用命令快捷方式 | ✅ 已交付 |
| `requirements.txt` | Python 依赖清单 | ✅ 已交付 |

### 3.4 示例数据

| 文件路径 | 用途 | 状态 |
|:---|:---|:---|
| `examples/infer_single.json` | 单条推理请求示例 | ✅ 已交付 |
| `examples/infer_batch.json` | 批量推理请求示例 | ✅ 已交付 |
| `examples/timeline.json` | 时序聚合请求示例 | ✅ 已交付 |
| `examples/mock_actions.json` | 端到端 Demo 数据 | ✅ 已交付 |
| `examples/timeline_actions.json` | 时序分析 Demo 数据 | ✅ 已交付 |

---

## 四、功能说明

### 4.1 核心功能

#### 4.1.1 行为识别（第一阶段）

**输入**：单张图片 / 视频帧 / 行为事件 JSON  
**输出**：行为标签 + 置信度 + 边界框（图片模式）

```bash
# 图片检测
python infer.py --source image.jpg --weights best.pt --save-json

# 输出格式
{
  "source": "image.jpg",
  "detections": [
    {"class_name": "read", "confidence": 0.87, "bbox": [120, 45, 310, 280]}
  ]
}
```

#### 4.1.2 状态推断（第二阶段）

**输入**：时间窗内的行为序列（含持续时间）  
**输出**：学习状态 + 置信度 + 判断依据

```python
from models.proxy_head import ProxyStateEngine

engine = ProxyStateEngine('rules/proxy_rules.yaml')
actions = [
    {'label': 'read', 'duration': 6.0},
    {'label': 'write', 'duration': 5.0},
    {'label': 'raise_hand', 'duration': 0.5},
]
decision = engine.infer(actions, window_seconds=20)

print(decision.state)        # active_engaged
print(decision.confidence)   # 0.95
print(decision.reasons)      # ['selected active_engaged (score=2.140)', 'key evidence: ...']
```

#### 4.1.3 可解释报告

**输入**：状态推断结果  
**输出**：人类可读的判断报告

```json
{
  "student_id": 1,
  "time_window": "00:00:00-00:00:20",
  "state": "active_engaged",
  "state_cn": "高参与",
  "confidence": 0.95,
  "behavior_summary": {
    "detected_behaviors": [
      {"label": "read", "label_cn": "阅读", "duration_sec": 6.0, "count": 1},
      {"label": "write", "label_cn": "书写", "duration_sec": 5.0, "count": 1}
    ]
  },
  "evidence": "主要行为为阅读（持续6.0秒）；关键证据：出现举手行为；状态评分：2.140，置信度：0.95",
  "risk_hints": ["学生参与度高，学习状态良好。"]
}
```

### 4.2 API 接口

| 接口 | 方法 | 功能 | 示例 |
|:---|:---|:---|:---|
| `/health` | GET | 健康检查 | `curl http://localhost:8000/health` |
| `/infer` | POST | 单条行为推理 | 输入行为序列，返回状态 |
| `/infer/batch` | POST | 批量推理 | 多条行为序列批量处理 |
| `/aggregate/timeline` | POST | 时间轴聚合 | 多时间窗状态统计与风险提示 |
| `/rules` | GET | 规则摘要 | 查看当前规则配置 |

### 4.3 端到端流水线

#### 模式一：模拟数据（无需模型）

```bash
python pipeline/image_to_report.py mock \
  --actions-json examples/mock_actions.json \
  --output output/report.json
```

#### 模式二：图片检测（需要 YOLO 模型）

```bash
python pipeline/image_to_report.py detect \
  --image image.jpg \
  --weights best.pt \
  --output output/report.json
```

#### 模式三：时序分析

```bash
python pipeline/image_to_report.py timeline \
  --actions-json examples/timeline_actions.json \
  --window-seconds 20 \
  --output output/timeline_report.json
```

---

## 五、快速开始

### 5.1 环境准备

```bash
# 1. 克隆项目
git clone <repository-url>
cd AIseeing

# 2. 安装依赖
pip install -r requirements.txt

# 3. 验证安装
make test
```

### 5.2 运行 Demo（无需训练模型）

```bash
# 单时间窗分析
make demo-mock

# 时序分析
make demo-timeline

# 启动 API
make api
```

### 5.3 完整训练流程

```bash
# 1. 初始化数据
python tools/init_datasets.py --dataset scbehavior
python tools/download_datasets.py --dataset scbehavior

# 2. 转换标注
python tools/convert_scbehavior.py \
  --src data/scbehavior/annotations/raw_annotations.json \
  --image-root data/scbehavior/images \
  --out-root data/scbehavior \
  --ontology data/action_ontology.json

# 3. 行为检测训练（YOLOv8）
python train_detection.py --epochs 50

# 4. 时序行为训练（视频分类）
python train_action.py --epochs 5 --batch-size 1 --num-frames 8

# 5. 推理
python infer.py --source data/scbehavior/images/val --save-json

# 6. 生成报告
python pipeline/image_to_report.py detect \
  --image data/scbehavior/images/val/img001.jpg \
  --weights runs/detect/classroom/weights/best.pt \
  --output output/report.json
```

---

## 六、测试报告

### 6.1 测试执行结果

```bash
$ make test
============================= test session starts ==============================
platform linux -- Python 3.10.x
rootdir: /root/AIseeing
collected 34 items

tests/test_api.py .........
tests/test_generate_video_splits.py ..
tests/test_pipeline.py ......
tests/test_proxy_head.py ...........
tests/test_report_generator.py ......

============================== 34 passed in 2.05s ==============================
```

### 6.2 测试覆盖说明

| 模块 | 测试文件 | 覆盖内容 |
|:---|:---|:---|
| 代理状态引擎 | `test_proxy_head.py` | 四状态推断、行为统计、冲突检测、空输入回退 |
| API 接口 | `test_api.py` | 健康检查、单条/批量推理、时间轴聚合、参数校验 |
| 行为追踪器 | `test_pipeline.py` | 单窗/多窗聚合、多学生隔离、推理输入转换 |
| 报告生成器 | `test_pipeline.py` + `test_report_generator.py` | 报告结构、中文映射、风险提示、时间轴摘要 |
| 端到端流水线 | `test_pipeline.py` | mock 模式、时序模式、状态推断正确性 |
| 视频 split | `test_generate_video_splits.py` | txt/json 格式生成 |

---

## 七、已知问题与限制

### 7.1 当前限制

| 限制 | 说明 | 解决计划 |
|:---|:---|:---|
| YOLO 模型需自行训练 | 项目提供训练脚本，但预训练权重需用户准备 | 后续提供预训练权重下载 |
| 单帧检测无时间维度 | `infer.py` 对单张图片检测，无法捕捉时序 | 已预留 VideoMAE/TSM 接口 |
| 状态推断为规则式 | 当前基于人工规则，非数据驱动 | 后续接入 DAiSEE 训练状态分类模型 |
| 无实时视频流支持 | 当前仅支持图片/离线视频 | 第二阶段开发 |
| 无 Web 可视化界面 | 当前为 API + 命令行 | 第二阶段开发 |

### 7.2 已修复问题

| 问题 | 修复方式 | 状态 |
|:---|:---|:---|
| `train.py` 训练完成后崩溃 | 兼容处理 `results.save_dir` 属性不存在 | ✅ 已修复 |
| Makefile `validate-data` 路径错误 | 指向 `tools/validate_data.py` 修正为 `tools/validate_datasets.py` | ✅ 已修复 |
| `train_detection.py` / `train_action.py` 缺失 | 新建语义化训练入口 | ✅ 已修复 |

---

## 八、后续路线图

### Phase 2（近期）
- [ ] 接入 VideoMAE / TSM 时序行为识别模型
- [ ] DAiSEE 情感状态识别模型训练
- [ ] 实时视频流处理支持
- [ ] Web 可视化 Dashboard

### Phase 3（中期）
- [ ] 多学生跟踪与 ID 关联
- [ ] 课堂全局参与度热力图
- [ ] 教学干预建议生成
- [ ] 模型在线学习与规则自适应

### Phase 4（远期）
- [ ] 跨教室数据联邦学习
- [ ] 个性化学习状态画像
- [ ] 与 LMS（学习管理系统）集成

---

## 九、项目信息

| 项目 | 内容 |
|:---|:---|
| **项目名称** | 课堂行为识别与学习状态分析系统 |
| **项目代号** | AIseeing |
| **开发语言** | Python 3.10+ |
| **核心依赖** | ultralytics, fastapi, pydantic, pyyaml, pytest, torch, torchvision |
| **许可证** | MIT |
| **维护者** | - |
| **联系方式** | - |

---

## 十、附录

### 附录 A：状态推断规则示例

```yaml
# rules/proxy_rules.yaml
states:
  active_engaged:
    positive_features:
      read_ratio: 1.8
      write_ratio: 1.8
      raise_hand_count: 1.0
    negative_features:
      phone_ratio: 1.5
      sleep_ratio: 1.5
    min_score: 0.55
    hard_triggers:
      - feature: raise_hand_count
        gte: 1
    hard_blocks:
      - feature: phone_ratio
        gte: 0.20
```

### 附录 B：行为标签映射

| 原始数据集 | 原始标签 | 统一标签 | 映射状态 |
|:---|:---|:---|:---|
| SCBehavior | `writing` | `write` | ✅ |
| SCBehavior | `look_board` | `read` | ✅ |
| SCBehavior | `hand_raise` | `raise_hand` | ✅ |
| SCBehavior | `sleep` | `sleep` | ✅ |
| SAV | `using_phone` | `phone` | ✅ |
| EduAction | `playing_phone` | `phone` | ✅ |
| DAiSEE | `engagement` | `read` | ✅（代理映射） |

### 附录 C：目录结构速查

```
AIseeing/
├── models/              # 核心模型
│   ├── proxy_head.py    # 状态推断引擎
│   └── behavior_tracker.py  # 时序追踪器
├── pipeline/            # 端到端流水线
│   ├── report_generator.py  # 报告生成
│   └── image_to_report.py   # 入口脚本
├── api/                 # API 服务
│   └── app.py           # FastAPI
├── rules/               # 规则配置
│   └── proxy_rules.yaml
├── data/                # 数据集
│   └── action_ontology.json
├── tools/               # 数据集工具
├── tests/               # 测试
├── examples/            # 示例数据
├── configs/             # 配置文件
├── train.py             # YOLOv8 训练入口
├── train_detection.py   # YOLOv8 检测训练（语义化别名）
├── train_action.py      # 时序行为识别训练入口
├── infer.py             # 推理入口
├── Makefile             # 常用命令快捷方式
├── requirements.txt     # Python 依赖
├── README.md            # 项目文档
├── README_run.md        # 运行指南
└── DELIVERY.md          # 本交付文档
```

---

## CSL-PMNet Optimization Addendum

### Current dataset contract

- Prepared detector subset: `SCB_HF_YOLO`
- Class order:
  1. `raise_hand`
  2. `read`
  3. `write`
  4. `discuss`
  5. `head_down`
  6. `turn_head`
- `dataset.yaml` is aligned with this subset and should stay synchronized with
  `tools.prepare_scb_hf_yolo.CLASS_NAMES`.

### License boundary

SCB-dataset is treated as academic/non-commercial reference material. Use it for
research, comparison, and internal benchmarking unless a separate license check
confirms broader rights.

### Deployment path

Recommended execution order:

```text
detect -> track -> window -> infer -> aggregate
```

- `infer.py` produces stable detector JSON with `class_id`, `class_name`,
  `label`, `confidence`, and `bbox_xyxy`.
- `tools/fuse_yolo_csl_pmnet.py` turns tracked frame JSON into CPU-safe CSL
  windows and exposes `state`, `confidence`, `evidence`, `trend`, plus the raw
  `prediction` payload.
- `api.app` keeps `ProxyStateEngine` as fallback if CSL-PMNet is unavailable or
  not trusted.

### Benchmark and training entry points

```bash
python train_detection.py --data data/scbehavior/SCB_HF_YOLO/data.yaml --weights yolov8n.pt --epochs 1 --batch 2 --imgsz 640 --fraction 0.01
python tools/benchmark_detection_models.py --data data/scbehavior/SCB_HF_YOLO/data.yaml --models yolov8n.pt yolov8s.pt --epochs 1 --batch 2 --imgsz 640 --fraction 0.01
```

### Checkpoint rule

Choose the checkpoint backed by `eval_report.json`, not the newest artifact by
mtime. If early stopping still wins on validation metrics, deploy the
early-stopping checkpoint. Current remote deployment candidate:

- checkpoint: `/data/csl_pmnet_runs/scb_real_z100_e100_es/best.pt`
- report: `/data/csl_pmnet_runs/scb_real_z100_e100_es/eval_report.json`

---

**文档版本**：v1.0  
**最后更新**：2026-05-12  
**状态**：已交付
