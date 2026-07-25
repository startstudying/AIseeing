# Classroom Engagement

基于“课堂行为识别 + 时序代理判断”的首版项目骨架。

## 当前结构

- `configs/det_scbehavior.py`：SCBehavior 检测配置草案
- `configs/action_sav_videomae.py`：SAV / MMAction2 时序动作配置草案
- `tools/convert_scbehavior.py`：将原始标注转成 COCO 风格训练/验证集
- `tools/generate_video_splits.py`：扫描视频并生成 MMAction2 可用清单
- `tools/download_datasets.py`：一键下载或输出手动下载说明
- `tools/tracker_adapter.py`：ByteTrack 适配层占位实现
- `tools/build_track_clips.py`：按 `track_id` 构造时序 clip
- `tools/init_datasets.py`：初始化本地数据集目录与清单
- `tools/validate_datasets.py`：校验目录结构、manifest 与 split 文件
- `tools/validate_data.py`：最小数据与示例文件校验脚本
- `models/proxy_head.py`：规则式代理状态头
- `rules/proxy_rules.yaml`：状态映射规则
- `api/app.py`：最小 FastAPI 推理接口
- `tests/`：最小可运行测试
- `examples/`：接口调用示例请求体
- `data/`：统一数据集落盘目录与 `classroom_format` 模板

## 设计目标

输出不是单一“专注度分数”，而是：

1. 学生级行为标签：`writing`、`look_board`、`hand_raise`、`discussion`、`turn_head`、`sleep`、`phone`
2. 时间窗级代理状态：`active_engaged`、`passive_engaged`、`suspected_distracted`、`suspected_fatigued`
3. 证据链：基于最近时间窗内的行为持续时长与触发次数

## 代理状态头解释机制

新版 `models/proxy_head.py` 已从硬阈值状态机升级为“可解释评分式代理头”，核心机制如下：

1. **双通道特征建模**
   - 原始特征：`duration/count`（如 `writing_duration`、`turn_head_count`）
   - 归一化特征：按 `window_seconds` 计算的比率（`writing_ratio`、`board_look_ratio`、`phone_ratio`、`sleep_ratio`、`head_down_ratio`、`discussion_ratio`）

2. **状态评分规则 (`rules/proxy_rules.yaml`)**
   每个状态同时支持：
   - `positive_features`：正向加分项
   - `negative_features`：负向减分项
   - `min_score`：最小通过分
   - `hard_triggers`：硬触发条件（命中后可直接具备候选资格）
   - `hard_blocks`：硬阻断条件（命中后直接取消资格）

3. **可解释输出字段**
   推理结果新增：
   - `confidence`：基于领先分差的置信度
   - `state_scores`：四个状态的评分
   - `normalized_features`：归一化行为特征
   - `triggered_rules`：每个状态触发的加减分与硬触发记录
   - `blocked_rules`：每个状态命中的硬阻断记录

4. **冲突识别与解释**
   当同窗内出现冲突信号（如 `writing_ratio` 高但 `phone_ratio` 也高）时，`reasons` 会附加冲突说明，帮助诊断“参与 vs 分心”并存场景。

5. **默认回退逻辑**
   若所有状态都未通过（低分或被阻断），仍回退到 `passive_engaged`，并给出更清晰的 fallback 原因说明。

## Quick Start

### 1) 安装

```bash
pip install -r requirements.txt
```

## SCB-HF YOLO and CSL-PMNet Notes

The prepared SCB-HF detector dataset is treated as a 6-class YOLO subset:

- `raise_hand`
- `read`
- `write`
- `discuss`
- `head_down`
- `turn_head`

`dataset.yaml` mirrors `tools.prepare_scb_hf_yolo.CLASS_NAMES` and points to
`./data/scbehavior/SCB_HF_YOLO`. Do not add labels to one file without updating
the exporter, model label tables, weak-label mappings, and tests together.

SCB-dataset is an academic/non-commercial reference dataset. Keep it as a
research data source or benchmark unless separate commercial/public deployment
rights are confirmed. Other GitHub repositories listed in the optimization plan
are references for taxonomy, benchmarking, deployment shape, and engagement
modeling; do not copy code from them without checking their licenses.

Detector benchmarking:

```bash
python tools/benchmark_detection_models.py \
  --data data/scbehavior/SCB_HF_YOLO/data.yaml \
  --models yolov8n.pt yolov8s.pt \
  --epochs 1 --batch 2 --imgsz 640 --fraction 0.01
```

Evaluation evidence for reports:

```powershell
.\.venv\Scripts\python.exe tools\export_detection_evidence.py `
  --weights runs\detect\local_scb_hf_once\weights\best.pt `
  --data data\scb_hf_yolo\data.yaml `
  --run-dir runs\detect\local_scb_hf_once `
  --device 0 `
  --batch 4 `
  --workers 0
```

This writes `evaluation_summary.json`, `per_class_metrics.csv`,
`class_sample_counts.csv`, `state_sample_counts.csv`,
`confusion_matrix.csv`, and `evaluation_report.md` under the run's
`evaluation/` folder. Use these files together with Ultralytics plots
(`confusion_matrix.png`, `confusion_matrix_normalized.png`, PR/F1 curves) so
reports disclose per-class Precision/Recall/F1 and raw sample support instead
of relying on one headline score. The class/state sample counts are raw YOLO
label support; Ultralytics validation may ignore corrupt images or remove
duplicate labels before computing metrics.

Real-time state inference uses this order:

```text
detect -> track -> window -> infer -> aggregate
```

`infer.py` writes stable detection JSON with `class_id`, `class_name`, `label`,
`confidence`, and `bbox_xyxy`. `tools/fuse_yolo_csl_pmnet.py` converts tracked
frame JSON into CSL-PMNet windows and returns top-level `state`, `confidence`,
`evidence`, and `trend` fields when a checkpoint is provided. If the CSL model is
missing or not trusted, keep `api.app.ProxyStateEngine` as the fallback state
path.

For CSL-PMNet deployment, choose the checkpoint proven by its `eval_report.json`,
not simply the newest run. Prefer the checkpoint with lower validation loss and
stable state metrics; if the early-stopping run remains better than a resumed
run, deploy the early-stopping checkpoint. Current remote tooling uses
`/data/csl_pmnet_runs/scb_real_z100_e100_es/best.pt` with its matching
`/data/csl_pmnet_runs/scb_real_z100_e100_es/eval_report.json` as the deployment
candidate pair.

### 2) 初始化

```bash
python tools/init_datasets.py --dataset all
```

### 3) 校验数据

```bash
make validate-data
```

### 4) 启动 API

```bash
make api
```

### 5) 调接口

终端 A 启动 API 后，在终端 B 执行：

健康检查：

```bash
curl "http://127.0.0.1:8000/health"
```

单条推理：

```bash
curl -X POST "http://127.0.0.1:8000/infer" \
  -H "Content-Type: application/json" \
  --data @examples/infer_single.json
```

批量推理：

```bash
curl -X POST "http://127.0.0.1:8000/infer/batch" \
  -H "Content-Type: application/json" \
  --data @examples/infer_batch.json
```

时间轴聚合：

```bash
curl -X POST "http://127.0.0.1:8000/aggregate/timeline" \
  -H "Content-Type: application/json" \
  --data @examples/timeline.json
```

规则摘要：

```bash
curl "http://127.0.0.1:8000/rules"
```

## Makefile 命令

- `make test`：运行 `tests/` 下测试
- `make api`：启动 FastAPI 服务
- `make validate-data`：校验关键数据与示例 JSON

## 测试覆盖说明

当前最小测试体系包含：

- `tests/test_proxy_head.py`：代理状态头规则判断
- `tests/test_api.py`：`/health`、`/infer`、`/infer/batch`、`/aggregate/timeline` 接口
- `tests/test_generate_video_splits.py`：视频 split 生成（txt/json）

## 示例文件

- `examples/infer_single.json`：单条推理请求
- `examples/infer_batch.json`：批量推理输入样例
- `examples/timeline.json`：时序窗口样例

## 一键下载数据集

```bash
python tools/download_datasets.py --dataset all
```

当前下载策略：

- `SCBehavior`：自动 `git clone`
- `SAV`：自动拉取 GitHub 仓库，并优先使用 `gdown` 下载两个 Google Drive 压缩包（不可用时自动回退）
- `EduAction`：自动 `git clone`
- `DAiSEE`：保留手动申请下载，脚本会输出官方页面和表单地址

下载源配置见 `data/download_sources.json`。

## 数据准备与校验

推荐顺序：

1. 初始化目录：`python tools/init_datasets.py --dataset all`
2. 自动下载：`python tools/download_datasets.py --dataset all`
3. 数据校验：`python tools/validate_datasets.py --dataset all`

`tools/download_datasets.py` 额外支持：

- `--skip-existing`：跳过已存在来源，避免重复下载
- `--dry-run`：仅打印将执行的动作，不改动文件

`tools/validate_datasets.py` 会输出人类可读报告，包含：

- 目录结构检查（`manifest.json` 声明的路径）
- `manifest.json` 格式检查
- 各数据集 `dataset.yaml` 中 `expected_layout` 对应路径检查
- `data/classroom_format/splits/` 下 split 文件检查（存在性 + 空文件提醒）

## SCBehavior 转训练格式

```bash
python tools/convert_scbehavior.py \
  --src data/scbehavior/annotations/raw_annotations.json \
  --image-root data/scbehavior/images \
  --out-root data/scbehavior \
  --ontology data/action_ontology.json
```

执行后会生成：

- `data/scbehavior/images/train/`
- `data/scbehavior/images/val/`
- `data/scbehavior/annotations/train.json`
- `data/scbehavior/annotations/val.json`

并与 `configs/det_scbehavior.py` 对齐。

## 统一标签空间

项目新增统一课堂动作标签本体文件：`data/action_ontology.json`。

当前统一标签空间为：

- `writing`
- `look_board`
- `hand_raise`
- `discussion`
- `turn_head`
- `sleep`
- `phone`
- `head_down`
- `unknown`

其中：

- `unified_actions` 定义统一标签全集
- `dataset_mappings` 提供各数据集原始标签到统一标签的映射
- 当前已覆盖：`scbehavior`、`sav`、`eduaction`、`daisee_proxy`

可复用接口位于 `utils/ontology.py`：

- `load_ontology()`：加载本体 JSON
- `map_label(dataset_name, source_label)`：将源标签映射到统一标签
- `get_unified_actions()`：返回统一标签列表

推荐用法：

- `tools/convert_scbehavior.py` 使用 `--ontology data/action_ontology.json`
- `tools/generate_video_splits.py` 使用 `--ontology data/action_ontology.json --dataset-name <dataset>`

当某个源标签未在映射表中命中时，会统一落到 `unknown`。

## 生成 SAV / EduAction / DAiSEE split

SAV / EduAction 生成 `txt` 清单：

```bash
python tools/generate_video_splits.py \
  --video-root data/sav/videos \
  --train-out data/classroom_format/splits/sav_train.txt \
  --val-out data/classroom_format/splits/sav_val.txt \
  --format txt \
  --ontology data/action_ontology.json \
  --dataset-name sav
```

```bash
python tools/generate_video_splits.py \
  --video-root data/eduaction/videos \
  --train-out data/classroom_format/splits/eduaction_train.txt \
  --val-out data/classroom_format/splits/eduaction_val.txt \
  --format txt \
  --ontology data/action_ontology.json \
  --dataset-name eduaction
```

DAiSEE 生成 `json` 清单：

```bash
python tools/generate_video_splits.py \
  --video-root data/daisee/videos \
  --train-out data/classroom_format/splits/daisee_train.json \
  --val-out data/classroom_format/splits/daisee_val.json \
  --format json \
  --ontology data/action_ontology.json \
  --dataset-name daisee_proxy
```


```json
{
  "student_id": 12,
  "time_window": "00:02:10-00:02:30",
  "window_seconds": 20,
  "actions": [
    {"label": "turn_head", "duration": 1.2},
    {"label": "turn_head", "duration": 1.1},
    {"label": "phone", "duration": 4.2},
    {"label": "writing", "duration": 1.1}
  ]
}
```
