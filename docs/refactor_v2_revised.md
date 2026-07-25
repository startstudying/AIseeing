# AIseeing 重构计划 V2.1(修订版)

> 修订日期:2026-07-26
> 修订原因:V2.0 计划基于 README 上半部分撰写,未识别到已落地的 CSL-PMNet 研究线,存在三处会导致研究产物丢失的风险(详见 §0)。
> 本版在保持 V2.0 总目标不变的前提下,删除目录大迁移、改写 Phase 3 为 ablation、提前 Phase 4。

---

## 0. V2.0 计划的三处风险(必须先读)

V2.0 描述的"当前架构 = YOLO + ByteTrack + 规则状态机"只对了一半。仓库实际并存两套代码:

| 维度 | 旧骨架(V2.0 看到的) | 已落地研究线(V2.0 漏掉的) |
|---|---|---|
| 状态推理 | `models/proxy_head.py`(390 行,规则评分) | `models/csl_pmnet.py`(260 行,CSL-PMNet) |
| 时序建模 | 无 | `temporal_memory_encoder.py`(GRU)+ `action_sequence_encoder.py` |
| 监督方式 | `rules/proxy_rules.yaml` 规则 | `csl_losses.py` 原型 + KL 散度 + 多任务头 |
| 训练产物 | 无 | `runs/csl_pmnet_*` 三组 checkpoint + 配套 `eval_report.json` |
| 测试 | `test_proxy_head.py` | `test_csl_pmnet_forward.py` / `test_csl_losses.py` / `test_csl_dataset_builder.py` 等 10+ 个 |
| 文档 | README 上半部分 | README 第 70-141 行已并入;`docs/CSL-PMNet*.md` 系列 |

已确认的 baseline 数字(`runs/csl_pmnet_scb_real_z100_e50/eval_report.json`,336 验证样本):

```
state_accuracy      0.994   ← 待复核混淆矩阵,疑似类别不平衡虚高
micro_macro_f1      0.720
semantic_macro_f1   0.767
trend_accuracy      0.985   ← 同上,待复核
```

> ⚠ state/trend 准确率异常高,在论文中引用前必须补出混淆矩阵与每类 P/R/F1,排除弱标签泄漏或验证集分布偏斜。

### 风险 1:Phase 1 目录大迁移会毁掉 CSL-PMNet 可复现性

`runs/csl_pmnet_*/best.pt` 是按当前 `models.csl_pmnet` 类路径序列化的。把 `models/` 拆进 `ai_engine/perception|temporal|reasoning` 后:
- checkpoint `torch.load` 时 `class_path` 解析失败 → 已训模型全部无法加载
- `train_csl_pmnet.py` / `evaluate_csl_pmnet.py` / `tools/fuse_yolo_csl_pmnet.py` 的 import 路径全断
- 项目记忆记录的 2026-06-03 Phase 2 升级(语义对齐、device-safe、空 mask 语义)一并失效

**结论**:目录结构是 checkpoint 与训练脚本的契约,**不能动**。

### 风险 2:Phase 3 "Student Engagement Transformer" 与 CSL-PMNet 重叠

CSL-PMNet 已经实现:行为序列 → GRU 时序编码 → 多任务头(微行为 / 语义行为 / 课堂状态 / 趋势)+ 原型对齐 + KL 散度 + 证据链(`CSLPMNetPrediction.evidence`)。V2.0 Phase 3 提的"行为-时间联合建模""可解释状态推理""Student Digital Twin"基本是它的改写。若另起一套,论文里会出现两套互相打架的方法。

**结论**:不另起,改做 CSL-PMNet 的 Transformer 变体 ablation。

### 风险 3:Phase 0 baseline 选错

V2.0 把"YOLO + 规则"当 baseline 保留。但真正该当 baseline 的是当前 CSL-PMNet 最佳 checkpoint。新方法要 beat 的是它,不是规则头。README 第 135-141 行已指明部署候选 `scb_real_z100_e100_es/best.pt`(注:当前 `runs/` 下只有 `scb_real_z100_e50`,需确认 e100_es 是否在远程 `/data/csl_pmnet_runs/`)。

---

## 1. 总目标(沿用 V2.0,不变)

> **AI视觉课堂行为理解与可解释学习状态分析**

把现有"课堂行为识别 + CSL-PMNet 状态推理"研究线,升级为**可发表论文 + 比赛展示 + 工程部署级系统**,核心增量是:

1. **多 Agent 教学反馈闭环**(V2.0 Phase 4)—— 唯一不与现有工作重叠的创新
2. **CSL-PMNet 的 Transformer 变体 ablation**(V2.0 Phase 3 改写)—— 论文核心实验
3. **教师驾驶舱前端**(V2.0 Phase 5)—— 比赛展示
4. **一键部署**(V2.0 Phase 7)—— 工程化

**删除**:V2.0 Phase 1 目录大迁移、V2.0 Phase 3 重写式 Engagement Transformer、V2.0 Phase 3 创新 1/2/3(已由 CSL-PMNet 覆盖)。

---

## 2. 修订版执行路线

```
Phase 0  冻结 CSL-PMNet baseline + 复核 eval                (1 天)
Phase 1  Agent 教学反馈层(接 CSL-PMNet 输出,不动模型)      (2 周)   ← V2.0 Phase 4 提前
Phase 2  Transformer 变体 ablation(论文核心实验)            (2-3 周) ← V2.0 Phase 3 改写
Phase 3  Student Digital Twin(纯后处理聚合)                  (3-5 天)
Phase 4  教师驾驶舱前端                                       (1 周)
Phase 5  实验体系补全(检测/时序/解释/ablation)               (1-2 周)
Phase 6  一键部署                                            (1 周)
```

目录结构保持现状(`models/` `api/` `tools/` `configs/` `rules/` `tests/` `pipeline/`),仅在 `models/` 旁新增 `agent/` 和 `twin/` 两个目录。`classroom-engagement/` 是空壳,Phase 0 评估是否删除。

---

## Phase 0:冻结 baseline 与 eval 复核(1 天)

### 0.1 git 分支

```
main
 ├── research-baseline   ← 当前 CSL-PMNet 最佳状态,只读保护
 └── refactor-v2         ← V2.1 所有新工作在此分支
```

### 0.2 baseline 锁定

- 从 `runs/csl_pmnet_scb_real_z100_e50/best.pt` + 配套 `eval_report.json` 复制一份到 `runs/baseline_v2_1/`(只读)
- 确认远程 `scb_real_z100_e100_es` 是否更优;若是,拉回本地作为 baseline
- 在 `docs/baseline_v2_1.md` 记录:checkpoint 路径、eval 数字、数据集、随机种子、训练超参

### 0.3 eval 复核(论文前置)

补出 baseline 的:
- 每类 state 的混淆矩阵 + P/R/F1
- 验证集类别分布(`class_sample_counts.csv` 已有 `tools/export_detection_evidence.py` 产出同类文件,可复用思路)
- 排除弱标签泄漏:检查 `tools/weak_micro_labels.py` 与验证集是否有同源片段

**产出**:`docs/baseline_v2_1.md` + `runs/baseline_v2_1/eval_report_full.json`

### 0.4 旧骨架处置

`models/proxy_head.py` + `rules/proxy_rules.yaml` 保留作为**消融对照**(规则 vs 学习),不删除。`classroom-engagement/` 空壳目录评估后决定删除或归档。

---

## Phase 1:Agent 教学反馈层(2 周,V2.0 Phase 4 提前)

> 这是 V2.1 的核心增量,也是 V2.0 计划里唯一不与现有工作重叠的部分。先做它,因为它不改模型,风险最低,且能立刻产生比赛展示素材。

### 1.1 接入点

CSL-PMNet 的 `CSLPMNetPrediction` 已经带 `evidence` 字段(`models/model_outputs.py:126`),`tools/fuse_yolo_csl_pmnet.py` 已实现 YOLO 检测 → CSL-PMNet 窗口的桥接。Agent 层接在 `fuse` 输出之后,不改 CSL-PMNet。

### 1.2 目录与接口

新增 `agent/` 目录:

```
agent/
 ├── __init__.py
 ├── vision_agent.py        # 包装 fuse 输出,汇总学生级行为
 ├── analysis_agent.py      # 时间窗聚合,识别班级级趋势(注意力下降、疲劳聚集)
 ├── teaching_agent.py      # 生成教学建议(增加互动、调整节奏、关注特定学生)
 ├── report_agent.py        # 生成课堂总结报告
 └── orchestrator.py        # LangGraph 风格的多 Agent 编排
```

输入契约(沿用 `fuse_yolo_csl_pmnet.py` 已有字段):

```python
@dataclass(frozen=True)
class StudentWindowState:
    student_id: int
    time_window: str
    state: str               # active_engaged / passive_engaged / suspected_distracted / suspected_fatigued
    state_confidence: float
    semantic_behavior: str
    trend: str
    evidence: dict[str, Any]
```

输出契约:

```python
@dataclass(frozen=True)
class TeachingSuggestion:
    timestamp: str
    class_level_signal: str  # 班级级趋势描述
    suggestions: list[str]   # 教学建议条目
    target_students: list[int]  # 需关注的学生 ID(不评分,仅提示)
    rationale: str           # 建议依据,引用 evidence
```

### 1.3 约束(沿用项目原定位)

- **不进行学生评分**。输出只有"建议"和"需关注",没有分数。
- `rationale` 必须引用 `evidence` 字段,保证可解释。
- 不引入新的模型推理,纯规则 + LLM 文本生成(若用 LLM,走 `connect_ailianghua.py` 已有的接入)。

### 1.4 测试

- `tests/test_agent_vision.py`:vision_agent 对 fuse 输出的汇总正确性
- `tests/test_agent_teaching.py`:teaching_agent 在给定班级趋势下生成的建议覆盖预期场景
- `tests/test_agent_orchestrator.py`:多 Agent 编排的数据流完整性
- 不调用真实 LLM 的测试用 mock;真实 LLM 走单独的 `@pytest.mark.integration` 标记

---

## Phase 2:Transformer 变体 ablation(2-3 周,V2.0 Phase 3 改写)

> 论文核心实验。不是另起一套,是在 CSL-PMNet 框架内把 GRU 换成 Transformer,做严格对照。

### 2.1 实验设计

| 变体 | 时序编码器 | 其余完全一致 |
|---|---|---|
| baseline | GRU(`temporal_memory_encoder.py` 现状) | 数据 / 损失 / 头 / 原型 / 评估 |
| variant-A | 单层 Transformer encoder | 同上 |
| variant-B | 两层 Transformer encoder | 同上 |
| variant-A + proto | Transformer + 原型对齐 | 同上 |

唯一改动点:`models/temporal_memory_encoder.py` 抽出 `TemporalEncoderBase`,GRU 与 Transformer 两个子类实现同一接口。`csl_pmnet.py` 通过 config 选择编码器。

### 2.2 评估指标(与 baseline 同口径)

- state_accuracy + 每类 P/R/F1(补齐,不再只看 macro)
- micro_macro_f1 / semantic_macro_f1
- trend_accuracy + 每类
- 原型对齐 loss 收敛曲线
- 推理延迟(单窗口 ms,论文需要)

### 2.3 论文叙事

创新点不是"提出了 Engagement Transformer",而是"在 CSL-PMNet 统一框架下,对比 GRU 与 Transformer 在课堂行为时序建模上的表现",得出有数据支撑的结论(可能 Transformer 赢,可能 GRU 够用,都成立)。这比 V2.0 直接宣称新模型更扎实。

### 2.4 产出

- `models/temporal_transformer_encoder.py`(新增)
- `configs/csl_pmnet_transformer.yaml`(新增)
- `experiments/ablation_encoder/`(结果落盘)
- `docs/ablation_encoder.md`

---

## Phase 3:Student Digital Twin(3-5 天)

> 纯后处理,零模型风险。用 CSL-PMNet 已有输出字段聚合,不引入新推理。

新增 `twin/student_profile.py`:

```python
@dataclass(frozen=True)
class StudentDigitalTwin:
    student_id: int
    attention_pattern: dict[str, float]   # 各 semantic_behavior 占比
    participation_level: str              # 由 state 分布导出
    fatigue_curve: list[tuple[str, str]]  # (time_window, state) 序列
    behavior_transition: dict[str, dict[str, int]]  # 状态转移计数
```

输入:同一 student_id 在多个 time_window 上的 `CSLPMNetPrediction` 列表。输出:上述 dataclass。测试:`tests/test_student_profile.py`。

---

## Phase 4:教师驾驶舱前端(1 周)

> 比赛展示用。技术栈沿用 V2.0:Next.js + TypeScript + ECharts + Tailwind。

页面:
- 课堂实时状态热力图(学生 × 时间窗)
- 班级趋势曲线(state 占比随时间)
- 异常行为提醒(Phase 1 teaching_agent 输出)
- AI 教学建议面板(Phase 1)
- 课堂总结报告(Phase 1 report_agent)

重点展示"为什么认为参与下降"(引用 evidence),不展示学生分数。

后端:FastAPI(已有 `api/app.py`),新增 `/agent/suggest`、`/agent/report`、`/twin/{student_id}` 路由。

---

## Phase 5:实验体系补全(1-2 周)

```
experiments/
 ├── detection/        # YOLO 检测 mAP / P / R,复用 tools/benchmark_detection_models.py
 ├── temporal/         # CSL-PMNet 时序指标(Phase 2 产出)
 ├── engagement/       # state/trend 指标 + 每类
 ├── ablation/         # GRU vs Transformer(Phase 2)
 └── explanation/      # 新增:fidelity / consistency
```

解释性指标(V2.0 Phase 6 提的 fidelity / consistency):
- fidelity:移除某 evidence 项后状态预测翻转率
- consistency:同一学生在相似行为模式下状态预测的稳定性

这两个是论文的"可解释"卖点,需要专门设计实验,放最后做。

---

## Phase 6:一键部署(1 周)

`docker-compose.yml`:

```yaml
services:
  api:          # FastAPI,含 CSL-PMNet + Agent
  model-server: # YOLO 检测(若分离)
  frontend:     # Next.js
  redis:        # 任务队列(视频处理)
```

支持:视频上传 → 自动分析 → 生成报告。复用 `pipeline/image_to_report.py` 已有的报告生成逻辑。

---

## 3. 技术栈(沿用 V2.0)

- AI:YOLOv8/11 + ByteTrack + CSL-PMNet(GRU/Transformer)+ PyTorch + LangGraph(Phase 1 可选)
- Backend:FastAPI(已有)+ Redis
- Frontend:Next.js + TypeScript + ECharts + Tailwind

---

## 4. 执行规则(沿用 V2.0)

- 每次 Agent 最多修改 3-5 个核心文件
- 不一次重构,按 Phase 推进
- 每个 Phase 完成后跑 `pytest tests/` 全量
- checkpoint 与 eval_report 是契约,不破坏向后加载

---

## 5. 论文 / 比赛包装(修订)

定位:**AIseeing: An Explainable Vision-Language System with Multi-Agent Teaching Feedback for Classroom Engagement Understanding**

创新点(修订后,去除与 CSL-PMNet 重叠的):
1. **CSL-PMNet 统一框架下的时序编码器对比**(GRU vs Transformer,有 ablation 支撑)—— 替换 V2.0 创新 2
2. **多 Agent 教学反馈闭环**(Phase 1)—— 沿用 V2.0 创新 4
3. **可解释 Student Digital Twin**(Phase 3)—— 沿用 V2.0 创新 3,但明确是基于 CSL-PMNet 输出的后处理
4. **解释性量化指标 fidelity / consistency**(Phase 5)—— 新增,补 V2.0 缺失的"可解释"量化

删除 V2.0 创新 1"多源课堂行为统一表示"(已由 `data/action_ontology.json` + `utils/ontology.py` 落地,不是新工作)。

---

## 6. 与 V2.0 的差异对照

| V2.0 | V2.1 |
|---|---|
| Phase 0 baseline = YOLO+规则 | Phase 0 baseline = CSL-PMNet 最佳 checkpoint |
| Phase 1 目录大迁移 | **删除**,保持现状 |
| Phase 2 视觉感知升级(VideoMAE) | **删除**(CSL-PMNet 已用动作序列,VideoMAE 是另一条线,不混入) |
| Phase 3 重写 Engagement Transformer | Phase 2 改为 CSL-PMNet 内 GRU vs Transformer ablation |
| Phase 3 创新 1/2/3 | 已由 CSL-PMNet 覆盖,删除 |
| Phase 4 多 Agent | Phase 1 提前,作为核心增量 |
| Phase 5 前端 | Phase 4,不变 |
| Phase 6 实验体系 | Phase 5,补解释性指标 |
| Phase 7 部署 | Phase 6,不变 |

---

## 7. 待确认事项

1. 远程 `scb_real_z100_e100_es/best.pt` 是否比本地 `scb_real_z100_e50` 更优?需拉回对比。
2. baseline 的 state_accuracy 0.994 是否有弱标签泄漏?Phase 0.3 复核。
3. `classroom-engagement/` 空壳目录删除还是归档?
4. Phase 1 Agent 是否引入 LLM?若引入,走 `connect_ailianghua.py` 还是其他?(影响成本与延迟)
5. VideoMAE(`train_videomae.py` 已有训练脚本)是否作为独立论文二线?本计划不含,但可并行。
