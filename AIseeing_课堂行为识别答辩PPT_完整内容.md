# AIseeing：课堂行为识别与可解释学习状态分析系统答辩材料

## 第一部分：PPT 总体风格说明

- 风格定位：科技感、教育科技、浅色背景，突出“辅助教师理解课堂信号”。
- 主色：#2563EB / #4F46E5；强调色：#10B981；警告色：#F59E0B；错误色：#EF4444。
- 版式原则：每页 3-5 个核心点；优先流程图、卡片、状态图、证据面板。
- 答辩边界：不把系统说成监控学生；不说模型直接判断心理；只基于行为证据推理代理状态。
- 重要仓库事实：当前未发现 DESIGN.md、src/services/dashboard.ts 或 Vue 前端目录，因此 PPT 不展示已完成 Dashboard。

## 第二部分：12 页 PPT 完整内容

### 第 1 页：AIseeing：课堂行为识别与可解释学习状态分析系统

**页面核心文案**

- 一句话定位：通过视觉行为识别和状态推理，辅助教师理解课堂参与信号。

- 当前仓库重点：YOLO 行为检测、规则式代理状态推理、FastAPI 接口、CSL-PMNet 模型代码。

- 答辩口径：系统输出教学辅助提示，不把学生行为简化成心理判断或惩罚性评分。


**推荐页面布局**：标题页：左侧项目定位，右侧三层标签云与主流程。


**推荐配图或图表**：项目定位卡片 + 行为→状态→解释流程。


**需要引用的项目文件依据**：README.md；DELIVERY.md；api/app.py


**该页想表达的答辩重点**：先立边界：这是课堂信号理解工具，不是学生监控系统。


### 第 2 页：问题背景：课堂状态难以持续、客观、可解释地观察

**页面核心文案**

- 教师很难在课堂中持续观察全班每个学生的细微信号。

- 单帧行为不能直接等于学习状态，需要时间窗内的行为证据。

- 只给“专注度分数”不可解释，答辩更应强调依据链。

- 系统应帮助教师发现课堂信号，而不是替代教师判断。


**推荐页面布局**：三张问题卡片：观察压力、状态误读、解释缺失。


**推荐配图或图表**：问题卡片 + 从单帧到时间窗的小流程。


**需要引用的项目文件依据**：DELIVERY.md 1.1；README.md 设计目标


**该页想表达的答辩重点**：说明项目为什么采用行为证据链，而不是黑盒评分。


### 第 3 页：项目目标：辅助教师发现课堂信号，而不是监控学生

**页面核心文案**

- 不输出惩罚性排名或纪律评分。

- 不做身份监控；当前 API 使用 student_id 作为时间窗记录编号。

- 不直接判断心理状态，只推理可观察行为对应的代理状态。

- 输出“状态 + 置信度 + 原因 + 证据”，便于教师复核。


**推荐页面布局**：边界声明页：左侧“做什么”，右侧“不做什么”。


**推荐配图或图表**：双栏原则卡片。


**需要引用的项目文件依据**：README.md 设计目标；models/proxy_head.py；api/app.py


**该页想表达的答辩重点**：回应伦理风险：系统是教学辅助工具，教师保留解释权。


### 第 4 页：总体架构：从视频输入到可解释状态输出

**页面核心文案**

- 当前链路：视频/图片 → YOLOv8 检测 → 行为序列 → 时间窗聚合 → 状态推理 → API 输出。

- `infer.py` 输出稳定检测 JSON：class_id、class_name、label、confidence、bbox_xyxy。

- `api/app.py` 提供 /infer、/infer/batch、/aggregate/timeline、/rules。

- `ProxyStateEngine` 是当前 API 已接入的解释性推理路径。


**推荐页面布局**：横向流程图 + 证据文件脚注。


**推荐配图或图表**：architecture_flow.png。


**需要引用的项目文件依据**：README.md；infer.py；api/app.py；models/proxy_head.py


**该页想表达的答辩重点**：展示端到端闭环，但只展示仓库当前已存在的路径。


### 第 5 页：技术栈与模块分工：当前仓库已实现的部分

**页面核心文案**

- 后端接口：FastAPI、Pydantic、PyYAML、pytest。

- 视觉流程：Ultralytics YOLOv8、OpenCV、训练/推理脚本。

- 模型代码：PyTorch、CSL-PMNet、行为序列编码、时序记忆、多任务头。

- 当前未包含：DESIGN.md、src/services/dashboard.ts、Vue 前端目录。


**推荐页面布局**：四象限模块分工，最后一格写当前边界。


**推荐配图或图表**：技术栈卡片。


**需要引用的项目文件依据**：requirements.txt；api/app.py；models/csl_pmnet.py；仓库文件扫描


**该页想表达的答辩重点**：诚实区分已实现模块和不存在文件，避免答辩被追问击穿。


### 第 6 页：行为识别层：先识别课堂行为，不直接判断“专注度”

**页面核心文案**

- 当前统一行为标签包含 read、write、lookup、raise_hand、turn_head、stand、discuss、sleep、phone、head_down 等。

- SCB-HF YOLO 子集当前使用 6 类：raise_hand、read、write、discuss、head_down、turn_head。

- 检测输出字段包含 label、confidence、bbox_xyxy。

- 行为只是可观察证据，不等于学习心理状态。


**推荐页面布局**：左侧检测样例图，右侧标签与输出字段。


**推荐配图或图表**：runs/detect/local_scb_hf_once/val_batch0_pred.jpg。


**需要引用的项目文件依据**：data/action_ontology.json；README.md；infer.py；本地 runs/detect 输出


**该页想表达的答辩重点**：把行为识别和状态推理拆开讲，避免“模型看出心理”的误解。


### 第 7 页：状态推理层：ProxyStateEngine 的可解释规则判断

**页面核心文案**

- 四类代理状态：active_engaged、passive_engaged、suspected_distracted、suspected_fatigued。

- 规则文件定义 positive_features、negative_features、min_score、hard_triggers、hard_blocks。

- 同一时间窗内按行为时长、次数与比例计算特征。

- 当规则竞争接近或信号冲突时，reasons 会保留解释说明。


**推荐页面布局**：流程图 + 四状态卡片。


**推荐配图或图表**：state_inference_flow.png。


**需要引用的项目文件依据**：rules/proxy_rules.yaml；models/proxy_head.py；README.md


**该页想表达的答辩重点**：强调可解释规则：不是黑盒判断，能看到触发和阻断条件。


### 第 8 页：可解释性设计：每个判断都能追溯到证据

**页面核心文案**

- API 返回 state_scores，展示四类状态得分。

- normalized_features 展示时间窗归一化后的行为比例。

- triggered_rules 与 blocked_rules 记录规则触发/阻断。

- reasons 与 evidence 用于复核“为什么这样判断”。


**推荐页面布局**：左右 JSON 面板：输入汇总与规则解释。


**推荐配图或图表**：explainability_panel.png。


**需要引用的项目文件依据**：api/app.py；models/proxy_head.py；examples/infer_single.json


**该页想表达的答辩重点**：这页是答辩核心卖点：可解释而非只给分。


### 第 9 页：当前可用输出：API 与可解释报告数据

**页面核心文案**

- 当前仓库没有已实现 Web Dashboard，因此本页只展示可运行 API 输出。

- /infer：单条行为序列推理；/infer/batch：批量推理。

- /aggregate/timeline：同一学生多个时间窗状态分布与提示。

- /rules：返回状态列表、监测特征、行为到状态映射。


**推荐页面布局**：接口卡片 + 输出字段条。


**推荐配图或图表**：api_panel.png。


**需要引用的项目文件依据**：api/app.py；tests/test_api.py；DELIVERY.md 当前限制


**该页想表达的答辩重点**：把“教师端展示”改成当前真实交付：API 可解释数据层。


### 第 10 页：CSL-PMNet：仓库中已存在的时序多任务模型代码

**页面核心文案**

- 模型由 ActionSequenceEncoder、TemporalMemoryEncoder、LearnablePrototypeBank 和多任务头组成。

- 输入包含 action_ids、durations、confidences、mask。

- 输出包含 micro、semantic、state、trend、prototype logits 与 sequence_embedding。

- `tools/fuse_yolo_csl_pmnet.py` 可将跟踪检测帧聚合为 CSL-PMNet action windows。


**推荐页面布局**：规则轨与模型轨双栏图。


**推荐配图或图表**：dual_track.png。


**需要引用的项目文件依据**：models/csl_pmnet.py；models/model_outputs.py；tools/fuse_yolo_csl_pmnet.py


**该页想表达的答辩重点**：说明模型代码真实存在，但不夸大其线上效果。


### 第 11 页：数据与训练现状：已有流程与一次本地评估证据

**页面核心文案**

- TRAINING_SUMMARY.md 记录：youku_frames_v2 2,520 帧可用但需标注；SAV 339 视频需提取与标注；SCB-dataset 原始状态需下载。

- 当前仓库已有 data/scb_hf_yolo 数据与 local_scb_hf_once 检测训练输出。

- 一次本地评估：Precision 0.1443、Recall 0.2894、mAP50 0.1226、mAP50-95 0.0679。

- 这些指标说明流程已跑通，但效果仍处早期验证阶段，不能宣称成熟可用。


**推荐页面布局**：左侧数据现状，右侧指标柱状图。


**推荐配图或图表**：metrics_chart.png。


**需要引用的项目文件依据**：TRAINING_SUMMARY.md；runs/detect/local_scb_hf_once/evaluation/evaluation_report.md


**该页想表达的答辩重点**：诚实汇报训练现状：有证据、有不足，不虚构精度。


### 第 12 页：创新点与当前边界：答辩结论

**页面核心文案**

- 创新点一：行为证据链，把视觉检测结果转成可复核的状态依据。

- 创新点二：规则/模型双轨，当前 API 使用可解释规则，模型代码支持时序多任务表达。

- 创新点三：输出字段面向教学复核，而不是惩罚性评分。

- 当前边界：未包含 DESIGN.md 与 Vue Dashboard；真实课堂标注、持续评估、隐私流程仍未形成完整闭环。


**推荐页面布局**：三创新点 + 当前边界底栏。


**推荐配图或图表**：结论卡片。


**需要引用的项目文件依据**：README.md；DELIVERY.md；仓库文件扫描；evaluation_report.md


**该页想表达的答辩重点**：收束答辩：亮点明确，边界坦诚。



## 第三部分：每页答辩讲稿

### 第 1 页讲稿

各位老师好，我们的项目叫 AIseeing，定位是课堂行为识别与可解释学习状态分析系统。这里我先强调边界：它不是用来监控学生，也不是给学生做惩罚性打分，而是把课堂中的可观察行为整理成教师可以复核的课堂信号。当前仓库已经形成行为检测、规则推理、API 输出和 CSL-PMNet 模型代码四个部分。


### 第 2 页讲稿

这个项目要解决的核心问题，是课堂观察很难同时做到持续、客观和可解释。教师在讲课时很难持续关注全班每个学生；同时，一个单帧行为也不能直接等同于学习状态。所以我们没有做一个黑盒专注度分数，而是把行为放到时间窗里，用证据链说明为什么得到某个代理状态。


### 第 3 页讲稿

我们的目标是辅助教师发现课堂信号，而不是监控学生。系统当前输出的是行为、状态、置信度和原因，教师可以据此复核课堂情况。我们不会说系统直接判断学生心理，也不会把结果用于惩罚性排序。API 里的 student_id 是记录编号，用来组织时间窗数据，不代表系统做身份监控。


### 第 4 页讲稿

整体架构可以从左到右理解：输入是课堂图片或视频帧，YOLOv8 负责检测可观察行为，随后按学生和时间窗形成行为序列，再交给 ProxyStateEngine 做规则推理。最终通过 FastAPI 输出状态、置信度和解释字段。README 中也明确写了 detect、track、window、infer、aggregate 这条链路。


### 第 5 页讲稿

从模块分工看，后端是 FastAPI、Pydantic、PyYAML 和 pytest；视觉部分使用 Ultralytics YOLOv8 和 OpenCV；模型代码使用 PyTorch，包含 CSL-PMNet。这里我也如实说明，当前仓库没有 DESIGN.md，也没有 Vue 前端目录或 src/services/dashboard.ts，所以本版答辩不把 Dashboard 作为已完成模块展示。


### 第 6 页讲稿

行为识别层只识别可观察行为，比如阅读、书写、举手、讨论、低头、扭头等。这里展示的是仓库 runs 目录里的真实 YOLO 输出样例，可以看到检测框、类别和置信度。我们强调，行为标签只是证据，不等于学生心理状态，后面还需要时间窗和规则推理。


### 第 7 页讲稿

状态推理层由 ProxyStateEngine 完成。规则文件中定义了 active_engaged、passive_engaged、suspected_distracted、suspected_fatigued 四类代理状态。每个状态都有正向特征、负向特征、最小分数、硬触发和硬阻断条件，所以它不是单一 if-else，而是带解释的评分规则。


### 第 8 页讲稿

可解释性是这个项目最重要的答辩点。API 返回的不只是 state，还包括 state_scores、normalized_features、triggered_rules、blocked_rules、reasons 和 evidence。比如示例输入里 turn_head 出现 3 次，规则会记录 turn_head_count 的触发原因，最终说明为什么判断为 suspected_distracted。


### 第 9 页讲稿

由于当前仓库还没有前端 Dashboard，本页展示当前真实可用的输出层：FastAPI 接口。/infer 支持单条推理，/infer/batch 支持批量记录，/aggregate/timeline 汇总时间窗状态分布，/rules 返回当前规则摘要。这些接口就是当前答辩可展示的教师侧数据能力。


### 第 10 页讲稿

CSL-PMNet 是仓库中已经存在的 PyTorch 模型代码。它把行为序列编码器、时序记忆编码器、可学习原型库和多任务头组合起来，输出微行为、语义行为、课堂状态和趋势等 logits。我们不会夸大它的实际效果，只说明它在代码层面已经实现，并且有 fuse 工具把检测帧聚合成模型窗口。


### 第 11 页讲稿

训练现状要诚实说明。TRAINING_SUMMARY 里写到 Youku 帧和 SAV 视频仍需要标注；仓库中也有本地 SCB-HF YOLO 数据和一次 local_scb_hf_once 训练评估。这个评估的 precision、recall 和 mAP 都还比较低，说明流程已经跑通，但不能宣称已经达到成熟课堂应用效果。


### 第 12 页讲稿

最后总结一下创新点：第一是行为证据链，第二是规则与模型双轨，第三是教师可复核的解释输出。当前边界也很清楚：仓库还没有前端 Dashboard，真实课堂标注、持续评估和隐私流程也没有形成完整闭环。因此本项目当前最适合被表述为一个可解释课堂行为分析原型，而不是成熟商用系统。



## 第四部分：3 分钟答辩稿

各位老师好，我们的项目是 AIseeing：课堂行为识别与可解释学习状态分析系统。它的定位不是监控学生，也不是给学生做惩罚性评分，而是通过视觉行为识别和状态推理，辅助教师理解课堂参与信号。

这个项目的出发点是：教师在课堂上很难持续观察全班每个学生，而且单个行为并不能直接等于学习状态。如果系统只输出一个“专注度分数”，老师也很难知道这个分数从何而来。因此我们采用两阶段设计：第一阶段先识别可观察行为，比如阅读、书写、举手、讨论、扭头、低头等；第二阶段再把时间窗内的行为证据交给规则引擎，推理出代理状态。

当前仓库已经实现了 YOLOv8 行为检测流程、ProxyStateEngine 规则式状态推理、FastAPI 接口，以及 CSL-PMNet 时序多任务模型代码。FastAPI 中的 /infer 可以返回 state、confidence、state_scores、normalized_features、triggered_rules、blocked_rules、reasons 和 evidence。也就是说，系统不仅告诉我们当前状态是什么，还告诉我们为什么这样判断。

以示例输入为例，同一时间窗内 turn_head 出现 3 次，同时有 lookup 和 write，规则引擎会计算行为次数、持续时长和比例，最后输出 suspected_distracted，并在 triggered_rules 和 reasons 中保留触发依据。这个过程强调的是可观察证据，而不是直接判断学生心理。

关于训练现状，我们也如实说明：仓库中已有 SCB-HF YOLO 数据和一次本地训练评估，流程已经跑通，但 precision、recall、mAP 仍偏低；Youku 帧和 SAV 视频也仍涉及标注工作。因此当前项目更准确的定位是一个可解释课堂行为分析原型，而不是成熟的真实课堂应用系统。

总结来说，AIseeing 的创新点在于：行为证据链、规则/模型双轨，以及面向教师复核的解释输出。它帮助教师理解课堂信号，同时保留教师的最终判断权。谢谢各位老师。


## 第五部分：5 分钟答辩稿

各位老师好，我们汇报的项目是 AIseeing：课堂行为识别与可解释学习状态分析系统。项目的核心定位是：通过视觉行为识别和状态推理，辅助教师理解课堂参与情况。这里先明确边界：它不是学生监控系统，也不直接判断学生心理，更不是惩罚性评分工具。

我们选择这个题目，是因为传统课堂观察存在三个困难。第一，教师很难在讲课同时持续观察全班每个学生；第二，单帧行为不能直接等于学习状态，比如低头可能是在书写，也可能是困倦；第三，单一专注度分数很难解释，不利于教师复核。所以我们的设计目标不是输出一个黑盒分数，而是输出“可观察行为、代理状态、判断依据”。

系统当前链路可以概括为六步：视频或图片输入，YOLOv8 检测行为，形成学生行为序列，按时间窗聚合，规则引擎推理代理状态，最后通过 FastAPI 输出。infer.py 中检测 JSON 包含 class_id、class_name、label、confidence 和 bbox_xyxy；api/app.py 中提供 /infer、/infer/batch、/aggregate/timeline 和 /rules 接口。

在行为识别层，系统只识别可观察行为。项目的统一标签体系包含 read、write、lookup、raise_hand、turn_head、stand、discuss、sleep、phone、head_down 等；当前 SCB-HF YOLO 子集使用 raise_hand、read、write、discuss、head_down、turn_head 六类。这些行为本身并不等于学习状态，而是后续推理的证据。

状态推理层由 ProxyStateEngine 完成。规则文件 proxy_rules.yaml 定义四类代理状态：active_engaged、passive_engaged、suspected_distracted、suspected_fatigued。每个状态都有 positive_features、negative_features、min_score、hard_triggers 和 hard_blocks。比如 turn_head_count 大于等于 3 会触发 suspected_distracted 的硬触发条件；phone_ratio 或 sleep_ratio 也会影响状态评分。

可解释性是我们项目的核心。API 返回字段中有 state_scores，能看到四类状态的得分；normalized_features 能看到行为比例；triggered_rules 和 blocked_rules 能看到规则触发与阻断；reasons 和 evidence 能解释最终结论。以示例输入为例，turn_head 出现三次，系统输出 suspected_distracted，同时给出“turn_head_count 和 action_switches 是关键证据”的原因。

代码层面，仓库还包含 CSL-PMNet 模型。这个模型由行为序列编码器、时序记忆编码器、可学习原型库和多任务头组成，输出微行为、语义行为、课堂状态和趋势。我们在答辩中不会夸大它的效果，只说明它是当前仓库已经实现的模型代码路径；如果没有可信 checkpoint，当前 API 仍以规则引擎作为解释性推理路径。

最后说明训练现状。TRAINING_SUMMARY 显示，Youku 帧和 SAV 视频仍需要标注；仓库中已有 SCB-HF YOLO 数据和一次 local_scb_hf_once 训练输出。本地评估指标 precision 约 0.1443，recall 约 0.2894，mAP50 约 0.1226，说明流程已经跑通，但效果还处在早期验证阶段，不能宣称成熟部署。

总结来看，本项目的创新点是行为证据链、规则与模型双轨、教师友好的解释字段，以及从检测到 API 的闭环原型。当前边界是仓库没有已实现的 Web Dashboard，真实课堂标注、持续评估和隐私流程也没有完整闭环。我们认为 AIseeing 当前最适合定位为一个可解释课堂行为分析原型。谢谢各位老师。


## 第六部分：老师可能提问与回答

**Q1：这个系统是不是在监控学生？**  
A：不是。我们的答辩口径是辅助教师理解课堂信号。系统当前处理的是行为事件和时间窗状态，不做惩罚性排名，也不直接给学生贴心理标签。

**Q2：为什么不直接输出专注度分数？**  
A：单一分数不可解释，也容易被误用。当前设计输出行为、状态、置信度、规则触发原因和证据字段，方便教师复核。

**Q3：系统能判断学生心理状态吗？**  
A：不能，也不这样表述。系统只能识别可观察行为，再通过规则或模型推理“代理状态”，例如疑似分心或疑似困倦。

**Q4：Dashboard 做完了吗？**  
A：当前仓库没有 Vue 前端目录，也没有 `src/services/dashboard.ts`，所以本次答辩不把 Dashboard 作为已完成内容展示。当前可展示的是 FastAPI 可解释数据输出。

**Q5：模型效果怎么样？**  
A：仓库中有一次本地 YOLO 检测评估证据，Precision 0.1443、Recall 0.2894、mAP50 0.1226，指标仍偏低。因此我们只说流程跑通，不夸大为成熟效果。

**Q6：规则是不是太主观？**  
A：规则确实依赖人工设定，这是当前边界。但优势是可解释、可调试，适合原型阶段。仓库中也有 CSL-PMNet 模型代码，用于表达时序和多任务建模能力。

**Q7：如果行为检测错了，状态推理会不会错？**  
A：会，所以 API 保留 confidence、triggered_rules、evidence 等字段，目的就是让教师和开发者复核。状态推理不应被当成不可质疑的最终结论。

**Q8：隐私如何处理？**  
A：当前仓库还没有完整隐私流程。本次答辩会明确这是当前边界；系统定位上也应避免身份监控和惩罚性用途。


## 第七部分：项目局限与改进方向

- 当前仓库未包含 DESIGN.md、Vue 前端目录或 `src/services/dashboard.ts`，因此不展示已实现 Dashboard。
- 数据标注仍是瓶颈：TRAINING_SUMMARY.md 记录 Youku 帧与 SAV 视频仍需要标注或提取后标注。
- 当前本地检测评估指标偏低，只能说明流程跑通，不能说明真实课堂效果成熟。
- 状态推理当前主要依赖规则，规则的合理性需要更多真实课堂标注与教师反馈验证。
- 真实课堂隐私边界、授权机制、数据留存策略当前未形成完整工程闭环。
- CSL-PMNet 模型代码已存在，但答辩中不应把它表述为已经完成充分真实评估的部署模型。


## 第八部分：已生成文件

- PPTX：`D:\ai seeing\AIseeing\AIseeing_课堂行为识别答辩PPT.pptx`
- 完整内容 Markdown：`D:\ai seeing\AIseeing\AIseeing_课堂行为识别答辩PPT_完整内容.md`
- 图示素材目录：`D:\ai seeing\AIseeing\output\defense_ppt\assets`
- 架构流程图：`D:\ai seeing\AIseeing\output\defense_ppt\assets\architecture_flow.png`
- 状态推理流程图：`D:\ai seeing\AIseeing\output\defense_ppt\assets\state_inference_flow.png`
- 规则与模型双轨图：`D:\ai seeing\AIseeing\output\defense_ppt\assets\dual_track.png`
