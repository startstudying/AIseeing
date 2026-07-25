"""课堂行为识别推理接口

两阶段设计：
  第一阶段：行为识别 — read / write / lookup / raise_hand / turn_head / stand / discuss
  第二阶段：状态推断 — focused / neutral / distracted / warning
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from models.proxy_head import ProxyStateEngine
from api.agent_routes import router as agent_router


BASE_DIR = Path(__file__).resolve().parent.parent
app = FastAPI(
    title='课堂行为识别 API',
    version='1.0.0',
    description=(
        '两阶段课堂分析接口：'
        '第一阶段识别行为类别（drinking, lecture, play_phone, sleeping, talking, watch_computer, writing），'
        '第二阶段用规则推断学生状态（active_engaged/passive_engaged/suspected_distracted/suspected_fatigued）。'
    ),
)
engine = ProxyStateEngine(BASE_DIR / 'rules' / 'proxy_rules.yaml')
app.include_router(agent_router)


# ------------------------------------------------------------------
# 请求 / 响应模型
# ------------------------------------------------------------------

class ActionEvent(BaseModel):
    """单条行为识别事件"""
    label: str = Field(
        ..., min_length=1,
        description='行为标签: drinking, lecture, play_phone, sleeping, talking, watch_computer, writing（兼容旧标签: read/write/lookup/raise_hand/turn_head/stand/discuss/sleep/phone/head_down）',
        examples=['lecture'],
    )
    duration: float = Field(0.0, ge=0.0, description='持续时长（秒）', examples=[3.5])


class InferenceRequest(BaseModel):
    student_id: int = Field(..., ge=1, examples=[12])
    time_window: str = Field(..., min_length=3, examples=['00:02:10-00:02:30'])
    window_seconds: float = Field(..., gt=0, examples=[20])
    actions: list[ActionEvent] = Field(
        ..., min_length=1,
        description='本时间窗内识别到的行为事件列表',
    )

    model_config = ConfigDict(
        json_schema_extra={
            'examples': [{
                'student_id': 12,
                'time_window': '00:02:10-00:02:30',
                'window_seconds': 20,
                'actions': [
                    {'label': 'lecture',   'duration': 6.0},
                    {'label': 'writing',   'duration': 5.0},
                    {'label': 'talking',   'duration': 0.5},
                ],
            }]
        }
    )


class InferenceResult(BaseModel):
    student_id: int
    time_window: str
    # 第一阶段：行为识别
    detected_behaviors: list[str]
    behavior_durations: dict[str, float]
    behavior_counts: dict[str, int]
    # 第二阶段：状态推断
    state: str
    confidence: float
    state_scores: dict[str, float]
    normalized_features: dict[str, float]
    triggered_rules: dict[str, list[str]]
    blocked_rules: dict[str, list[str]]
    reasons: list[str]
    evidence: dict[str, float | int]


class BatchInferenceRequest(BaseModel):
    records: list[InferenceRequest] = Field(..., min_length=1)

    model_config = ConfigDict(
        json_schema_extra={
            'examples': [{
                'records': [
                    {
                        'student_id': 12,
                        'time_window': '00:02:10-00:02:30',
                        'window_seconds': 20,
                        'actions': [
                            {'label': 'writing', 'duration': 7.1},
                            {'label': 'lecture', 'duration': 6.3},
                        ],
                    },
                    {
                        'student_id': 18,
                        'time_window': '00:02:10-00:02:30',
                        'window_seconds': 20,
                        'actions': [
                            {'label': 'turn_head', 'duration': 1.0},
                            {'label': 'turn_head', 'duration': 1.1},
                            {'label': 'turn_head', 'duration': 1.2},
                            {'label': 'lookup',    'duration': 2.0},
                        ],
                    },
                ]
            }]
        }
    )


class BatchInferenceResponse(BaseModel):
    total: int
    records: list[InferenceResult]


class TimelineWindowResult(BaseModel):
    student_id: int = Field(..., ge=1)
    time_window: str = Field(..., min_length=3)
    window_seconds: float = Field(..., gt=0)
    state: str = Field(
        ...,
        description='单窗推断状态: focused / neutral / distracted / warning',
        examples=['focused'],
    )
    confidence: float = Field(..., ge=0.0, le=1.0)


class TimelineAggregateRequest(BaseModel):
    results: list[TimelineWindowResult] = Field(..., min_length=1)

    @model_validator(mode='after')
    def check_same_student(self) -> 'TimelineAggregateRequest':
        ids = {item.student_id for item in self.results}
        if len(ids) != 1:
            raise ValueError('results 中必须全部是同一个 student_id 的时间窗结果')
        return self

    model_config = ConfigDict(
        json_schema_extra={
            'examples': [{
                'results': [
                    {'student_id': 12, 'time_window': '00:00:00-00:00:20',
                     'window_seconds': 20, 'state': 'focused',    'confidence': 0.88},
                    {'student_id': 12, 'time_window': '00:00:20-00:00:40',
                     'window_seconds': 20, 'state': 'distracted', 'confidence': 0.74},
                    {'student_id': 12, 'time_window': '00:00:40-00:01:00',
                     'window_seconds': 20, 'state': 'warning',    'confidence': 0.80},
                ]
            }]
        }
    )


class TimelineAggregateResponse(BaseModel):
    student_id: int
    total_windows: int
    state_distribution: dict[str, float]
    average_confidence: float
    duration_by_state: dict[str, float]
    risk_hints: list[str]


class RuleSummaryResponse(BaseModel):
    states: list[str]
    monitored_features: list[str]
    trigger_features_by_state: dict[str, list[str]]
    behavior_to_state: dict[str, str]


# ------------------------------------------------------------------
# 错误处理
# ------------------------------------------------------------------

@app.exception_handler(RequestValidationError)
def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    errors = []
    for err in exc.errors():
        loc_parts = [str(p) for p in err.get('loc', []) if p != 'body']
        field = '.'.join(loc_parts) if loc_parts else 'body'
        errors.append({'field': field, 'message': err.get('msg', 'invalid input')})
    return JSONResponse(
        status_code=422,
        content={'message': '请求参数校验失败', 'errors': errors},
    )


# ------------------------------------------------------------------
# 内部推理
# ------------------------------------------------------------------

def _infer_single(req: InferenceRequest) -> InferenceResult:
    decision = engine.infer([a.model_dump() for a in req.actions], req.window_seconds)
    return InferenceResult(
        student_id=req.student_id,
        time_window=req.time_window,
        detected_behaviors=decision.detected_behaviors,
        behavior_durations=decision.behavior_durations,
        behavior_counts=decision.behavior_counts,
        state=decision.state,
        confidence=decision.confidence,
        state_scores=decision.state_scores,
        normalized_features=decision.normalized_features,
        triggered_rules=decision.triggered_rules,
        blocked_rules=decision.blocked_rules,
        reasons=decision.reasons,
        evidence=decision.evidence,
    )


# ------------------------------------------------------------------
# 路由
# ------------------------------------------------------------------

@app.get('/health')
def health() -> dict[str, str]:
    return {'status': 'ok'}


@app.post(
    '/infer',
    response_model=InferenceResult,
    summary='单条行为推理',
    description=(
        '输入一个学生在某时间窗内的行为事件列表，'
        '返回行为识别结果和推断状态（active_engaged/passive_engaged/suspected_distracted/suspected_fatigued）。'
    ),
)
def infer(req: InferenceRequest) -> InferenceResult:
    return _infer_single(req)


@app.post(
    '/infer/batch',
    response_model=BatchInferenceResponse,
    summary='批量行为推理',
)
def infer_batch(req: BatchInferenceRequest) -> BatchInferenceResponse:
    records = [_infer_single(r) for r in req.records]
    return BatchInferenceResponse(total=len(records), records=records)


@app.post(
    '/aggregate/timeline',
    response_model=TimelineAggregateResponse,
    summary='时间轴状态聚合',
    description='聚合同一学生多个时间窗的状态推断结果，输出状态分布与风险提示。',
)
def aggregate_timeline(req: TimelineAggregateRequest) -> TimelineAggregateResponse:
    if not req.results:
        raise HTTPException(status_code=400, detail='results 不能为空')

    student_id = req.results[0].student_id
    total_windows = len(req.results)
    counts: dict[str, int] = {}
    duration_by_state: dict[str, float] = {}
    confidence_sum = 0.0

    for item in req.results:
        counts[item.state] = counts.get(item.state, 0) + 1
        duration_by_state[item.state] = duration_by_state.get(item.state, 0.0) + item.window_seconds
        confidence_sum += item.confidence

    state_distribution = {
        state: round(count / total_windows, 4)
        for state, count in sorted(counts.items())
    }
    average_confidence = round(confidence_sum / total_windows, 4)

    distracted_ratio = state_distribution.get('distracted', 0.0)
    warning_ratio    = state_distribution.get('warning', 0.0)
    focused_ratio    = state_distribution.get('focused', 0.0)

    risk_hints: list[str] = []
    if distracted_ratio >= 0.4:
        risk_hints.append('疑似分心（distracted）占比较高，建议关注学生注意力。')
    if warning_ratio >= 0.2:
        risk_hints.append('出现站立/离座（warning）行为，建议及时干预。')
    if focused_ratio < 0.3 and average_confidence >= 0.6:
        risk_hints.append('专注（focused）占比偏低，课堂参与度不足。')
    if average_confidence < 0.60:
        risk_hints.append('整体置信度偏低，建议补充更稳定的行为识别输入。')
    if not risk_hints:
        risk_hints.append('状态整体稳定，未发现显著风险。')

    return TimelineAggregateResponse(
        student_id=student_id,
        total_windows=total_windows,
        state_distribution=state_distribution,
        average_confidence=average_confidence,
        duration_by_state={k: round(v, 3) for k, v in sorted(duration_by_state.items())},
        risk_hints=risk_hints,
    )


@app.get(
    '/rules',
    response_model=RuleSummaryResponse,
    summary='查看推断规则摘要',
)
def get_rules() -> RuleSummaryResponse:
    states = engine.rules.get('states', {})
    if not states:
        raise HTTPException(status_code=500, detail='规则配置不可用')

    trigger_features_by_state: dict[str, list[str]] = {}
    monitored_features: set[str] = set()

    for state_name, state_rule in states.items():
        pos_keys     = list(state_rule.get('positive_features', {}).keys())
        neg_keys     = list(state_rule.get('negative_features', {}).keys())
        trigger_keys = [c.get('feature') for c in state_rule.get('hard_triggers', []) if c.get('feature')]
        block_keys   = [c.get('feature') for c in state_rule.get('hard_blocks', [])   if c.get('feature')]
        merged = sorted(set(pos_keys + neg_keys + trigger_keys + block_keys))
        trigger_features_by_state[state_name] = merged
        monitored_features.update(merged)

    # 行为 -> 状态映射（来自 proxy_head.py）
    from models.proxy_head import BEHAVIOR_STATE_MAP

    return RuleSummaryResponse(
        states=sorted(states.keys()),
        monitored_features=sorted(monitored_features),
        trigger_features_by_state=trigger_features_by_state,
        behavior_to_state=BEHAVIOR_STATE_MAP,
    )
