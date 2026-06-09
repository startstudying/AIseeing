"""CSL-PMNet 前向传播测试

覆盖场景：
  - ActionSequenceEncoder 输出形状正确 [B, T, H]
  - ActionSequenceEncoder 能处理不同序列长度 T
  - ActionSequenceEncoder mask 参数不报错
  - TemporalMemoryEncoder 输出形状正确
  - TemporalMemoryEncoder 对序列顺序敏感
  - TemporalMemoryEncoder mask 处理正确
"""
from __future__ import annotations

import torch
import torch.nn as nn

from models.action_sequence_encoder import ActionSequenceEncoder
from models.classroom_prototypes import DEFAULT_PROTOTYPES, prototype_target_matrix
from models.model_outputs import (
    ACTION_LABELS,
    CLASSROOM_STATES,
    MICRO_ACTIONS,
    SEMANTIC_BEHAVIORS,
    TRENDS,
)
from models.multitask_heads import (
    MultiLabelMicroActionHead,
    SemanticBehaviorHead,
    StateHead,
    TrendHead,
)
from models.prototype_bank import LearnablePrototypeBank
from models.temporal_memory_encoder import TemporalMemoryEncoder


# ======================================================================
# ActionSequenceEncoder 形状测试
# ======================================================================

def test_action_sequence_encoder_shapes() -> None:
    """编码器输出形状应为 [B, T, embed_dim]"""
    B, T = 4, 32
    embed_dim = 128
    num_labels = len(ACTION_LABELS)

    encoder = ActionSequenceEncoder(
        embed_dim=embed_dim,
        num_labels=num_labels,
        max_seq_len=512,
        dropout=0.1,
    )
    encoder.eval()

    action_ids = torch.randint(0, num_labels, (B, T))
    durations = torch.rand(B, T)
    confidences = torch.rand(B, T)
    mask = torch.ones(B, T, dtype=torch.bool)

    out = encoder(action_ids, durations, confidences, mask)

    assert out.shape == (B, T, embed_dim), \
        f'期望 shape ({B}, {T}, {embed_dim})，实际 {out.shape}'


def test_action_sequence_encoder_handles_mask() -> None:
    """编码器应能正确处理全 False mask（不报错）"""
    B, T = 2, 16
    embed_dim = 64
    num_labels = len(ACTION_LABELS)

    encoder = ActionSequenceEncoder(
        embed_dim=embed_dim,
        num_labels=num_labels,
        max_seq_len=512,
        dropout=0.0,
    )
    encoder.eval()

    action_ids = torch.randint(0, num_labels, (B, T))
    durations = torch.rand(B, T)
    confidences = torch.rand(B, T)
    mask = torch.zeros(B, T, dtype=torch.bool)

    # 不应抛出异常
    out = encoder(action_ids, durations, confidences, mask)

    assert out.shape == (B, T, embed_dim)


def test_action_sequence_encoder_different_lengths() -> None:
    """编码器应支持不同的序列长度 T"""
    embed_dim = 64
    num_labels = len(ACTION_LABELS)

    encoder = ActionSequenceEncoder(
        embed_dim=embed_dim,
        num_labels=num_labels,
        max_seq_len=512,
        dropout=0.0,
    )
    encoder.eval()

    for T in [1, 8, 64, 256]:
        B = 2
        action_ids = torch.randint(0, num_labels, (B, T))
        durations = torch.rand(B, T)
        confidences = torch.rand(B, T)
        mask = torch.ones(B, T, dtype=torch.bool)

        out = encoder(action_ids, durations, confidences, mask)

        assert out.shape == (B, T, embed_dim), \
            f'T={T}: 期望 shape ({B}, {T}, {embed_dim})，实际 {out.shape}'


def test_action_sequence_encoder_sanitizes_duration_and_confidence() -> None:
    """编码器应对 duration 做 log 缩放，对 confidence 做 clamp [0,1]"""
    B, T = 2, 8
    embed_dim = 64
    num_labels = len(ACTION_LABELS)

    encoder = ActionSequenceEncoder(
        embed_dim=embed_dim,
        num_labels=num_labels,
        max_seq_len=512,
        dropout=0.0,
    )
    encoder.eval()

    action_ids = torch.randint(0, num_labels, (B, T))
    # 负 duration + 超大 duration
    durations = torch.tensor([[-1.0, 0.0, 5.0, 100.0, 0.5, 2.0, 10.0, 50.0]] * B)
    # 超出 [0,1] 的 confidence
    confidences = torch.tensor([[-0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 0.3, 0.8]] * B)
    mask = torch.ones(B, T, dtype=torch.bool)

    # 不应抛出异常
    out = encoder(action_ids, durations, confidences, mask)

    assert out.shape == (B, T, embed_dim)

    # 验证 duration 被 clamp 和 log 缩放
    with torch.no_grad():
        dur_clamped = torch.clamp(durations, min=0.0)
        dur_log = torch.log1p(dur_clamped)
        # 手动计算预期的 duration_emb
        expected_dur_emb = encoder.duration_proj(dur_log.unsqueeze(-1))
        # 与实际 duration_emb 比较（通过重建 forward 流程）
        conf_clamped = torch.clamp(confidences, min=0.0, max=1.0)
        expected_conf_emb = encoder.confidence_proj(conf_clamped.unsqueeze(-1))

        # 重新计算完整 forward 以比较
        label_emb = encoder.label_embedding(action_ids)
        positions = torch.arange(T, device=action_ids.device).unsqueeze(0).expand(B, T)
        pos_emb = encoder.position_embedding(positions)
        expected_x = label_emb + expected_dur_emb + expected_conf_emb + pos_emb
        expected_x = encoder.layer_norm(expected_x)

        assert torch.allclose(out, expected_x, atol=1e-5), \
            '编码器输出应与手动计算的 log-scaled duration + clamped confidence 一致'


# ======================================================================
# TemporalMemoryEncoder 测试
# ======================================================================

def test_temporal_memory_encoder_shapes() -> None:
    """时序编码器输出形状应正确：sequence_embedding [B, H_out], contextual_tokens [B, T, H_out]"""
    B, T, H = 4, 32, 128

    encoder = TemporalMemoryEncoder(input_dim=H, hidden_dim=H, num_layers=1, dropout=0.1)
    encoder.eval()

    x = torch.randn(B, T, H)
    mask = torch.ones(B, T, dtype=torch.bool)

    seq_emb, ctx_tokens = encoder(x, mask)

    assert seq_emb.shape == (B, H), \
        f'sequence_embedding 期望 shape ({B}, {H})，实际 {seq_emb.shape}'
    assert ctx_tokens.shape == (B, T, H), \
        f'contextual_tokens 期望 shape ({B}, {T}, {H})，实际 {ctx_tokens.shape}'


def test_temporal_memory_encoder_uses_order() -> None:
    """时序编码器应对序列顺序敏感：不同排列应产生不同输出"""
    B, T, H = 2, 16, 64

    encoder = TemporalMemoryEncoder(input_dim=H, hidden_dim=H, num_layers=1, dropout=0.0)
    encoder.eval()

    x = torch.randn(B, T, H)

    # 原始顺序
    seq_emb1, ctx1 = encoder(x)

    # 反转时间步顺序
    x_reversed = x.flip(dims=[1])
    seq_emb2, ctx2 = encoder(x_reversed)

    # 不同排列应产生不同的序列嵌入
    assert not torch.allclose(seq_emb1, seq_emb2, atol=1e-5), \
        '反转序列后 sequence_embedding 应不同（GRU 对顺序敏感）'
    assert not torch.allclose(ctx1, ctx2, atol=1e-5), \
        '反转序列后 contextual_tokens 应不同'


def test_temporal_memory_encoder_mask() -> None:
    """时序编码器应正确处理 mask：被 mask 的位置不影响结果"""
    B, T, H = 2, 16, 64

    encoder = TemporalMemoryEncoder(input_dim=H, hidden_dim=H, num_layers=1, dropout=0.0)
    encoder.eval()

    # 全长序列
    x_full = torch.randn(B, T, H)
    mask_full = torch.ones(B, T, dtype=torch.bool)
    seq_emb_full, ctx_full = encoder(x_full, mask_full)

    # 截断序列：只用前 8 个 token
    x_trunc = x_full[:, :8, :]
    mask_trunc = torch.zeros(B, T, dtype=torch.bool)
    mask_trunc[:, :8] = True
    seq_emb_trunc, ctx_trunc = encoder(x_full, mask_trunc)

    # 截断后的序列嵌入应与只处理前 8 个 token 的结果一致
    encoder.eval()
    seq_emb_8, ctx_8 = encoder(x_trunc)

    # contextual_tokens 的前 8 个时间步应一致
    assert torch.allclose(ctx_trunc[:, :8, :], ctx_8, atol=1e-5), \
        'mask 处理后有效位置的 contextual_tokens 应与无填充时一致'

    # sequence_embedding 应反映最后有效位置（第 8 个 token）
    assert torch.allclose(seq_emb_trunc, seq_emb_8, atol=1e-5), \
        'mask 处理后 sequence_embedding 应取最后有效位置'

    # 全长和截断的序列嵌入应不同（因为最后有效位置不同）
    assert not torch.allclose(seq_emb_full, seq_emb_trunc, atol=1e-5), \
        '全长与截断序列的 sequence_embedding 应不同'


def test_temporal_memory_encoder_all_false_mask_returns_zero_features() -> None:
    """全 False mask 的样本应返回零特征，而非 dummy token 特征"""
    B, T, H = 2, 16, 64

    encoder = TemporalMemoryEncoder(input_dim=H, hidden_dim=H, num_layers=1, dropout=0.0)
    encoder.eval()

    x = torch.randn(B, T, H)
    mask_all_false = torch.zeros(B, T, dtype=torch.bool)

    seq_emb, ctx_tokens = encoder(x, mask_all_false)

    # 全 False mask 的样本 sequence_embedding 应全为零
    assert torch.allclose(seq_emb, torch.zeros_like(seq_emb)), \
        '全 False mask 的 sequence_embedding 应为零向量'

    # 全 False mask 的样本 contextual_tokens 应全为零
    assert torch.allclose(ctx_tokens, torch.zeros_like(ctx_tokens)), \
        '全 False mask 的 contextual_tokens 应为零'


# ======================================================================
# LearnablePrototypeBank 测试
# ======================================================================

def test_learnable_prototype_bank_shapes() -> None:
    """原型库输出形状应为 [B, num_prototypes]"""
    B, H = 4, 128
    num_prototypes = len(DEFAULT_PROTOTYPES)

    bank = LearnablePrototypeBank(embed_dim=H, num_prototypes=num_prototypes)
    bank.eval()

    seq_emb = torch.randn(B, H)
    logits = bank(seq_emb)

    assert logits.shape == (B, num_prototypes), \
        f'期望 shape ({B}, {num_prototypes})，实际 {logits.shape}'


def test_learnable_prototype_bank_is_parameter() -> None:
    """prototypes 应为 nn.Parameter，支持梯度更新"""
    bank = LearnablePrototypeBank(embed_dim=128)

    assert isinstance(bank.prototypes, nn.Parameter), \
        'prototypes 应为 nn.Parameter 类型'

    # 验证 requires_grad 为 True
    assert bank.prototypes.requires_grad, \
        'prototypes 应支持梯度计算'


def test_learnable_prototype_bank_initialization() -> None:
    """原型库应从 prototype_target_matrix 初始化"""
    embed_dim = 128
    num_prototypes = len(DEFAULT_PROTOTYPES)
    micro_dim = len(MICRO_ACTIONS)

    bank = LearnablePrototypeBank(embed_dim=embed_dim, num_prototypes=num_prototypes)

    # 验证原型数量正确
    assert bank.prototypes.shape == (num_prototypes, embed_dim), \
        f'prototypes 期望 shape ({num_prototypes}, {embed_dim})，实际 {bank.prototypes.shape}'

    # 验证投影层输入输出维度正确
    assert bank.prototype_proj.in_features == micro_dim, \
        f'prototype_proj 输入维度应为 {micro_dim}'
    assert bank.prototype_proj.out_features == embed_dim, \
        f'prototype_proj 输出维度应为 {embed_dim}'

    # 验证初始化值来自原型矩阵投影（非随机）
    with torch.no_grad():
        target_matrix = torch.tensor(prototype_target_matrix(), dtype=torch.float32)
        expected = bank.prototype_proj(target_matrix)
    assert torch.allclose(bank.prototypes.data, expected, atol=1e-6), \
        'prototypes 应由 prototype_target_matrix 经投影层初始化'


# ======================================================================
# 多任务 Heads 形状测试
# ======================================================================

def test_multitask_heads_shapes() -> None:
    """四个多任务头输出形状应正确

    验证：
      - micro_logits:    [B, len(MICRO_ACTIONS)]
      - semantic_logits: [B, len(SEMANTIC_BEHAVIORS)]
      - state_logits:    [B, len(CLASSROOM_STATES)]
      - trend_logits:    [B, len(TRENDS)]
    """
    B, T, H = 4, 10, 128

    # 构造输入
    contextual_tokens = torch.randn(B, T, H)
    sequence_embedding = torch.randn(B, H)
    mask = torch.ones(B, T, dtype=torch.bool)

    # 微行为头：接收 contextual_tokens + mask
    micro_head = MultiLabelMicroActionHead(embed_dim=H)
    micro_logits = micro_head(contextual_tokens, mask)
    assert micro_logits.shape == (B, len(MICRO_ACTIONS)), \
        f'micro_logits 期望 shape ({B}, {len(MICRO_ACTIONS)})，实际 {micro_logits.shape}'

    # 语义行为头：接收 sequence_embedding
    semantic_head = SemanticBehaviorHead(embed_dim=H)
    semantic_logits = semantic_head(sequence_embedding)
    assert semantic_logits.shape == (B, len(SEMANTIC_BEHAVIORS)), \
        f'semantic_logits 期望 shape ({B}, {len(SEMANTIC_BEHAVIORS)})，实际 {semantic_logits.shape}'

    # 课堂状态头：接收 sequence_embedding
    state_head = StateHead(embed_dim=H)
    state_logits = state_head(sequence_embedding)
    assert state_logits.shape == (B, len(CLASSROOM_STATES)), \
        f'state_logits 期望 shape ({B}, {len(CLASSROOM_STATES)})，实际 {state_logits.shape}'

    # 趋势头：接收 sequence_embedding
    trend_head = TrendHead(embed_dim=H)
    trend_logits = trend_head(sequence_embedding)
    assert trend_logits.shape == (B, len(TRENDS)), \
        f'trend_logits 期望 shape ({B}, {len(TRENDS)})，实际 {trend_logits.shape}'


# ======================================================================
# CSLPMNet 完整前向传播测试
# ======================================================================

from models.csl_pmnet import CSLPMNet
from models.model_outputs import CSLPMNetBatchOutput, CSLPMNetPrediction


def test_csl_pmnet_forward_outputs_all_tasks() -> None:
    """CSLPMNet 前向传播应输出所有 6 个字段，形状正确

    验证：
      - micro_logits:     [B, len(MICRO_ACTIONS)]
      - semantic_logits:  [B, len(SEMANTIC_BEHAVIORS)]
      - state_logits:     [B, len(CLASSROOM_STATES)]
      - trend_logits:     [B, len(TRENDS)]
      - prototype_logits: [B, num_prototypes]
      - sequence_embedding: [B, hidden_dim]
    """
    B, T = 4, 32
    embed_dim = 128
    hidden_dim = 128
    num_labels = len(ACTION_LABELS)

    model = CSLPMNet(embed_dim=embed_dim, hidden_dim=hidden_dim, dropout=0.1)
    model.eval()

    batch = {
        'action_ids': torch.randint(0, num_labels, (B, T)),
        'durations': torch.rand(B, T),
        'confidences': torch.rand(B, T),
        'mask': torch.ones(B, T, dtype=torch.bool),
    }

    with torch.no_grad():
        output = model(batch)

    # 输出类型检查
    assert isinstance(output, CSLPMNetBatchOutput), \
        f'输出应为 CSLPMNetBatchOutput，实际 {type(output)}'

    # 微行为 logits 形状
    assert output.micro_logits.shape == (B, len(MICRO_ACTIONS)), \
        f'micro_logits 期望 ({B}, {len(MICRO_ACTIONS)})，实际 {output.micro_logits.shape}'

    # 语义行为 logits 形状
    assert output.semantic_logits.shape == (B, len(SEMANTIC_BEHAVIORS)), \
        f'semantic_logits 期望 ({B}, {len(SEMANTIC_BEHAVIORS)})，实际 {output.semantic_logits.shape}'

    # 课堂状态 logits 形状
    assert output.state_logits.shape == (B, len(CLASSROOM_STATES)), \
        f'state_logits 期望 ({B}, {len(CLASSROOM_STATES)})，实际 {output.state_logits.shape}'

    # 趋势 logits 形状
    assert output.trend_logits.shape == (B, len(TRENDS)), \
        f'trend_logits 期望 ({B}, {len(TRENDS)})，实际 {output.trend_logits.shape}'

    # 原型 logits 形状
    num_prototypes = model.prototype_bank.num_prototypes
    assert output.prototype_logits.shape == (B, num_prototypes), \
        f'prototype_logits 期望 ({B}, {num_prototypes})，实际 {output.prototype_logits.shape}'

    # 序列嵌入形状
    assert output.sequence_embedding.shape == (B, hidden_dim), \
        f'sequence_embedding 期望 ({B}, {hidden_dim})，实际 {output.sequence_embedding.shape}'


def test_csl_pmnet_forward_cpu() -> None:
    """CSLPMNet 应在 CPU 上正常运行，无需 GPU"""
    B, T = 2, 16
    num_labels = len(ACTION_LABELS)

    model = CSLPMNet(embed_dim=64, hidden_dim=64, dropout=0.0)
    model.eval()

    batch = {
        'action_ids': torch.randint(0, num_labels, (B, T)),
        'durations': torch.rand(B, T),
        'confidences': torch.rand(B, T),
        'mask': torch.ones(B, T, dtype=torch.bool),
    }

    # 确保在 CPU 上
    assert next(model.parameters()).device.type == 'cpu', '模型应在 CPU 上'

    with torch.no_grad():
        output = model(batch)

    # 所有输出张量应在 CPU 上
    for field in ('micro_logits', 'semantic_logits', 'state_logits',
                  'trend_logits', 'prototype_logits', 'sequence_embedding'):
        tensor = getattr(output, field)
        assert tensor.device.type == 'cpu', \
            f'{field} 应在 CPU 上，实际 {tensor.device}'


def test_csl_pmnet_batch_output_is_frozen() -> None:
    """CSLPMNetBatchOutput 为 frozen dataclass，不应允许属性赋值"""
    B = 2
    output = CSLPMNetBatchOutput(
        micro_logits=torch.zeros(B, len(MICRO_ACTIONS)),
        semantic_logits=torch.zeros(B, len(SEMANTIC_BEHAVIORS)),
        state_logits=torch.zeros(B, len(CLASSROOM_STATES)),
        trend_logits=torch.zeros(B, len(TRENDS)),
        prototype_logits=torch.zeros(B, 4),
        sequence_embedding=torch.zeros(B, 64),
    )

    # frozen dataclass 应抛出 FrozenInstanceError
    try:
        output.micro_logits = torch.zeros(B, len(MICRO_ACTIONS))
        assert False, 'frozen dataclass 不应允许属性赋值'
    except AttributeError:
        pass


# ======================================================================
# CSLPMNet.predict 测试
# ======================================================================

def test_csl_pmnet_predict_returns_readable_result() -> None:
    """predict 应返回 CSLPMNetPrediction，字段类型和范围正确"""
    model = CSLPMNet(embed_dim=64, hidden_dim=64, dropout=0.0)

    actions = [
        {"label": "read", "duration": 5.0, "confidence": 0.9},
        {"label": "write", "duration": 3.0, "confidence": 0.85},
        {"label": "raise_hand", "duration": 1.0, "confidence": 0.7},
    ]

    result = model.predict(actions, window_seconds=20.0)

    # 返回类型
    assert isinstance(result, CSLPMNetPrediction), \
        f'predict 应返回 CSLPMNetPrediction，实际 {type(result)}'

    # state 属于 CLASSROOM_STATES
    assert result.state in CLASSROOM_STATES, \
        f'state 应属于 CLASSROOM_STATES，实际 {result.state}'

    # state_confidence 范围 [0, 1]
    assert 0.0 <= result.state_confidence <= 1.0, \
        f'state_confidence 应在 [0,1]，实际 {result.state_confidence}'

    # micro_behaviors 是字符串列表，元素属于 MICRO_ACTIONS
    assert isinstance(result.micro_behaviors, list), \
        'micro_behaviors 应为列表'
    for mb in result.micro_behaviors:
        assert mb in MICRO_ACTIONS, \
            f'micro_behavior "{mb}" 应属于 MICRO_ACTIONS'

    # semantic_behavior 属于 SEMANTIC_BEHAVIORS
    assert result.semantic_behavior in SEMANTIC_BEHAVIORS, \
        f'semantic_behavior 应属于 SEMANTIC_BEHAVIORS，实际 {result.semantic_behavior}'

    # trend 属于 TRENDS
    assert result.trend in TRENDS, \
        f'trend 应属于 TRENDS，实际 {result.trend}'

    # evidence 是 dict
    assert isinstance(result.evidence, dict), \
        f'evidence 应为 dict，实际 {type(result.evidence)}'
    assert result.evidence['total_actions'] == 3
    assert result.evidence['window_seconds'] == 20.0

    # all_logits 包含 4 个头
    assert set(result.all_logits.keys()) == {'state', 'micro', 'semantic', 'trend'}, \
        f'all_logits 应包含 state/micro/semantic/trend，实际 {result.all_logits.keys()}'
    assert len(result.all_logits['state']) == len(CLASSROOM_STATES)
    assert len(result.all_logits['micro']) == len(MICRO_ACTIONS)
    assert len(result.all_logits['semantic']) == len(SEMANTIC_BEHAVIORS)
    assert len(result.all_logits['trend']) == len(TRENDS)


def test_csl_pmnet_predict_empty_actions() -> None:
    """predict 应处理空 actions 列表而不报错"""
    model = CSLPMNet(embed_dim=64, hidden_dim=64, dropout=0.0)

    result = model.predict([], window_seconds=10.0)

    assert isinstance(result, CSLPMNetPrediction)
    assert result.state in CLASSROOM_STATES
    assert result.evidence['total_actions'] == 0


def test_csl_pmnet_predict_unknown_labels() -> None:
    """predict 应处理未知标签而不报错（映射为 index 0）"""
    model = CSLPMNet(embed_dim=64, hidden_dim=64, dropout=0.0)

    actions = [
        {"label": "unknown_action", "duration": 2.0},
        {"label": "read", "duration": 4.0},
    ]

    result = model.predict(actions)

    assert isinstance(result, CSLPMNetPrediction)
    assert result.state in CLASSROOM_STATES
    assert result.evidence['total_actions'] == 2


def test_csl_pmnet_predict_uses_model_device() -> None:
    """predict 应在模型所在设备上创建 tensor"""
    model = CSLPMNet(embed_dim=32, hidden_dim=32, dropout=0.0)
    expected_device = next(model.parameters()).device
    seen_devices: dict[str, torch.device] = {}
    original_forward = model.forward

    def wrapped_forward(batch: dict[str, torch.Tensor]) -> 'CSLPMNetBatchOutput':
        seen_devices['action_ids'] = batch['action_ids'].device
        seen_devices['durations'] = batch['durations'].device
        seen_devices['confidences'] = batch['confidences'].device
        seen_devices['mask'] = batch['mask'].device
        return original_forward(batch)

    model.forward = wrapped_forward  # type: ignore[assignment]
    model.predict([{'label': 'read', 'duration': 1.0, 'confidence': 0.9}])

    assert set(seen_devices.values()) == {expected_device}
