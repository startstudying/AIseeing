"""Phase 2 ablation:Transformer 时序编码器变体测试

验证 TransformerTemporalEncoder 与 GRUTemporalEncoder 同签名、同输出契约,
可在 CSLPMNet 中互换,为 GRU vs Transformer 对照实验提供基础。
"""
from __future__ import annotations

import torch

from models.csl_pmnet import CSLPMNet
from models.model_outputs import (
    ACTION_LABELS,
    CLASSROOM_STATES,
    MICRO_ACTIONS,
    SEMANTIC_BEHAVIORS,
    TRENDS,
)
from models.temporal_memory_encoder import (
    GRUTemporalEncoder,
    TransformerTemporalEncoder,
    build_temporal_encoder,
)


def test_transformer_encoder_output_shapes() -> None:
    B, T, H = 4, 32, 128
    enc = TransformerTemporalEncoder(input_dim=H, hidden_dim=H, num_layers=1, dropout=0.1)
    enc.eval()

    x = torch.randn(B, T, H)
    mask = torch.ones(B, T, dtype=torch.bool)

    seq, ctx = enc(x, mask)

    assert seq.shape == (B, H)
    assert ctx.shape == (B, T, H)


def test_transformer_encoder_handles_all_false_mask_zero_features() -> None:
    """全 False mask 的样本应返回零特征(与 GRU 一致)"""
    B, T, H = 2, 16, 64
    enc = TransformerTemporalEncoder(input_dim=H, hidden_dim=H, dropout=0.0)
    enc.eval()

    x = torch.randn(B, T, H)
    mask_all_false = torch.zeros(B, T, dtype=torch.bool)

    seq, ctx = enc(x, mask_all_false)

    assert torch.allclose(seq, torch.zeros_like(seq))
    assert torch.allclose(ctx, torch.zeros_like(ctx))


def test_transformer_encoder_uses_order() -> None:
    """Transformer 应对序列顺序敏感(有位置编码)"""
    B, T, H = 2, 16, 64
    enc = TransformerTemporalEncoder(input_dim=H, hidden_dim=H, dropout=0.0)
    enc.eval()

    x = torch.randn(B, T, H)
    seq1, _ = enc(x)
    seq2, _ = enc(x.flip(dims=[1]))

    assert not torch.allclose(seq1, seq2, atol=1e-5)


def test_gru_and_transformer_share_signature() -> None:
    """GRU 与 Transformer 同签名、同 output_dim,可互换"""
    B, T, H = 2, 16, 64
    x = torch.randn(B, T, H)
    mask = torch.ones(B, T, dtype=torch.bool)

    gru = GRUTemporalEncoder(input_dim=H, hidden_dim=H, dropout=0.0)
    tf = TransformerTemporalEncoder(input_dim=H, hidden_dim=H, dropout=0.0)
    gru.eval()
    tf.eval()

    gru_seq, gru_ctx = gru(x, mask)
    tf_seq, tf_ctx = tf(x, mask)

    assert gru_seq.shape == tf_seq.shape == (B, H)
    assert gru_ctx.shape == tf_ctx.shape == (B, T, H)


def test_factory_builds_correct_type() -> None:
    assert isinstance(build_temporal_encoder("gru", 64, 64), GRUTemporalEncoder)
    assert isinstance(
        build_temporal_encoder("transformer", 64, 64), TransformerTemporalEncoder
    )
    try:
        build_temporal_encoder("lstm", 64, 64)
        assert False, "未知类型应抛 ValueError"
    except ValueError:
        pass


def test_csl_pmnet_transformer_forward_all_heads() -> None:
    """CSLPMNet 用 transformer 编码器时,所有头形状与 GRU 一致"""
    B, T = 4, 32
    num_labels = len(ACTION_LABELS)

    model = CSLPMNet(
        embed_dim=128, hidden_dim=128, dropout=0.1, temporal_type="transformer"
    )
    model.eval()

    assert isinstance(model.temporal, TransformerTemporalEncoder)

    batch = {
        "action_ids": torch.randint(0, num_labels, (B, T)),
        "durations": torch.rand(B, T),
        "confidences": torch.rand(B, T),
        "mask": torch.ones(B, T, dtype=torch.bool),
    }

    with torch.no_grad():
        out = model(batch)

    assert out.micro_logits.shape == (B, len(MICRO_ACTIONS))
    assert out.semantic_logits.shape == (B, len(SEMANTIC_BEHAVIORS))
    assert out.state_logits.shape == (B, len(CLASSROOM_STATES))
    assert out.trend_logits.shape == (B, len(TRENDS))
    assert out.sequence_embedding.shape == (B, 128)


def test_csl_pmnet_transformer_predict_readable() -> None:
    """transformer 变体的 predict 返回合法 CSLPMNetPrediction"""
    model = CSLPMNet(embed_dim=64, hidden_dim=64, dropout=0.0, temporal_type="transformer")

    actions = [
        {"label": "read", "duration": 5.0, "confidence": 0.9},
        {"label": "write", "duration": 3.0, "confidence": 0.85},
    ]
    result = model.predict(actions, window_seconds=20.0)

    assert result.state in CLASSROOM_STATES
    assert 0.0 <= result.state_confidence <= 1.0
    assert result.trend in TRENDS
    assert result.evidence["total_actions"] == 2


def test_gru_checkpoint_still_loads_after_refactor() -> None:
    """回归:GRU state_dict 键路径不变,旧 checkpoint 仍可加载"""
    model = CSLPMNet(embed_dim=64, hidden_dim=64, dropout=0.0, temporal_type="gru")
    state = model.state_dict()

    # 关键键路径必须存在(temporal.gru.* 而非 temporal.gru_layer.*)
    assert any(k.startswith("temporal.gru.") for k in state.keys())
    assert "temporal.layer_norm.weight" in state
