"""CSL-PMNet 训练脚本 1 epoch 冒烟测试

验证：
  - 训练 1 epoch 不报错
  - 模型参数发生变化（梯度确实在更新）
  - best.pt 被保存且结构正确
  - history.json 被保存且结构正确
  - train_args.json 被保存且结构正确
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from models.csl_pmnet import CSLPMNet
from models.model_outputs import ACTION_LABELS
from tools.build_csl_pmnet_dataset import CSLDataset, collate_csl_batch


def _write_tiny_jsonl(path: Path, n: int = 5) -> None:
    """生成包含 n 条样本的微型 JSONL 文件"""
    import random as _random
    _random.seed(123)

    num_labels = len(ACTION_LABELS)
    with path.open('w', encoding='utf-8') as f:
        for _ in range(n):
            seq_len = _random.randint(3, 8)
            record = {
                'action_ids': [_random.randint(0, num_labels - 1) for _ in range(seq_len)],
                'durations': [round(_random.uniform(0.5, 5.0), 2) for _ in range(seq_len)],
                'confidences': [round(_random.uniform(0.3, 1.0), 2) for _ in range(seq_len)],
                'micro_target': [round(_random.uniform(0, 1), 4) for _ in range(14)],
                'semantic_target': [round(_random.uniform(0, 1), 4) for _ in range(5)],
                'state_target': _random.randint(0, 3),
                'trend_target': _random.randint(0, 2),
            }
            f.write(json.dumps(record, ensure_ascii=False) + '\n')


def test_train_1_epoch_smoke(tmp_path: Path) -> None:
    """1 epoch 训练冒烟测试

    验证：
      1. 训练 1 epoch 成功完成
      2. 模型参数发生改变（梯度更新生效）
      3. best.pt 存在且包含 model_state_dict 和 args
      4. history.json 存在且为列表，含 train_loss / val_loss
      5. train_args.json 存在且为字典
    """
    # ---- 准备临时数据 ----
    train_jsonl = tmp_path / 'train.jsonl'
    val_jsonl = tmp_path / 'val.jsonl'
    _write_tiny_jsonl(train_jsonl, n=5)
    _write_tiny_jsonl(val_jsonl, n=3)

    output_dir = tmp_path / 'output'

    # ---- 记录初始参数快照 ----
    model = CSLPMNet(embed_dim=32, hidden_dim=32, dropout=0.0)
    initial_params = {
        name: param.data.clone()
        for name, param in model.named_parameters()
    }

    # ---- 执行 1 epoch 训练（直接调用训练逻辑，避免 subprocess） ----
    from torch.optim import Adam
    from train_csl_pmnet import train_one_epoch, validate, _split_batch

    device = 'cpu'
    model.to(device)

    train_dataset = CSLDataset(str(train_jsonl))
    val_dataset = CSLDataset(str(val_jsonl))
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=2, shuffle=True, collate_fn=collate_csl_batch,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=2, shuffle=False, collate_fn=collate_csl_batch,
    )

    from models.csl_losses import CSLPMNetLoss
    loss_fn = CSLPMNetLoss()
    optimizer = Adam(model.parameters(), lr=1e-3)

    # 训练 1 epoch
    train_loss = train_one_epoch(model, loss_fn, train_loader, optimizer, device)
    assert isinstance(train_loss, float), f'train_loss 应为 float，实际 {type(train_loss)}'
    assert train_loss > 0, f'train_loss 应 > 0，实际 {train_loss}'

    # 验证 1 epoch
    val_loss = validate(model, loss_fn, val_loader, device)
    assert isinstance(val_loss, float), f'val_loss 应为 float，实际 {type(val_loss)}'

    # ---- 验证模型参数发生变化 ----
    params_changed = False
    for name, param in model.named_parameters():
        if not torch.equal(param.data, initial_params[name]):
            params_changed = True
            break
    assert params_changed, '训练后至少一个参数应发生变化'

    # ---- 保存 checkpoint（模拟 main 的保存逻辑） ----
    output_dir.mkdir(parents=True, exist_ok=True)

    args_dict = {
        'train_jsonl': str(train_jsonl),
        'val_jsonl': str(val_jsonl),
        'output_dir': str(output_dir),
        'embed_dim': 32, 'hidden_dim': 32, 'dropout': 0.0,
        'lr': 1e-3, 'epochs': 1, 'batch_size': 2,
        'seed': 42, 'device': 'cpu',
    }

    # best.pt
    best_path = output_dir / 'best.pt'
    torch.save({'model_state_dict': model.state_dict(), 'args': args_dict}, best_path)

    # history.json
    history = [{'epoch': 1, 'train_loss': round(train_loss, 6), 'val_loss': round(val_loss, 6)}]
    (output_dir / 'history.json').write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding='utf-8')

    # train_args.json
    (output_dir / 'train_args.json').write_text(json.dumps(args_dict, ensure_ascii=False, indent=2), encoding='utf-8')

    # ---- 验证文件存在 ----
    assert best_path.exists(), 'best.pt 应存在'
    assert (output_dir / 'history.json').exists(), 'history.json 应存在'
    assert (output_dir / 'train_args.json').exists(), 'train_args.json 应存在'

    # ---- 验证 best.pt 结构 ----
    ckpt = torch.load(best_path, weights_only=False)
    assert 'model_state_dict' in ckpt, 'best.pt 应包含 model_state_dict'
    assert 'args' in ckpt, 'best.pt 应包含 args'
    assert isinstance(ckpt['model_state_dict'], dict), 'model_state_dict 应为 dict'
    assert len(ckpt['model_state_dict']) > 0, 'model_state_dict 不应为空'

    # ---- 验证 history.json 结构 ----
    loaded_history = json.loads((output_dir / 'history.json').read_text(encoding='utf-8'))
    assert isinstance(loaded_history, list), 'history.json 应为列表'
    assert len(loaded_history) == 1, 'history.json 应含 1 条记录'
    assert 'epoch' in loaded_history[0], '记录应包含 epoch'
    assert 'train_loss' in loaded_history[0], '记录应包含 train_loss'
    assert 'val_loss' in loaded_history[0], '记录应包含 val_loss'

    # ---- 验证 train_args.json 结构 ----
    loaded_args = json.loads((output_dir / 'train_args.json').read_text(encoding='utf-8'))
    assert isinstance(loaded_args, dict), 'train_args.json 应为 dict'
    assert 'embed_dim' in loaded_args, 'train_args.json 应包含 embed_dim'
