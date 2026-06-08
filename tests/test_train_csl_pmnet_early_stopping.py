from __future__ import annotations

import torch

from models.csl_pmnet import CSLPMNet
from train_csl_pmnet import EarlyStopping


def test_early_stopping_uses_min_delta_and_patience() -> None:
    stopper = EarlyStopping(patience=2, min_delta=0.1)

    assert stopper.update(1.0) is False
    assert stopper.best_loss == 1.0
    assert stopper.bad_epochs == 0

    assert stopper.update(0.95) is False
    assert stopper.best_loss == 1.0
    assert stopper.bad_epochs == 1

    assert stopper.update(0.94) is True
    assert stopper.should_stop is True


def test_early_stopping_disabled_when_patience_is_zero() -> None:
    stopper = EarlyStopping(patience=0, min_delta=0.1)

    assert stopper.update(1.0) is False
    assert stopper.update(1.2) is False
    assert stopper.should_stop is False


def test_resume_checkpoint_loads_model_state_dict(tmp_path) -> None:
    from train_csl_pmnet import _load_resume_checkpoint

    source = CSLPMNet(embed_dim=16, hidden_dim=16, dropout=0.0)
    with torch.no_grad():
        for param in source.parameters():
            param.fill_(0.25)

    checkpoint_path = tmp_path / "best.pt"
    torch.save({"model_state_dict": source.state_dict(), "epoch": 50}, checkpoint_path)

    target = CSLPMNet(embed_dim=16, hidden_dim=16, dropout=0.0)
    metadata = _load_resume_checkpoint(target, checkpoint_path, "cpu")

    assert metadata["epoch"] == 50
    for name, value in target.state_dict().items():
        assert torch.equal(value, source.state_dict()[name])
