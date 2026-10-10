import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data import IGNORE_INDEX
from training.loss import batch_loss, dataloader_loss


def _model() -> nn.Module:
    """model(x) gives (batch, time, 8) logits"""
    torch.manual_seed(0)
    return nn.Embedding(8, 8)


def test_batch_loss_skips_ignored_targets() -> None:
    model = _model()
    x, y = torch.randint(0, 8, (3, 5)), torch.randint(0, 8, (3, 5))
    y[0, :4] = IGNORE_INDEX
    y[2, 1] = IGNORE_INDEX
    keep = y != IGNORE_INDEX
    per_token = nn.functional.cross_entropy(model(x)[keep], y[keep], reduction="none")
    assert batch_loss(model, x, y).item() == pytest.approx(per_token.mean().item())
    assert batch_loss(model, x, y, reduction="sum").item() == pytest.approx(per_token.sum().item())


def _uneven_loader() -> DataLoader:
    """Two batches of two rows: 2 supervised targets in the first, 12 in the second"""
    g = torch.Generator().manual_seed(1)
    x, y = torch.randint(0, 8, (4, 6), generator=g), torch.randint(0, 8, (4, 6), generator=g)
    y[:2, 1:] = IGNORE_INDEX
    return DataLoader(TensorDataset(x, y), batch_size=2)


def test_dataloader_loss_is_the_mean_over_supervised_targets() -> None:
    model, loader = _model(), _uneven_loader()
    sums = [batch_loss(model, x, y, reduction="sum").item() for x, y in loader]
    counts = [int((y != IGNORE_INDEX).sum()) for _, y in loader]
    assert counts == [2, 12]
    loss = dataloader_loss(model, loader)
    assert loss == pytest.approx(sum(sums) / sum(counts))
    assert loss != pytest.approx(sum(s / c for s, c in zip(sums, counts)) / 2)


def test_dataloader_loss_without_supervised_targets_is_an_error() -> None:
    x = torch.zeros(2, 4, dtype=torch.long)
    loader = DataLoader(TensorDataset(x, torch.full_like(x, IGNORE_INDEX)), batch_size=2)
    with pytest.raises(ValueError, match="dataloader yielded no supervised targets"):
        dataloader_loss(_model(), loader)
