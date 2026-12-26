import torch

from typing import Literal
from torch import Tensor, nn
from torch.utils.data import DataLoader
from itertools import islice
from common.distributed import all_reduce_sum_
from data import IGNORE_INDEX


def count_targets(y: Tensor) -> Tensor:
    """
    Returns the number of supervised targets in y.
    The class ids that are not IGNORE_INDEX, or every position of (batch, time, classes) probabilities.
    """

    if y.is_floating_point():
        return torch.full((), y.shape[:2].numel(), device=y.device)

    return (y != IGNORE_INDEX).sum()


def batch_loss(
    model: nn.Module,
    x: Tensor,
    y: Tensor,
    *,
    reduction: Literal["mean", "sum"] = "mean",
) -> Tensor:
    """Cross-entropy of model(x) against y (either class ids where IGNORE_INDEX is skipped, or (batch, time, classes) probabilities)"""

    logits = model(x)
    return nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten(0, 1), reduction=reduction, ignore_index=IGNORE_INDEX)


@torch.no_grad()
def dataloader_loss(
    model: nn.Module,
    dataloader: DataLoader,
    *,
    max_batches: int | None = None,
    autocast_dtype: torch.dtype | None = None,
) -> float:
    """
    Evaluates the mean loss per supervised target across dataloader.
    
    Note: loss is measured under autocast_dtype, if 'None' then defaults to the dtype the model is in.
    Note: under a process group every rank must call this function, the mean is over all ranks' targets.
    """
    
    if max_batches is not None and max_batches <= 0:
        raise ValueError(f"max_batches must be > 0 or None, received: {max_batches}")

    device = next(model.parameters()).device

    is_training = model.training
    model.eval()
    try:
        loss_sum = torch.zeros((), device=device)
        target_count = torch.zeros((), device=device)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype or torch.float32, enabled=autocast_dtype is not None):
            for x,y in islice(dataloader, max_batches):
                x = x.to(device, non_blocking=x.is_pinned())
                y = y.to(device, non_blocking=y.is_pinned())
                loss_sum += batch_loss(model, x, y, reduction="sum")
                target_count += count_targets(y)

        totals = all_reduce_sum_(torch.stack([loss_sum, target_count]))
        loss_total, targets_total = totals.tolist()
        if targets_total == 0:
            raise ValueError("dataloader yielded no supervised targets")
        loss = loss_total / targets_total

    finally:
        model.train(is_training)

    return loss
