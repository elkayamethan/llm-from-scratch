"""Worker functions for multi-process tests; torch.multiprocessing.spawn imports them by module name."""
import torch
from torch.utils.data import DataLoader

from architecture.models import GPT
from common.config.schemas import GPTConfig
from common.distributed import cleanup, rank_and_world_size, setup
from data import PretrainingDataset
from training.loss import dataloader_loss
from training.trainer import _as_eval_loader


def eval_dataset() -> PretrainingDataset:
    g = torch.Generator().manual_seed(0)
    return PretrainingDataset(torch.randint(0, 64, (11 * 16 + 1,), generator=g), context_size=16, stride=16)


def eval_model(model_dump: dict) -> GPT:
    torch.manual_seed(1)
    return GPT(GPTConfig.model_validate(model_dump))


def eval_worker(rank: int, world_size: int, out: str, model_dump: dict) -> None:
    setup(rank, world_size, backend="gloo")
    try:
        assert rank_and_world_size() == (rank, world_size)
        loader = _as_eval_loader(DataLoader(eval_dataset(), batch_size=4), max_batches=3, rank=rank, world_size=world_size)
        loss = dataloader_loss(eval_model(model_dump), loader)
        if rank == 0:
            torch.save({"loss": loss, "windows": len(loader.dataset)}, out)  # type: ignore[arg-type]
    finally:
        cleanup()
