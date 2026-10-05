"""Worker functions for multi-process tests; torch.multiprocessing.spawn imports them by module name."""
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from architecture.models import GPT
from common.config.schemas import GPTConfig, TrainingConfig
from common.distributed import cleanup, rank_and_world_size, setup, wrap_model
from common.types import History
from data import PretrainingDataset, create_pretraining_dataloaders
from training import param_groups, train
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


class Stop(Exception):
    pass


def toy_setup(model_dump: dict, train_dump: dict, *, rank: int = 0, world_size: int = 1) -> tuple:
    """Returns (raw model, model to train, optimizer, train loader, val loader, training config) for the toy run"""
    model_cfg, train_cfg = GPTConfig.model_validate(model_dump), TrainingConfig.model_validate(train_dump)
    g = torch.Generator().manual_seed(0)
    train_ds = PretrainingDataset(torch.randint(0, 64, (2000,), generator=g), context_size=16, stride=16)
    val_ds = PretrainingDataset(torch.randint(0, 64, (500,), generator=g), context_size=16, stride=16)
    train_loader, val_loader = create_pretraining_dataloaders(
        train_ds, val_ds, batch_size=train_cfg.batch_size, seed=5, rank=rank, world_size=world_size,
    )
    torch.manual_seed(1)
    raw = GPT(model_cfg)
    optimizer = AdamW(param_groups(raw, train_cfg.weight_decay), lr=train_cfg.max_lr, betas=train_cfg.betas, eps=train_cfg.eps)
    model = wrap_model(raw) if world_size > 1 else raw
    return raw, model, optimizer, train_loader, val_loader, train_cfg


def train_worker(rank: int, world_size: int, out_dir: str, model_dump: dict, train_dump: dict) -> None:
    setup(rank, world_size, backend="gloo")
    try:
        raw, model, optimizer, train_loader, val_loader, train_cfg = toy_setup(model_dump, train_dump, rank=rank, world_size=world_size)
        history = train(model, train_loader, val_loader, optimizer, train_cfg)
        torch.save({"params": raw.state_dict(), "history": history}, f"{out_dir}/rank{rank}.pt")
    finally:
        cleanup()


def unwrapped_worker(rank: int, world_size: int, model_dump: dict, train_dump: dict) -> None:
    setup(rank, world_size, backend="gloo")
    try:
        raw, _, optimizer, train_loader, val_loader, train_cfg = toy_setup(model_dump, train_dump, rank=rank, world_size=world_size)
        train(raw, train_loader, val_loader, optimizer, train_cfg)
    finally:
        cleanup()


def resume_worker(rank: int, world_size: int, out: str, model_dump: dict, train_dump: dict) -> None:
    setup(rank, world_size, backend="gloo")
    try:
        raw_a, model_a, opt_a, tl_a, vl_a, cfg = toy_setup(model_dump, train_dump, rank=rank, world_size=world_size)
        history_a = train(model_a, tl_a, vl_a, opt_a, cfg)

        raw_b, model_b, opt_b, tl_b, vl_b, _ = toy_setup(model_dump, train_dump, rank=rank, world_size=world_size)
        state: dict = {}

        def save_and_stop(step: int, epoch: int, history: History) -> None:
            state.update(model=raw_b.state_dict(), optimizer=opt_b.state_dict(), step=step, history=history)
            raise Stop

        try:
            train(model_b, tl_b, vl_b, opt_b, cfg, on_checkpoint=save_and_stop)
        except Stop:
            pass

        raw_c, model_c, opt_c, tl_c, vl_c, _ = toy_setup(model_dump, train_dump, rank=rank, world_size=world_size)
        raw_c.load_state_dict(state["model"])
        opt_c.load_state_dict(state["optimizer"])
        history_c = train(model_c, tl_c, vl_c, opt_c, cfg, start_step=state["step"], history=state["history"])
        if rank == 0:
            torch.save({"a": raw_a.state_dict(), "c": raw_c.state_dict(), "history_a": history_a, "history_c": history_c, "resumed_at": state["step"]}, out)
    finally:
        cleanup()
