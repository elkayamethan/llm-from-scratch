from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch.multiprocessing.spawn import spawn
from torch import nn
from torch.utils.data import DataLoader

from _ddp_helpers import eval_dataset, eval_model, eval_worker  # pyright: ignore[reportMissingImports]
from common.distributed import all_reduce_sum_, cleanup, is_main_process, rank_and_world_size, set_master_address, wrap_model
from training.loss import dataloader_loss
from training.trainer import _as_eval_loader


def test_set_master_address_fills_what_is_missing() -> None:
    env: dict[str, str] = {}
    address, port = set_master_address(env)
    assert address == "localhost" and 0 < port < 2**16
    assert env == {"MASTER_ADDR": "localhost", "MASTER_PORT": str(port)}


def test_set_master_address_keeps_what_is_set() -> None:
    env = {"MASTER_ADDR": "10.0.0.2", "MASTER_PORT": "29500"}
    assert set_master_address(env) == ("10.0.0.2", 29500)
    assert env == {"MASTER_ADDR": "10.0.0.2", "MASTER_PORT": "29500"}


def test_helpers_without_a_process_group() -> None:
    assert not dist.is_initialized() and is_main_process() and rank_and_world_size() == (0, 1)
    t = torch.tensor([1.5, 2.0])
    assert all_reduce_sum_(t) is t and torch.equal(t, torch.tensor([1.5, 2.0]))
    cleanup()


def test_wrap_model_does_not_broadcast_buffers(single_process_group: None) -> None:
    wrapped = wrap_model(nn.Linear(4, 4))
    assert wrapped.broadcast_buffers is False and wrapped.device_ids is None


def test_sharded_eval_matches_single_process(tmp_path: Path, tiny_model_cfg, master_env: None) -> None:
    single_loader = _as_eval_loader(DataLoader(eval_dataset(), batch_size=4), max_batches=3)
    single = dataloader_loss(eval_model(tiny_model_cfg.model_dump()), single_loader)
    spawn(eval_worker, args=(2, str(tmp_path / "out.pt"), tiny_model_cfg.model_dump()), nprocs=2)
    out = torch.load(tmp_path / "out.pt")
    assert out["windows"] == 6
    assert out["loss"] == pytest.approx(single, rel=1e-6)
