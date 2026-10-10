from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch.multiprocessing.spawn import ProcessRaisedException, spawn
from torch import nn
from torch.utils.data import DataLoader

from _ddp_helpers import eval_dataset, eval_model, eval_worker, resume_worker, toy_setup, train_worker, unwrapped_worker  # pyright: ignore[reportMissingImports]
from common.distributed import all_reduce_sum_, cleanup, is_main_process, rank_and_world_size, set_master_address, wrap_model
from data import create_dataloaders
from training import train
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


def _dumps(tiny_model_cfg, tiny_train_cfg, **training_overrides) -> tuple[dict, dict]:
    return tiny_model_cfg.model_dump(), {**tiny_train_cfg.model_dump(), **training_overrides}


@pytest.mark.parametrize("masked", [False, True])
def test_two_ranks_match_one_rank_with_double_accumulation(tmp_path: Path, tiny_model_cfg, tiny_train_cfg, master_env: None, masked: bool) -> None:
    model_dump, single_dump = _dumps(tiny_model_cfg, tiny_train_cfg, grad_accum_steps=2)
    raw, model, optimizer, train_loader, val_loader, cfg = toy_setup(model_dump, single_dump, masked=masked)
    single = train(model, train_loader, val_loader, optimizer, cfg)

    _, ddp_dump = _dumps(tiny_model_cfg, tiny_train_cfg, grad_accum_steps=1, world_size=2)
    spawn(train_worker, args=(2, str(tmp_path), model_dump, ddp_dump, masked), nprocs=2)
    out = torch.load(tmp_path / "rank0.pt")
    ddp = out["history"]

    assert ddp["lr"] == single["lr"] and ddp["eval_steps"] == single["eval_steps"] and ddp["log_steps"] == single["log_steps"]
    assert ddp["val_loss"] == pytest.approx(single["val_loss"], rel=1e-5)
    assert ddp["train_loss"] == pytest.approx(single["train_loss"], rel=1e-5)
    assert ddp["step_loss"] == pytest.approx(single["step_loss"], rel=1e-5)
    assert ddp["grad_norm"] == pytest.approx(single["grad_norm"], rel=1e-4)
    # NOTE: atol covers the key biases: their true gradient is exactly zero (softmax ignores a per-query constant),
    # so Adam turns rounding noise into ~1e-6 drift that differs between the two runs.
    for name, p in raw.state_dict().items():
        assert torch.allclose(out["params"][name], p, rtol=1e-4, atol=5e-6), name


def test_ranks_stay_identical_under_accumulation(tmp_path: Path, tiny_model_cfg, tiny_train_cfg, master_env: None) -> None:
    model_dump, train_dump = _dumps(tiny_model_cfg, tiny_train_cfg, grad_accum_steps=2, world_size=2)
    spawn(train_worker, args=(2, str(tmp_path), model_dump, train_dump), nprocs=2)
    rank0, rank1 = (torch.load(tmp_path / f"rank{rank}.pt") for rank in range(2))
    assert rank1["history"] | {"tokens_per_sec": rank0["history"]["tokens_per_sec"]} == rank0["history"]
    for name, p in rank0["params"].items():
        assert torch.equal(rank1["params"][name], p), name


@pytest.mark.parametrize("masked", [False, True])
def test_two_rank_resume_is_exact(tmp_path: Path, tiny_model_cfg, tiny_train_cfg, master_env: None, masked: bool) -> None:
    model_dump, train_dump = _dumps(tiny_model_cfg, tiny_train_cfg, grad_accum_steps=1, world_size=2)
    spawn(resume_worker, args=(2, str(tmp_path / "out.pt"), model_dump, train_dump, masked), nprocs=2)
    out = torch.load(tmp_path / "out.pt")
    assert out["resumed_at"] == 20
    for name, p in out["a"].items():
        assert torch.equal(out["c"][name], p), name
    for key in ("eval_steps", "train_loss", "val_loss", "lr", "grad_norm", "log_steps", "step_loss"):
        assert out["history_c"][key] == out["history_a"][key], key


def test_multi_rank_training_requires_ddp(tiny_model_cfg, tiny_train_cfg, master_env: None) -> None:
    model_dump, train_dump = _dumps(tiny_model_cfg, tiny_train_cfg, grad_accum_steps=1, world_size=2)
    with pytest.raises(ProcessRaisedException, match="DistributedDataParallel"):
        spawn(unwrapped_worker, args=(2, model_dump, train_dump), nprocs=2)


def test_multi_rank_sampler_needs_a_process_group(tiny_model_cfg, tiny_train_cfg) -> None:
    raw, _, optimizer, train_loader, val_loader, cfg = toy_setup(tiny_model_cfg.model_dump(), tiny_train_cfg.model_dump())
    sharded, _ = create_dataloaders(train_loader.dataset, val_loader.dataset, batch_size=cfg.batch_size, seed=5, rank=0, world_size=2)
    with pytest.raises(ValueError, match="process group"):
        train(raw, sharded, val_loader, optimizer, cfg)


def test_configured_world_size_must_match_the_process_group(tiny_model_cfg, tiny_train_cfg) -> None:
    raw, model, optimizer, train_loader, val_loader, _ = toy_setup(tiny_model_cfg.model_dump(), tiny_train_cfg.model_dump())
    cfg = tiny_train_cfg.model_copy(update={"world_size": 8})
    with pytest.raises(ValueError, match=r"training\.world_size must equal the process group's world size, received: training\.world_size=8, process group world_size=1"):
        train(model, train_loader, val_loader, optimizer, cfg)
