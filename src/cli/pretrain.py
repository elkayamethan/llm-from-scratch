import argparse
import json
import torch

from pathlib import Path
from typing import Any, cast
from pydantic import BaseModel
from torch.optim import AdamW
from torch.multiprocessing.spawn import spawn
from torch import nn
from common.distributed import is_main_process, setup, cleanup, set_master_address, rank_and_world_size, wrap_model
from common.config import load_config
from common.config.schemas import GPTConfig, RunConfig, ScratchConfig, config_class
from common.device import resolve_device, supports_bf16
from common.types import History
from common.checkpoint import load_checkpoint, save_checkpoint
from data import PretrainingDataset, create_pretraining_dataloaders
from architecture.models import build_model
from training import param_groups, train


def _say(message: str) -> None:
    """Prints message only on the main process (rank 0)"""

    if is_main_process():
        print(message, flush=True)


def _flatten(dump: dict[str, Any], *, prefix: str = "") -> dict[str, Any]:
    """Returns dump with nested dicts flattened into dotted keys"""
    
    flat: dict[str, Any] = {}
    for key, value in dump.items():
        if isinstance(value, dict):
            flat.update(_flatten(value, prefix=f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value

    return flat


def _diff_models(
    a: BaseModel,
    b: BaseModel,
    exclude: list[str] | None = None,
) -> dict[str, tuple[Any, Any]]:
    """Returns {dotted field: (a value, b value)} where a and b differ, while skipping the top-level fields in 'exclude'"""
    
    exclude_set = set(exclude or [])

    a_data = _flatten(a.model_dump(exclude=exclude_set))
    b_data = _flatten(b.model_dump(exclude=exclude_set))

    return {
        field: (a_data.get(field), b_data.get(field))
        for field in sorted(a_data.keys() | b_data.keys())
        if a_data.get(field) != b_data.get(field)
    }


def _check_resumable(state: dict, cfg: RunConfig) -> None:
    """Raises when the checkpoint's run config differs from cfg outside the host-specific fields"""
    
    if config_class(state["run_cfg_class"]) is not RunConfig:
        raise ValueError(f"state['run_cfg_class'] must be 'RunConfig', received: {state['run_cfg_class']}")
    state_run_cfg = RunConfig.model_validate(state["run_cfg"])

    diff = _diff_models(
        state_run_cfg,
        cfg,
        exclude=["resume_from", "device", "num_workers", "pin_memory", "keep_last", "data_dir", "checkpoint_dir"],
    )
    if diff:
        details = ", ".join(f"{field}: checkpoint={saved!r}, config={current!r}" for field, (saved, current) in diff.items())
        raise ValueError(f"checkpoint and config must agree outside the host-specific fields, received: {details}")


def _check_fresh_run_dir(run_dir: Path) -> None:
    """Raises when run_dir already holds checkpoints"""
    
    existing = sorted(path.name for pattern in ("step_*.pt", "final.pt") for path in run_dir.glob(pattern))
    if existing:
        raise FileExistsError(f"run_dir must hold no checkpoints when resume_from is unset, received: {run_dir} holding {existing}")


def _prune_checkpoints(run_dir: Path, keep_last: int) -> None:
    """Deletes all but the newest keep_last step checkpoints in run_dir"""
    
    paths = sorted(run_dir.glob("step_*.pt"))
    for path in paths[:-keep_last]:
        path.unlink()


def _load_meta(data_dir: Path) -> dict:
    """Returns the dataset's meta.json, after checking that the token dtype is uint16"""
    
    meta_path = data_dir / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"data_dir must contain meta.json, received: {data_dir}")

    meta: dict = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("dtype") != "uint16":
        raise ValueError(f"meta.json dtype must be 'uint16', received: {meta.get('dtype')}")

    return meta


def _check_vocab(model_cfg: GPTConfig | ScratchConfig, meta: dict) -> None:
    """Raises unless every token id the dataset can contain is a class the model predicts"""
    
    if isinstance(model_cfg, ScratchConfig):
        if model_cfg.tokenizer_vocab_size != meta["vocab_size"]:
            raise ValueError(f"model.tokenizer_vocab_size must equal the dataset vocab_size, received: model.tokenizer_vocab_size={model_cfg.tokenizer_vocab_size}, meta.vocab_size={meta['vocab_size']}")
    elif model_cfg.vocab_size < meta["vocab_size"]:
        raise ValueError(f"Model vocabulary size must be >= the dataset vocabulary size, received: model.vocab_size={model_cfg.vocab_size}, meta.vocab_size={meta['vocab_size']}")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pretrain a model from a run config YAML.")
    parser.add_argument("--config", type=Path, required=True, help="path to a RunConfig YAML")
    return parser.parse_args(argv)


def _run(cfg: RunConfig, run_dir: Path, device: torch.device) -> None:
    """
    Trains, evaluates and checkpoints one run on this process's device.

    Note: only rank 0 prints or writes.
    """

    rank, world_size = rank_and_world_size()
    main_process = rank == 0

    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    tokens_per_step = cfg.training.batch_size * cfg.training.grad_accum_steps * world_size * cfg.model.context_length
    _say(f"Using device: {device}, with world size: {world_size}. Tokens per step: {tokens_per_step}. BF16: {'Activated' if (cfg.training.use_bf16 and supports_bf16(device)) else 'Deactivated'}")

    _check_vocab(cfg.model, _load_meta(cfg.data_dir))

    train_dataset = PretrainingDataset.from_memmap(
        cfg.data_dir / "train.bin",
        context_size=cfg.model.context_length,
        stride=cfg.model.context_length,
    )
    val_dataset = PretrainingDataset.from_memmap(
        cfg.data_dir / "val.bin",
        context_size=cfg.model.context_length,
        stride=cfg.model.context_length,
    )
    train_dataloader, val_dataloader = create_pretraining_dataloaders(
        train_dataset,
        val_dataset,
        seed=cfg.seed,
        batch_size=cfg.training.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory and device.type == "cuda",
        rank=rank,
        world_size=world_size,
    )
    _say(f"Datasets loaded, {len(train_dataset)} training samples, {len(val_dataset)} validation samples")

    model = build_model(cfg.model).to(device)
    optimizer = AdamW(
        param_groups(model, cfg.training.weight_decay),
        lr=cfg.training.max_lr,
        betas=cfg.training.betas,
        eps=cfg.training.eps,
        fused=device.type == "cuda",
    )
    _say(f"Model instantiated: {type(model).__name__}, parameter count: {sum(p.numel() for p in model.parameters()):,}")

    start_step, history = 0, None
    if cfg.resume_from is not None:
        state = load_checkpoint(cfg.resume_from, model=model, optimizer=optimizer)
        _check_resumable(state, cfg)
        start_step, history = state["global_step"], state["history"]
        _say(f"Resuming from: {cfg.resume_from}, start_step={start_step}")
    if world_size > 1: 
        torch.manual_seed(cfg.seed + rank)

    run_model = cast(nn.Module, torch.compile(model)) if cfg.training.compile else model
    if world_size > 1:
        run_model = wrap_model(run_model)

    def on_eval(step: int, train_loss: float, val_loss: float) -> None:
        _say(f"step: {step}, train_loss: {train_loss:.4f}, val_loss: {val_loss:.4f}")

    def on_log(global_step: int, step_loss: float, tokens_per_sec: float, grad_norm: float) -> None:
        _say(f"global_step: {global_step}, step_loss: {step_loss:.4f}, grad_norm: {grad_norm:.4f}, tokens_per_sec: {tokens_per_sec:,.0f}, peak memory allocated: {torch.cuda.max_memory_allocated() / 2**30 if device.type == 'cuda' else 'available only on CUDA'}")

    def on_checkpoint(global_step: int, epoch: int, curr_history: History) -> None:
        save_checkpoint(
            run_dir / f"step_{global_step:06d}.pt",
            model=model,
            optimizer=optimizer,
            global_step=global_step,
            epoch=epoch,
            run_cfg=cfg,
            history=curr_history,
        )
        _prune_checkpoints(run_dir, cfg.keep_last)

    history = train(
        run_model,
        train_dataloader,
        val_dataloader,
        optimizer,
        cfg.training,
        start_step=start_step,
        history=history,
        on_eval=on_eval if main_process else None,
        on_log=on_log if main_process else None,
        on_checkpoint=on_checkpoint if main_process else None,
    )
    if main_process:
        save_checkpoint(
            run_dir / "final.pt",
            model=model,
            optimizer=optimizer,
            global_step=len(history["lr"]),
            epoch=cfg.training.n_epochs,
            run_cfg=cfg,
            history=history
        )


def _worker(rank: int, run_dir: Path, cfg: RunConfig) -> None:
    """Runs rank 'rank' of a multi-process run inside its own process group"""

    world_size = cfg.training.world_size
    device = resolve_device(cfg.device, rank=rank, world_size=world_size)
    setup(rank, world_size, backend="nccl" if device.type == "cuda" else "gloo", device=device)
    try:
        _run(cfg, run_dir, device)
    finally:
        cleanup()


def main(argv: list[str] | None = None) -> None:
    """
    Runs one pretraining run from a RunConfig YAML, resuming from cfg.resume_from when set.

    Note: resume is bit-identical only without dropout (GPT-2 drop_rate 0.0) on a deterministic backend.
    """

    args = _parse_args(argv)
    cfg = load_config(args.config, RunConfig)
    run_dir = cfg.checkpoint_dir / cfg.run_name
    if cfg.resume_from is None:
        _check_fresh_run_dir(run_dir)

    world_size = cfg.training.world_size
    device = resolve_device(cfg.device, world_size=world_size)
    if world_size == 1:
        _run(cfg, run_dir, device)
    else:
        set_master_address()
        spawn(_worker, args=(run_dir, cfg), nprocs=world_size)


if __name__ == "__main__":
    main()
