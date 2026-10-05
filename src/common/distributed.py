import os
import socket
import torch
import torch.distributed as dist

from collections.abc import MutableMapping
from typing import Any, Literal
from torch import nn, Tensor
from torch.nn.parallel import DistributedDataParallel as DDP


def free_port() -> int:
    """Asks the OS for an unused TCP port"""

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def set_master_address(environ: MutableMapping[str, str] = os.environ) -> tuple[str, int]:
    """
    Sets master address as 'localhost' and master port as an unused TCP port, if they are not already set. 
    Returns (address, port).
    
    Note: must run in the parent (before mp.spawn)
    """
    
    environ.setdefault("MASTER_ADDR", "localhost")
    if "MASTER_PORT" not in environ:
        environ["MASTER_PORT"] = str(free_port())
    
    return environ["MASTER_ADDR"], int(environ["MASTER_PORT"])


def setup(rank: int, world_size: int, *, backend: Literal["nccl", "gloo"] = "nccl", device: torch.device | None = None) -> None:
    """Joins the process group. NCCL binds the process to its CUDA device, gloo runs on CPU (tests)"""
    
    kwargs: dict[str, Any] = {}
    if backend == "nccl":
        device = device if device is not None else torch.device("cuda", rank)
        kwargs["device_id"] = device
    if device is not None and device.type == "cuda":
        torch.cuda.set_device(device)
    dist.init_process_group(backend=backend, rank=rank, init_method="env://", world_size=world_size, **kwargs)


def cleanup() -> None:
    """Destroys the process group if it exists"""
    
    if dist.is_initialized():
        dist.destroy_process_group()


def rank_and_world_size() -> tuple[int, int]:
    """Returns (rank, world_size) in the current process group (and (0, 1) without one)"""
    
    if dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    
    return 0, 1


def is_main_process() -> bool:
    """Returns whether the current process is the main one in it (rank == 0), Always True if no process group exists"""
    
    return rank_and_world_size()[0] == 0


def wrap_model(model: nn.Module) -> DDP:
    """Wraps a module that already lives on a device"""

    device = next(model.parameters()).device
    return DDP(model, device_ids=([device.index] if device.type == "cuda" else None), broadcast_buffers=False)


def all_reduce_sum_(tensor: Tensor) -> Tensor:
    """Sums 'tensor' over all ranks in place and returns it (without a process group it is returned unchanged)"""
    
    if dist.is_initialized():
        dist.all_reduce(tensor)
    return tensor
