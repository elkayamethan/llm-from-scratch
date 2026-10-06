import torch


def resolve_device(name: str | None = None, *, rank: int = 0, world_size: int = 1) -> torch.device:
    """
    Returns this process's device: 'name' if given, otherwise the available accelerator, otherwise cpu.

    Note: with world_size > 1 the device must be cuda or cpu, and cuda is indexed by rank.
    """

    if not 0 <= rank < world_size:
        raise ValueError(f"0 <= rank < world_size must hold, received: rank={rank}, world_size={world_size}")

    if name is not None:
        device = torch.device(name)
    else:
        device = torch.accelerator.current_accelerator(check_available=True) or torch.device("cpu")
    if world_size == 1:
        return device

    if device.type == "cuda":
        if device.index is not None:
            raise ValueError(f"device must not name a device index when world_size > 1, received: {name}")
        if world_size > torch.cuda.device_count():
            raise ValueError(f"world_size must be <= the number of visible GPUs, received: world_size={world_size}, visible GPUs={torch.cuda.device_count()}")
        return torch.device("cuda", rank)
    if device.type == "cpu":
        return device

    raise ValueError(f"world_size > 1 needs device cuda or cpu, received: {device}")


def supports_bf16(device: torch.device) -> bool:
    """Whether bf16 autocast is available on device, and worth enabling"""

    if device.type == "cuda":
        return torch.cuda.is_bf16_supported()

    if device.type == "mps":
        try:
            torch.zeros(1, dtype=torch.bfloat16, device=device)
        except RuntimeError:
            return False
        return True

    return False
