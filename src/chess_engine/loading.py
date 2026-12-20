import torch

from pathlib import Path
from inference import load_model
from architecture.models import ChessNet


def load_value_net(path: Path, *, device: torch.device) -> ChessNet:
    """Returns the checkpoint's model in eval mode on device for a chess model, raises otherwise."""

    model, cfg = load_model(path, device=device)

    if not isinstance(model, ChessNet):
        raise ValueError(f"checkpoint must hold a chess model, received: {type(cfg.model).__name__} at {path}")

    return model
