from torch import nn
from common.config.schemas import GPTConfig, ScratchConfig
from architecture.models.GPT import GPT
from architecture.models.scratch import Scratch


def build_model(cfg: GPTConfig | ScratchConfig) -> nn.Module:
    """Returns the initialized model that cfg describes"""

    if isinstance(cfg, GPTConfig):
        return GPT(cfg)
    if isinstance(cfg, ScratchConfig):
        return Scratch(cfg)
    raise TypeError(f"cfg must be a GPTConfig or ScratchConfig, received: {type(cfg).__name__}")
