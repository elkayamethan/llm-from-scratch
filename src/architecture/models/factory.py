from torch import nn
from common.config.schemas import GPTConfig, ScratchConfig, ChessConfig, ModelConfig
from architecture.models.GPT import GPT
from architecture.models.scratch import Scratch
from architecture.models.chess import ChessNet


def build_model(cfg: ModelConfig) -> nn.Module:
    """Returns the initialized model that cfg describes"""

    if isinstance(cfg, GPTConfig):
        return GPT(cfg)
    if isinstance(cfg, ScratchConfig):
        return Scratch(cfg)
    if isinstance(cfg, ChessConfig):
        return ChessNet(cfg)

    raise TypeError(f"cfg must be a GPTConfig, ScratchConfig or ChessConfig, received: {type(cfg).__name__}")
