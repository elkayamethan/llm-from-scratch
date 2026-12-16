import torch

from torch import nn
from pathlib import Path
from architecture.models import build_model
from common.config.schemas import RunConfig, GPTConfig, ScratchConfig, ChessConfig
from common.checkpoint import stored_run_config
from data.tokenizer import Tokenizer, GPT2Tokenizer, ChatMLTokenizer


def load_model(path: Path, *, device: torch.device) -> tuple[nn.Module, RunConfig]:
    """
    Returns the checkpoint's model in eval mode on device, and the run config it was trained with

    Note: the file is memory-mapped.
    """

    if not path.is_file():
        raise FileNotFoundError(f"No checkpoint found at path: {path}")

    state: dict = torch.load(path, map_location="cpu", mmap=True)
    missing = {"run_cfg_class", "run_cfg", "model_state_dict"} - state.keys()
    if missing:
        raise ValueError(f"Not a valid checkpoint, missing keys: {sorted(missing)}, path: {path}")

    cfg = stored_run_config(state)
    model = build_model(cfg.model)
    model.load_state_dict(state["model_state_dict"])

    return model.to(device).eval(), cfg


def tokenizer_for(cfg: GPTConfig | ScratchConfig | ChessConfig) -> Tokenizer:
    """
    Returns the tokenizer for the model: GPT2, or ChatML.

    Note: a Scratch model is matched on tokenizer_vocab_size, a GPT2 model only needs room for GPT2's ids.
    """

    if isinstance(cfg, ChessConfig):
        raise ValueError(f"cfg must be a text model, not a chess model, received: {type(cfg).__name__}")

    gpt2 = GPT2Tokenizer()
    chatml = ChatMLTokenizer()

    if isinstance(cfg, GPTConfig):
        if cfg.vocab_size >= gpt2.vocab_size:
            return gpt2
        raise ValueError(f"vocab_size must be >= {gpt2.vocab_size} to hold GPT-2's tokens, received: {cfg.vocab_size}")

    if cfg.tokenizer_vocab_size == gpt2.vocab_size:
        return gpt2
    if cfg.tokenizer_vocab_size == chatml.vocab_size:
        return chatml
    raise ValueError(f"tokenizer_vocab_size must be {gpt2.vocab_size} (GPT-2) or {chatml.vocab_size} (ChatML), received: {cfg.tokenizer_vocab_size}")
