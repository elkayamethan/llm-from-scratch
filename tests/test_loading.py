from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn
from torch.optim import AdamW

from architecture.models import GPT, Scratch
from common.checkpoint import save_checkpoint
from common.config.schemas import ChessConfig, GPTConfig, RunConfig, ScratchConfig, TrainingConfig
from data.tokenizer import ChatMLTokenizer, GPT2Tokenizer
from inference import load_model, tokenizer_for
from training import param_groups

CPU = torch.device("cpu")


def _scratch(**overrides: Any) -> ScratchConfig:
    kwargs: dict[str, Any] = dict(
        architecture="scratch", context_length=16, embedding_dim=32, n_heads=4, n_kv_heads=2, n_transformer_layers=2,
        ffn_dim=48, vocab_size=136, tokenizer_vocab_size=130, attention_impl="manual",
    ) | overrides
    return ScratchConfig(**kwargs)


def _run_cfg(tmp_path: Path, model_cfg: GPTConfig | ScratchConfig, train_cfg: TrainingConfig) -> RunConfig:
    return RunConfig(run_name="t", seed=1, data_dir=tmp_path, checkpoint_dir=tmp_path, model=model_cfg, training=train_cfg)


@pytest.mark.parametrize("architecture", ["gpt2", "scratch"])
def test_load_model_rebuilds_the_saved_model_in_eval_mode(tmp_path: Path, tiny_model_cfg: GPTConfig, tiny_train_cfg: TrainingConfig, architecture: str) -> None:
    torch.manual_seed(0)
    model_cfg = tiny_model_cfg if architecture == "gpt2" else _scratch()
    saved: nn.Module = GPT(tiny_model_cfg) if architecture == "gpt2" else Scratch(_scratch())
    run_cfg = _run_cfg(tmp_path, model_cfg, tiny_train_cfg)
    save_checkpoint(tmp_path / "final.pt", model=saved, optimizer=AdamW(param_groups(saved, 0.1)), global_step=3, epoch=0, run_cfg=run_cfg)

    model, cfg = load_model(tmp_path / "final.pt", device=CPU)
    idx = torch.randint(0, 64, (2, 10))
    assert type(model) is type(saved) and cfg == run_cfg and not model.training
    assert torch.equal(model(idx), saved.eval()(idx))


def test_load_model_needs_no_optimizer_state(tmp_path: Path, tiny_train_cfg: TrainingConfig) -> None:
    torch.manual_seed(0)
    saved = Scratch(_scratch())
    dump = _run_cfg(tmp_path, _scratch(), tiny_train_cfg).model_dump(mode="json")
    torch.save({"run_cfg_class": "RunConfig", "run_cfg": dump, "model_state_dict": saved.state_dict()}, tmp_path / "weights.pt")
    model, _ = load_model(tmp_path / "weights.pt", device=CPU)
    assert isinstance(model, Scratch) and torch.equal(model.token_embedding.weight, saved.token_embedding.weight)


def test_load_model_rejects_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No checkpoint found at path"):
        load_model(tmp_path / "missing.pt", device=CPU)


def test_load_model_rejects_a_file_without_weights_or_config(tmp_path: Path) -> None:
    torch.save({"run_cfg_class": "RunConfig"}, tmp_path / "partial.pt")
    with pytest.raises(ValueError, match=r"Not a valid checkpoint, missing keys: \['model_state_dict', 'run_cfg'\]"):
        load_model(tmp_path / "partial.pt", device=CPU)


def test_load_model_rejects_a_checkpoint_of_another_config_class(tmp_path: Path) -> None:
    torch.save({"run_cfg_class": "ScratchConfig", "run_cfg": _scratch().model_dump(mode="json"), "model_state_dict": {}}, tmp_path / "other.pt")
    with pytest.raises(ValueError, match="must be 'RunConfig', received: ScratchConfig"):
        load_model(tmp_path / "other.pt", device=CPU)


def test_tokenizer_for_follows_the_model_vocabulary(tiny_model_cfg: GPTConfig) -> None:
    assert type(tokenizer_for(tiny_model_cfg.model_copy(update={"vocab_size": 50304}))) is GPT2Tokenizer
    assert type(tokenizer_for(_scratch(vocab_size=50304, tokenizer_vocab_size=50257))) is GPT2Tokenizer
    assert type(tokenizer_for(_scratch(vocab_size=50304, tokenizer_vocab_size=50259))) is ChatMLTokenizer


def test_tokenizer_for_rejects_a_vocabulary_no_tokenizer_has(tiny_model_cfg: GPTConfig) -> None:
    with pytest.raises(ValueError, match=r"tokenizer_vocab_size must be 50257 \(GPT-2\) or 50259 \(ChatML\), received: 50258"):
        tokenizer_for(_scratch(vocab_size=50304, tokenizer_vocab_size=50258))
    with pytest.raises(ValueError, match="vocab_size must be >= 50257 to hold GPT-2's tokens, received: 64"):
        tokenizer_for(tiny_model_cfg)


def test_tokenizer_for_rejects_a_chess_model() -> None:
    cfg = ChessConfig(architecture="chess", context_length=67, embedding_dim=32, n_heads=4, n_transformer_layers=2,
                      ffn_dim=64, vocab_size=139, attention_impl="manual")
    with pytest.raises(ValueError, match="cfg must be a text model, not a chess model, received: ChessConfig"):
        tokenizer_for(cfg)
