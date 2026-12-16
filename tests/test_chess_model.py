import math
from typing import Any

import pytest
import torch
from pydantic import TypeAdapter, ValidationError
from torch import nn

from architecture.blocks import ChessTransformer
from architecture.blocks.normalization import RMSNorm
from architecture.models import ChessNet, build_model
from common.config.schemas import ChessConfig, ModelConfig
from data.board import BOARD_TOKENS, BOARD_VOCAB
from training import param_groups
from training.loss import batch_loss


def _cfg(**overrides: Any) -> ChessConfig:
    kwargs: dict[str, Any] = dict(
        architecture="chess", context_length=BOARD_TOKENS, embedding_dim=32, n_heads=4, n_transformer_layers=2,
        ffn_dim=64, vocab_size=BOARD_VOCAB, value_bins=15, attention_impl="manual",
    ) | overrides
    return ChessConfig(**kwargs)


def _boards(batch: int) -> torch.Tensor:
    return torch.randint(0, BOARD_VOCAB, (batch, BOARD_TOKENS))


def test_config_is_selected_by_its_tag_and_rejects_sdpa() -> None:
    dump = _cfg().model_dump()
    assert isinstance(TypeAdapter(ModelConfig).validate_python(dump), ChessConfig)
    assert ChessConfig(**{k: v for k, v in dump.items() if k != "value_bins"}).value_bins == 127
    with pytest.raises(ValidationError, match="attention_impl must be 'manual'"):
        _cfg(attention_impl="sdpa")


def test_config_needs_an_odd_number_of_value_bins() -> None:
    with pytest.raises(ValidationError, match=r"value_bins must be odd \(0\.5 should sit at a bin's center\), received: 128"):
        _cfg(value_bins=128)


def test_block_is_pre_norm_with_residuals() -> None:
    torch.manual_seed(0)
    block = ChessTransformer(_cfg())
    with torch.no_grad():
        block.attention_norm.weight.uniform_(0.5, 1.5)
        block.ff_norm.weight.uniform_(0.5, 1.5)
    x = torch.randn(2, BOARD_TOKENS, 32)
    h = x + block.attention(block.attention_norm(x))
    assert torch.allclose(block(x), h + block.ff(block.ff_norm(h)), atol=1e-6)


def test_norm_eps_reaches_every_norm() -> None:
    norms = [m for m in ChessNet(_cfg(norm_eps=1e-3)).modules() if isinstance(m, RMSNorm)]
    assert len(norms) == 2 * 4 + 1 and all(m.eps == 1e-3 for m in norms)


def test_logits_are_one_value_distribution_per_board() -> None:
    m = ChessNet(_cfg())
    assert m(_boards(3)).shape == (3, 1, 15)
    with pytest.raises(ValueError, match="num_positions"):
        m(_boards(3)[:, :64])


def test_value_is_read_from_the_mean_over_tokens() -> None:
    torch.manual_seed(0)
    m = ChessNet(_cfg())
    with torch.no_grad():
        m.value_head.weight.normal_()
    x = _boards(2)
    h = m.token_embedding(x)
    for block in m.transformer_blocks:
        h = block(h)
    assert torch.allclose(m(x), m.value_head(m.final_norm(h).mean(dim=1, keepdim=True)), atol=1e-6)


def test_fresh_model_scores_exactly_ln_bins() -> None:
    torch.manual_seed(0)
    m = ChessNet(_cfg())
    y = torch.randint(0, 15, (8, 1))
    assert batch_loss(m, _boards(8), y).item() == pytest.approx(math.log(15), abs=1e-6)
    batch_loss(m, _boards(8), y).backward()
    assert m.value_head.weight.grad is not None and m.value_head.weight.grad.abs().sum() > 0


def test_parameter_count_formula() -> None:
    cfg = _cfg()
    d, h, f, t, layers = 32, 32 // 4, 64, BOARD_TOKENS, 2
    per_block = 4 * d * d + 2 * h + 3 * t * t * h + 3 * d * f + 2 * d
    expected = BOARD_VOCAB * d + layers * per_block + d + d * 15
    assert sum(p.numel() for p in ChessNet(cfg).parameters()) == expected


def test_init_statistics() -> None:
    torch.manual_seed(0)
    m = ChessNet(_cfg(embedding_dim=64, n_heads=4, n_transformer_layers=4, ffn_dim=128))
    residual_std = 0.02 / math.sqrt(8)
    for block in m.transformer_blocks:
        assert isinstance(block, ChessTransformer)
        assert block.attention.final_proj.weight.std().item() == pytest.approx(residual_std, rel=0.1)
        assert block.ff.down_proj.weight.std().item() == pytest.approx(residual_std, rel=0.1)
        assert block.attention.W_q.weight.std().item() == pytest.approx(0.02, rel=0.1)
        assert block.attention.pos_k.std().item() == pytest.approx(0.02, rel=0.1)
    assert m.token_embedding.weight.std().item() == pytest.approx(0.02, rel=0.1)
    assert torch.count_nonzero(m.value_head.weight) == 0


def test_state_dict_roundtrip_and_weight_decay_groups() -> None:
    a, b = ChessNet(_cfg()), ChessNet(_cfg())
    b.load_state_dict(a.state_dict())
    x = _boards(2)
    assert torch.equal(a(x), b(x)) and "transformer_blocks.0.attention.pos_v" in a.state_dict()
    decay, no_decay = param_groups(a, 0.1)
    assert all(p.dim() < 2 for p in no_decay["params"]) and any(p.dim() == 3 for p in decay["params"])


def test_build_model_dispatches_on_the_config() -> None:
    assert type(build_model(_cfg())) is ChessNet
    assert not any(isinstance(m, nn.Dropout) for m in ChessNet(_cfg()).modules())
