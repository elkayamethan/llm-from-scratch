import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from typing import Any

from architecture.blocks import ScratchTransformer
from architecture.models import GPT, Scratch, build_model
from common.config.schemas import ScratchConfig
from training import param_groups
from training.loss import batch_loss


def _cfg(**overrides: Any) -> ScratchConfig:
    kwargs: dict[str, Any] = dict(
        architecture="scratch", context_length=32, embedding_dim=64, n_heads=4, n_kv_heads=2,
        n_transformer_layers=3, ffn_dim=96, vocab_size=136, tokenizer_vocab_size=130, attention_impl="manual",
    ) | overrides
    return ScratchConfig(**kwargs)


def test_block_is_pre_norm_with_residuals() -> None:
    torch.manual_seed(0)
    block = ScratchTransformer(_cfg())
    with torch.no_grad():
        block.attention_norm.weight.uniform_(0.5, 1.5)
        block.ff_norm.weight.uniform_(0.5, 1.5)
    x = torch.randn(2, 8, 64)
    h = x + block.attention(block.attention_norm(x))
    assert torch.allclose(block(x), h + block.ff(block.ff_norm(h)), atol=1e-6)


def test_one_tied_embedding_and_no_biases() -> None:
    m = Scratch(_cfg())
    assert m.out.weight is m.token_embedding.weight
    assert [name for name, p in m.named_parameters() if p is m.token_embedding.weight] == ["token_embedding.weight"]
    assert [name for name, module in m.named_modules() if isinstance(module, nn.Embedding)] == ["token_embedding"]
    assert not any(name.endswith("bias") for name, _ in m.named_parameters())
    assert m.token_embedding.weight.shape == (136, 64)


def test_parameter_count_formula() -> None:
    d, layers, vocab, ffn, n_heads, n_kv_heads, head_dim = 64, 3, 136, 96, 4, 2, 16
    per_layer = d * n_heads * head_dim + 2 * d * n_kv_heads * head_dim + n_heads * head_dim * d + 3 * d * ffn + 2 * d + 2 * head_dim
    assert sum(p.numel() for p in Scratch(_cfg()).parameters()) == vocab * d + layers * per_layer + d


def test_reference_shape_has_778_840_320_parameters() -> None:
    cfg = ScratchConfig(
        architecture="scratch", context_length=4096, embedding_dim=1280, n_heads=20, n_kv_heads=5, # pyright: ignore[reportCallIssue]
        n_transformer_layers=40, ffn_dim=3584, vocab_size=50304, tokenizer_vocab_size=50257, attention_impl="sdpa",
    )
    with torch.device("meta"):
        assert sum(p.numel() for p in Scratch(cfg).parameters()) == 778_840_320


def test_logits_are_the_padded_projection_cut_to_the_tokenizer_vocabulary() -> None:
    m = Scratch(_cfg())
    captured = {}
    m.final_norm.register_forward_hook(lambda module, inputs, output: captured.update(hidden=output))
    logits = m(torch.randint(0, 130, (2, 10)))
    assert logits.shape == (2, 10, 130)
    assert torch.allclose(logits, (captured["hidden"] @ m.token_embedding.weight.T)[..., :130], atol=1e-6)


def test_init_statistics() -> None:
    torch.manual_seed(0)
    m = Scratch(_cfg(embedding_dim=256, ffn_dim=512, n_transformer_layers=4, vocab_size=1024, tokenizer_vocab_size=1000))
    block = m.transformer_blocks[0]
    assert isinstance(block, ScratchTransformer)
    for w in (block.attention.W_q.weight, block.attention.W_k.weight, block.attention.W_v.weight,
              block.ff.gate_proj.weight, block.ff.up_proj.weight, m.token_embedding.weight):
        assert abs(w.std().item() - 0.02) < 0.002
    for w in (block.attention.final_proj.weight, block.ff.down_proj.weight):
        assert abs(w.std().item() - 0.02 / math.sqrt(2 * 4)) < 0.001
    for w in (block.attention_norm.weight, block.ff_norm.weight, block.attention.q_norm.weight, block.attention.k_norm.weight, m.final_norm.weight):
        assert torch.equal(w, torch.ones_like(w))


def test_initial_loss_matches_the_logit_variance() -> None:
    torch.manual_seed(0)
    m = Scratch(_cfg(embedding_dim=256, ffn_dim=512, n_transformer_layers=4, vocab_size=1024, tokenizer_vocab_size=1000))
    x, y = torch.randint(0, 1000, (4, 32)), torch.randint(0, 1000, (4, 32))
    assert batch_loss(m, x, y).item() == pytest.approx(math.log(1000) + 0.02**2 * 256 / 2, abs=0.1)


def test_manual_and_sdpa_models_agree() -> None:
    torch.manual_seed(0)
    manual = Scratch(_cfg(attention_impl="manual"))
    sdpa = Scratch(_cfg(attention_impl="sdpa"))
    sdpa.load_state_dict(manual.state_dict())
    idx = torch.randint(0, 130, (2, 32))
    assert torch.allclose(manual(idx), sdpa(idx), atol=1e-5)


def test_state_dict_roundtrip_and_no_buffers_saved() -> None:
    a, b = Scratch(_cfg()), Scratch(_cfg())
    b.load_state_dict(a.state_dict())
    idx = torch.randint(0, 130, (1, 8))
    assert torch.equal(a(idx), b(idx))
    assert b.out.weight is b.token_embedding.weight
    assert set(a.state_dict()) == {name for name, _ in a.named_parameters()} | {"out.weight"}


def test_rejects_sequences_longer_than_the_context() -> None:
    with pytest.raises(ValueError, match="max_positions"):
        Scratch(_cfg())(torch.zeros(1, 33, dtype=torch.long))


def test_norm_scales_skip_weight_decay() -> None:
    m = Scratch(_cfg())
    decay, no_decay = param_groups(m, 0.1)
    assert len(no_decay["params"]) == 4 * 3 + 1
    assert all(p.dim() == 1 for p in no_decay["params"]) and all(p.dim() == 2 for p in decay["params"])


def test_build_model_dispatches_on_the_config(tiny_model_cfg) -> None:
    assert type(build_model(tiny_model_cfg)) is GPT
    assert type(build_model(_cfg())) is Scratch


def test_new_token_rows_start_at_the_mean_of_the_old_ones() -> None:
    torch.manual_seed(0)
    m = Scratch(_cfg())
    before = m.token_embedding.weight.detach().clone()
    m.init_new_token_rows_(128)
    after = m.token_embedding.weight.detach().clone()
    assert torch.equal(after[:128], before[:128]) and torch.equal(after[130:], before[130:])
    assert torch.allclose(after[128], before[:128].mean(dim=0)) and torch.equal(after[128], after[129])
    assert m.out.weight is m.token_embedding.weight
    assert m.token_embedding.weight.requires_grad and m.token_embedding.weight.grad_fn is None
    logits = m(torch.randint(0, 128, (1, 6)))
    assert torch.equal(logits[..., 128], logits[..., 129])
    m.init_new_token_rows_(130)
    assert torch.equal(m.token_embedding.weight, after)


@pytest.mark.parametrize("old_vocab_size", [0, 131])
def test_new_token_rows_need_the_old_vocabulary_inside_the_new_one(old_vocab_size: int) -> None:
    with pytest.raises(ValueError, match=f"0 < old_vocab_size <= tokenizer_vocab_size must hold, received: old_vocab_size={old_vocab_size}, tokenizer_vocab_size=130"):
        Scratch(_cfg()).init_new_token_rows_(old_vocab_size)
