from typing import Any

import pytest
import torch

from architecture.blocks.attention import GroupedQueryAttention, KVCache
from architecture.models import Scratch
from common.config.schemas import ScratchConfig
from common.types import AttentionImpl

END = 129


def _model(impl: AttentionImpl = "manual", **overrides: Any) -> Scratch:
    torch.manual_seed(0)
    kwargs: dict[str, Any] = dict(
        architecture="scratch", context_length=32, embedding_dim=64, n_heads=4, n_kv_heads=2,
        n_transformer_layers=3, ffn_dim=96, vocab_size=136, tokenizer_vocab_size=130, attention_impl=impl,
    ) | overrides
    return Scratch(ScratchConfig(**kwargs)).eval()


@pytest.mark.parametrize("impl", ["manual", "sdpa"])
def test_a_prompt_then_one_token_steps_reproduce_the_full_forward(impl: AttentionImpl) -> None:
    m = _model(impl)
    idx = torch.randint(0, 130, (2, 12))
    with torch.no_grad():
        full = m(idx)
        cache = m.new_kv_cache([5, 5], max_positions=12)
        prompt = m(idx[:, :5], cache=cache)
        steps = [m(idx[:, t:t + 1], cache=cache) for t in range(5, 12)]
    assert torch.allclose(prompt, full[:, :5], atol=1e-5)
    assert torch.allclose(torch.cat(steps, dim=1), full[:, 5:], atol=1e-5)


@pytest.mark.parametrize("impl", ["manual", "sdpa"])
@pytest.mark.parametrize("document_end_id", [None, END])
def test_ragged_prompts_decode_as_each_sequence_does_alone(impl: AttentionImpl, document_end_id: int | None) -> None:
    m = _model(impl, document_end_id=document_end_id)
    lengths, steps = [3, 7, 5], 4
    seqs = [torch.randint(0, END, (n + steps,)) for n in lengths]
    batch = torch.zeros(3, max(lengths), dtype=torch.long)
    for row, (seq, n) in enumerate(zip(seqs, lengths)):
        batch[row, :n] = seq[:n]
    with torch.no_grad():
        cache = m.new_kv_cache(lengths, max_positions=max(lengths) + steps)
        prompt = m(batch, cache=cache)
        decoded = [m(torch.stack([seq[n + s] for seq, n in zip(seqs, lengths)])[:, None], cache=cache) for s in range(steps)]
        alone = [m(seq[None])[0] for seq in seqs]
    for row, n in enumerate(lengths):
        assert torch.allclose(prompt[row, :n], alone[row][:n], atol=1e-5)
        assert torch.allclose(torch.stack([step[row, 0] for step in decoded]), alone[row][n:], atol=1e-5)


def test_cache_stores_the_unrepeated_key_value_heads() -> None:
    m = _model()
    cache = m.new_kv_cache([7, 7, 7], max_positions=9)
    with torch.no_grad():
        m(torch.randint(0, 130, (3, 7)), cache=cache)
    keys, values = cache[0]
    assert cache.length == 7 and keys.shape == values.shape == (3, 2, 7, 16)


def test_cache_decodes_one_token_at_a_time() -> None:
    m = _model()
    cache = m.new_kv_cache([4], max_positions=8)
    with torch.no_grad():
        m(torch.randint(0, 130, (1, 4)), cache=cache)
        with pytest.raises(ValueError, match="after the prompt, decoding takes one token at a time, received: num_tokens=2"):
            m(torch.randint(0, 130, (1, 2)), cache=cache)


def test_cache_takes_the_prompt_batch_its_lengths_describe() -> None:
    m = _model()
    with torch.no_grad(), pytest.raises(ValueError, match=r"the prompt batch must be \(len\(lengths\), max\(lengths\)\) = \(2, 5\), received: \(2, 4\)"):
        m(torch.randint(0, 130, (2, 4)), cache=m.new_kv_cache([5, 3], max_positions=8))


def test_cache_refuses_positions_past_max_positions() -> None:
    cache = KVCache(n_layers=1, lengths=[3], max_positions=4)
    keys = torch.zeros(1, 2, 3, 8)
    cache.update(0, keys, keys)
    cache.advance(3)
    cache.update(0, keys[:, :, :1], keys[:, :, :1])
    cache.advance(1)
    with pytest.raises(ValueError, match="cached positions must not exceed max_positions, received: 5 positions, max_positions=4"):
        cache.update(0, keys[:, :, :1], keys[:, :, :1])


@pytest.mark.parametrize("kwargs, match", [
    (dict(n_layers=0, lengths=[1], max_positions=4), "n_layers must be > 0, received: 0"),
    (dict(n_layers=1, lengths=[], max_positions=4), r"lengths must be non-empty, each in \[1, max_positions\], received: lengths=\[\], max_positions=4"),
    (dict(n_layers=1, lengths=[0, 2], max_positions=4), r"received: lengths=\[0, 2\], max_positions=4"),
    (dict(n_layers=1, lengths=[5], max_positions=4), r"received: lengths=\[5\], max_positions=4"),
])
def test_kv_cache_validates_its_arguments(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        KVCache(**kwargs)


def test_new_kv_cache_must_fit_the_context() -> None:
    with pytest.raises(ValueError, match="max_positions must be <= context_length, received: max_positions=33, context_length=32"):
        _model().new_kv_cache([4], max_positions=33)


def test_attention_refuses_to_decode_without_a_mask() -> None:
    attention = GroupedQueryAttention(64, 4, 2, 32).eval()
    cache = KVCache(n_layers=1, lengths=[3], max_positions=8)
    with torch.no_grad():
        attention(torch.randn(1, 3, 64), cache=cache)
        cache.advance(3)
        with pytest.raises(ValueError, match="decoding from a cache needs attn_mask"):
            attention(torch.randn(1, 1, 64), cache=cache)
