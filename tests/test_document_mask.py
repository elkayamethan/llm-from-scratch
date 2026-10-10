import pytest
import torch

from architecture.blocks.attention import GroupedQueryAttention, document_causal_mask
from architecture.models import Scratch
from common.config.schemas import ScratchConfig
from common.types import AttentionImpl

END = 9


def test_mask_of_a_hand_written_row() -> None:
    idx = torch.tensor([[1, 1, 1, END, 2, 2, END, END, END]])
    doc = [0, 0, 0, 0, 1, 1, 1, 2, 3]
    expected = torch.tensor([[j <= i and doc[i] == doc[j] for j in range(9)] for i in range(9)])
    mask = document_causal_mask(idx, END)
    assert mask.shape == (1, 1, 9, 9) and mask.dtype == torch.bool
    assert torch.equal(mask[0, 0], expected)
    assert mask[0, 0, 7].sum() == 1 and mask[0, 0, 8].sum() == 1


def test_mask_without_an_end_token_is_causal() -> None:
    idx = torch.randint(0, END, (2, 7))
    assert torch.equal(document_causal_mask(idx, END), torch.ones(7, 7, dtype=torch.bool).tril().expand(2, 1, 7, 7))


def test_each_row_has_its_own_documents() -> None:
    mask = document_causal_mask(torch.tensor([[1, END, 2, 2], [1, 1, 1, 1]]), END)
    assert not mask[0, 0, 2, 0] and mask[1, 0, 2, 0]


def _cfg(impl: AttentionImpl, *, document_end_id: int | None = END) -> ScratchConfig:
    return ScratchConfig(
        architecture="scratch", context_length=32, embedding_dim=64, n_heads=4, n_kv_heads=2, n_transformer_layers=2,
        ffn_dim=96, vocab_size=136, tokenizer_vocab_size=130, attention_impl=impl, document_end_id=document_end_id,
    )


@pytest.mark.parametrize("impl", ["manual", "sdpa"])
def test_a_packed_row_gives_each_document_the_logits_it_has_alone(impl: AttentionImpl) -> None:
    torch.manual_seed(0)
    model = Scratch(_cfg(impl))
    a, b = [3, 4, 5, 6, 7, 8, 10, END], [11, 12, 13, 14, END]
    packed = model(torch.tensor([a + b + [END, END]]))[0]
    assert torch.allclose(packed[:8], model(torch.tensor([a]))[0], atol=1e-5)
    assert torch.allclose(packed[8:13], model(torch.tensor([b]))[0], atol=1e-5)


def test_manual_and_sdpa_agree_under_the_document_mask() -> None:
    torch.manual_seed(0)
    manual = GroupedQueryAttention(64, 8, 2, 32, attention_impl="manual")
    sdpa = GroupedQueryAttention(64, 8, 2, 32, attention_impl="sdpa")
    sdpa.load_state_dict(manual.state_dict())
    mask = document_causal_mask(torch.tensor([[1, 2, END, 3, 4, 5, END, END, 6, 7, 8, 1], [1] * 5 + [END] + [2] * 6]), END)
    x = torch.randn(2, 12, 64, requires_grad=True)
    out_manual, out_sdpa = manual(x, mask), sdpa(x, mask)
    assert torch.allclose(out_manual, out_sdpa, atol=1e-5)
    grad_manual, = torch.autograd.grad(out_manual.sum(), x)
    grad_sdpa, = torch.autograd.grad(out_sdpa.sum(), x)
    assert torch.allclose(grad_manual, grad_sdpa, atol=1e-5)


@pytest.mark.parametrize("impl", ["manual", "sdpa"])
def test_without_document_end_id_attention_crosses_documents(impl: AttentionImpl) -> None:
    torch.manual_seed(0)
    plain = Scratch(_cfg(impl, document_end_id=None))
    masked = Scratch(_cfg(impl))
    masked.load_state_dict(plain.state_dict())
    no_end = torch.randint(0, END, (2, 12))
    assert torch.allclose(plain(no_end), masked(no_end), atol=1e-6)
    with_end = torch.tensor([[1, 2, END, 3, 4]])
    assert not torch.allclose(plain(with_end)[:, 3:], masked(with_end)[:, 3:], atol=1e-4)


def test_masked_sdpa_expands_the_kv_heads_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    """On CUDA flash takes no mask and memory-efficient has no GQA: a mask plus enable_gqa runs on math unless cuDNN attention is preferred (H100 with cuDNN > 9.15.0)"""
    real = torch.nn.functional.scaled_dot_product_attention
    calls: list[tuple[int, int, dict]] = []

    def spy(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs) -> torch.Tensor:
        calls.append((q.shape[1], k.shape[1], kwargs))
        return real(q, k, v, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", spy)
    attention = GroupedQueryAttention(64, 8, 2, 32, attention_impl="sdpa")
    x = torch.randn(1, 6, 64)
    attention(x, document_causal_mask(torch.tensor([[1, END, 2, 3, END, 4]]), END))
    attention(x)
    (q_masked, kv_masked, masked), (q_plain, kv_plain, plain) = calls
    assert q_masked == kv_masked == 8 and not masked.get("enable_gqa", False) and not masked.get("is_causal", False)
    assert q_plain == 8 and kv_plain == 2 and plain["enable_gqa"] and plain["is_causal"] and "attn_mask" not in plain
