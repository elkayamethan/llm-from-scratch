import math
import pytest
import torch
import torch.nn.functional as F

from torch import Tensor
from architecture.blocks.attention import GroupedQueryAttention, RelativeAttention
from architecture.blocks.feedforward import SwiGLU
from architecture.blocks.normalization import RMSNorm
from architecture.blocks.positional import RotaryEmbedding
from common.types import AttentionImpl


def test_rmsnorm_matches_reference() -> None:
    torch.manual_seed(0)
    norm = RMSNorm(16, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(16))
    x = torch.randn(3, 5, 16)
    assert torch.allclose(norm(x), F.rms_norm(x, (16,), norm.weight, eps=1e-6), atol=1e-6)
    assert torch.allclose(norm(x), x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt() * norm.weight, atol=1e-6)
    assert torch.allclose(RMSNorm(16, eps=0.5)(x), F.rms_norm(x, (16,), eps=0.5), atol=1e-6)


def test_rmsnorm_parameters() -> None:
    norm = RMSNorm(8)
    assert [name for name, _ in norm.named_parameters()] == ["weight"]
    assert torch.equal(norm.weight, torch.ones(8)) and norm.eps == 1e-6


def test_rmsnorm_computes_in_fp32_and_returns_the_input_dtype() -> None:
    torch.manual_seed(0)
    x = (torch.randn(4, 64) * 30).to(torch.bfloat16)
    out = RMSNorm(64)(x)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, RMSNorm(64)(x.float()).to(torch.bfloat16))


def test_swiglu_formula_and_shapes() -> None:
    torch.manual_seed(0)
    ffn = SwiGLU(16, 40)
    assert ffn.gate_proj.weight.shape == (40, 16) and ffn.up_proj.weight.shape == (40, 16)
    assert ffn.down_proj.weight.shape == (16, 40)
    assert all(m.bias is None for m in (ffn.gate_proj, ffn.up_proj, ffn.down_proj))
    x = torch.randn(2, 3, 16)
    gate, up = x @ ffn.gate_proj.weight.T, x @ ffn.up_proj.weight.T
    assert torch.allclose(ffn(x), (gate * torch.sigmoid(gate) * up) @ ffn.down_proj.weight.T, atol=1e-6)


def _complex_rope(x: Tensor, positions: Tensor, theta: float = 10000.0) -> Tensor:
    """Reference RoPE: features (i, i + half) form the complex number x_i + j*x_{i+half}, rotated by position * theta^(-2i/head_dim)"""
    head_dim = x.shape[-1]
    half = head_dim // 2
    inv_freq = theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    angles = positions.double()[:, None] * inv_freq
    z = torch.complex(x[..., :half].double(), x[..., half:].double()) * torch.polar(torch.ones_like(angles), angles)
    return torch.cat([z.real, z.imag], dim=-1).float()


def test_rope_is_a_complex_rotation_of_split_halves() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 3, 12, 8)
    assert torch.allclose(RotaryEmbedding(8, 32)(x), _complex_rope(x, torch.arange(12)), atol=1e-5)


def test_rope_pairs_feature_i_with_i_plus_32_at_head_dim_64() -> None:
    rope = RotaryEmbedding(64, 4096)
    i, position = 5, 1000
    x = torch.zeros(1, 1, position + 1, 64)
    x[..., position, i] = 1.0
    out = rope(x)[..., position, :]
    angle = position * 10000.0 ** (-2 * i / 64)
    assert out[..., i].item() == pytest.approx(math.cos(angle), abs=1e-5)
    assert out[..., i + 32].item() == pytest.approx(math.sin(angle), abs=1e-5)


def test_rope_position_zero_is_identity_and_norms_are_kept() -> None:
    x = torch.randn(1, 1, 16, 8)
    out = RotaryEmbedding(8, 16)(x)
    assert torch.allclose(out[..., 0, :], x[..., 0, :])
    assert torch.allclose(out.norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_rope_scores_depend_only_on_relative_position() -> None:
    torch.manual_seed(0)
    rope = RotaryEmbedding(16, 64)
    q = rope(torch.randn(1, 1, 1, 16).expand(1, 1, 64, 16))
    k = rope(torch.randn(1, 1, 1, 16).expand(1, 1, 64, 16))

    def score(m: int, n: int) -> float:
        return (q[..., m, :] * k[..., n, :]).sum().item()

    assert score(3, 1) == pytest.approx(score(40, 38), abs=1e-4)
    assert score(3, 1) != pytest.approx(score(3, 2), abs=1e-3)


def test_rope_of_a_prefix_matches_the_full_sequence() -> None:
    rope = RotaryEmbedding(8, 32)
    x = torch.randn(1, 2, 10, 8)
    assert torch.equal(rope(x)[..., :6, :], rope(x[..., :6, :]))


def test_rope_tables_are_not_saved_and_dtype_is_kept() -> None:
    rope = RotaryEmbedding(8, 16)
    assert rope.state_dict() == {} and rope.cos.dtype == torch.float32
    assert rope(torch.randn(1, 1, 4, 8).to(torch.bfloat16)).dtype == torch.bfloat16


def test_rope_rejects_sequences_longer_than_the_table() -> None:
    with pytest.raises(ValueError, match="max_positions"):
        RotaryEmbedding(8, 16)(torch.randn(1, 1, 17, 8))


def test_rope_at_explicit_positions_matches_the_full_table() -> None:
    rope = RotaryEmbedding(8, 32)
    x = torch.randn(2, 3, 10, 8)
    positions = torch.tensor([[6, 7, 8, 9], [0, 3, 5, 9]])
    picked = torch.stack([x[row, :, positions[row]] for row in range(2)])
    expected = torch.stack([rope(x)[row, :, positions[row]] for row in range(2)])
    assert torch.equal(rope(picked, positions=positions), expected)


def test_rope_needs_one_position_per_row_and_token() -> None:
    with pytest.raises(ValueError, match=r"positions must have shape \(batch, num_tokens\) = \(2, 4\), received: \(2, 3\)"):
        RotaryEmbedding(8, 32)(torch.randn(2, 1, 4, 8), positions=torch.zeros(2, 3, dtype=torch.long))


def _attention(impl: AttentionImpl) -> GroupedQueryAttention:
    torch.manual_seed(0)
    attention = GroupedQueryAttention(64, 8, 2, 32, attention_impl=impl)
    with torch.no_grad():
        attention.q_norm.weight.uniform_(0.5, 1.5)
        attention.k_norm.weight.uniform_(0.5, 1.5)
    return attention


def test_attention_shapes_and_no_biases() -> None:
    attention = _attention("manual")
    assert attention.W_q.weight.shape == (64, 64) and attention.final_proj.weight.shape == (64, 64)
    assert attention.W_k.weight.shape == (16, 64) and attention.W_v.weight.shape == (16, 64)
    assert attention.q_norm.weight.shape == (8,) and attention.k_norm.weight.shape == (8,)
    assert not any(name.endswith("bias") for name, _ in attention.named_parameters())


def test_attention_matches_an_explicit_grouped_reference() -> None:
    attention = _attention("manual")
    x = torch.randn(1, 6, 64)

    def rms(t: Tensor, w: Tensor) -> Tensor:
        return t / (t.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt() * w

    q = (x @ attention.W_q.weight.T).view(1, 6, 8, 8).transpose(1, 2)
    k = (x @ attention.W_k.weight.T).view(1, 6, 2, 8).transpose(1, 2)
    v = (x @ attention.W_v.weight.T).view(1, 6, 2, 8).transpose(1, 2)
    q = _complex_rope(rms(q, attention.q_norm.weight), torch.arange(6))
    k = _complex_rope(rms(k, attention.k_norm.weight), torch.arange(6))
    heads = []
    for h in range(8):
        kv = h // 4
        scores = (q[0, h] @ k[0, kv].T / math.sqrt(8)).masked_fill(torch.ones(6, 6, dtype=torch.bool).triu(1), -math.inf)
        heads.append(torch.softmax(scores, dim=-1) @ v[0, kv])
    expected = torch.cat(heads, dim=-1) @ attention.final_proj.weight.T
    assert torch.allclose(attention(x)[0], expected, atol=1e-5)


@pytest.mark.parametrize("num_tokens", [32, 13])
def test_manual_and_sdpa_agree(num_tokens: int) -> None:
    manual, sdpa = _attention("manual"), _attention("sdpa")
    sdpa.load_state_dict(manual.state_dict())
    x = torch.randn(2, num_tokens, 64, requires_grad=True)
    out_manual, out_sdpa = manual(x), sdpa(x)
    assert torch.allclose(out_manual, out_sdpa, atol=1e-5)
    grad_manual, = torch.autograd.grad(out_manual.sum(), x)
    grad_sdpa, = torch.autograd.grad(out_sdpa.sum(), x)
    assert torch.allclose(grad_manual, grad_sdpa, atol=1e-5)


def test_attention_state_dict_keys_match_across_impls() -> None:
    assert _attention("manual").state_dict().keys() == _attention("sdpa").state_dict().keys()


def test_attention_is_causal() -> None:
    attention = _attention("manual")
    x = torch.randn(1, 10, 64)
    y = x.clone()
    y[:, 6:] = torch.randn(1, 4, 64)
    assert torch.allclose(attention(x)[:, :6], attention(y)[:, :6], atol=1e-6)


@pytest.mark.parametrize("impl", ["manual", "sdpa"])
def test_attention_runs_under_bf16_autocast(impl: AttentionImpl) -> None:
    attention = _attention(impl)
    x = torch.randn(2, 16, 64)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = attention(x)
    assert out.dtype == torch.bfloat16
    assert torch.allclose(out.float(), attention(x), atol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_flash_kernel_takes_grouped_queries() -> None:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    attention = GroupedQueryAttention(1280, 20, 5, 4096, attention_impl="sdpa").cuda()
    x = torch.randn(2, 4096, 1280, device="cuda", requires_grad=True)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast("cuda", dtype=torch.bfloat16):
        out = attention(x)
        out.float().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_document_masked_attention_runs_on_the_memory_efficient_kernel() -> None:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from architecture.blocks.attention import document_causal_mask

    attention = GroupedQueryAttention(1280, 20, 5, 4096, attention_impl="sdpa").cuda()
    idx = torch.randint(0, 50000, (2, 4096), device="cuda")
    idx[:, ::700] = 50256
    x = torch.randn(2, 4096, 1280, device="cuda", requires_grad=True)
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION), torch.autocast("cuda", dtype=torch.bfloat16):
        out = attention(x, document_causal_mask(idx, 50256))
        out.float().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def _relative() -> RelativeAttention:
    torch.manual_seed(0)
    attention = RelativeAttention(32, 4, 6)
    with torch.no_grad():
        attention.q_norm.weight.uniform_(0.5, 1.5)
        attention.k_norm.weight.uniform_(0.5, 1.5)
    return attention


def test_relative_attention_matches_the_shaw_formula() -> None:
    attn = _relative()
    x = torch.randn(2, 6, 32)
    split = lambda t: t.view(2, 6, 4, 8).transpose(1, 2)
    q = attn.q_norm(split(attn.W_q(x)))
    k = attn.k_norm(split(attn.W_k(x)))
    v = split(attn.W_v(x))
    q_ij = q[:, :, :, None, :] + attn.pos_q
    k_ij = k[:, :, None, :, :] + attn.pos_k
    v_ij = v[:, :, None, :, :] + attn.pos_v
    weights = torch.softmax((q_ij * k_ij).sum(-1) / math.sqrt(8), dim=-1)
    context = (weights[..., None] * v_ij).sum(dim=3).transpose(1, 2).reshape(2, 6, 32)
    assert torch.allclose(attn(x), attn.final_proj(context), atol=1e-5)


def test_relative_attention_position_comes_only_from_the_position_vectors() -> None:
    attn = _relative()
    x, perm = torch.randn(1, 6, 32), torch.tensor([3, 0, 5, 1, 4, 2])
    assert not torch.allclose(attn(x)[:, perm], attn(x[:, perm]), atol=1e-4)
    with torch.no_grad():
        for p in (attn.pos_q, attn.pos_k, attn.pos_v):
            p.zero_()
    assert torch.allclose(attn(x)[:, perm], attn(x[:, perm]), atol=1e-5)


def test_relative_attention_is_bidirectional() -> None:
    attn = _relative()
    x = torch.randn(1, 6, 32)
    y = x.clone()
    y[:, -1] += 1.0
    assert not torch.allclose(attn(x)[:, 0], attn(y)[:, 0])


def test_relative_attention_parameters_and_length_check() -> None:
    attn = RelativeAttention(32, 4, 6)
    shapes = {name: tuple(p.shape) for name, p in attn.named_parameters()}
    assert shapes["pos_q"] == shapes["pos_k"] == shapes["pos_v"] == (6, 6, 8)
    assert not any(name.endswith("bias") for name in shapes)
    with pytest.raises(ValueError, match="num_positions"):
        attn(torch.randn(1, 5, 32))


def test_relative_attention_runs_under_bf16_autocast() -> None:
    attn = _relative()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = attn(torch.randn(2, 6, 32))
    assert out.dtype == torch.bfloat16 and torch.isfinite(out.float()).all()
