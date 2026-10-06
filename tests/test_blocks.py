import math
import pytest
import torch
import torch.nn.functional as F

from torch import Tensor
from architecture.blocks.feedforward import SwiGLU
from architecture.blocks.normalization import RMSNorm
from architecture.blocks.positional import RotaryEmbedding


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
