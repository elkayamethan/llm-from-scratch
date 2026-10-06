import torch
import torch.nn.functional as F

from architecture.blocks.feedforward import SwiGLU
from architecture.blocks.normalization import RMSNorm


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
