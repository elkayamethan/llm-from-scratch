import torch.nn.functional as F

from torch import nn, Tensor


class SwiGLU(nn.Module):
    """Gated feed-forward without biases: down_proj(silu(gate_proj(x)) * up_proj(x))"""

    def __init__(self, dim: int, ffn_dim: int) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be > 0, received: {dim}")
        if ffn_dim <= 0:
            raise ValueError(f"ffn_dim must be > 0, received: {ffn_dim}")

        self.gate_proj = nn.Linear(in_features=dim, out_features=ffn_dim, bias=False)
        self.up_proj = nn.Linear(in_features=dim, out_features=ffn_dim, bias=False)
        self.down_proj = nn.Linear(in_features=ffn_dim, out_features=dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        hidden = gate * up

        return self.down_proj(hidden)
