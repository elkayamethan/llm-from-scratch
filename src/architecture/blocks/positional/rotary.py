import torch

from torch import nn, Tensor


class RotaryEmbedding(nn.Module):
    """
    RoPE, split-half layout.

    Note:
        angles are calculated in fp64, and stored in non-persistent buffers in fp32,
        the forward pass is also calculated in fp32 but is casted back to the input's dtype on return.
    """

    def __init__(self, head_dim: int, max_positions: int, *, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError(f"head_dim must be positive and even, received: {head_dim}")
        if max_positions <= 0:
            raise ValueError(f"max_positions must be > 0, received: {max_positions}")
        if theta <= 0:
            raise ValueError(f"theta must be > 0, received: {theta}")

        self.half_dim = head_dim // 2
        self.max_positions = max_positions

        angular_freq = torch.pow(theta, (-1) * torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
        angles = torch.outer(torch.arange(0, max_positions, dtype=torch.float64), angular_freq)

        self.cos: Tensor
        self.register_buffer("cos", angles.cos().to(torch.float32), persistent=False)
        self.sin: Tensor
        self.register_buffer("sin", angles.sin().to(torch.float32), persistent=False)

    def forward(self, x: Tensor, *, positions: Tensor | None = None) -> Tensor:
        """
        Rotates (batch, ..., num_tokens, head_dim) as positions 0..num_tokens-1, or at 'positions' (batch, num_tokens).

        Note: 'positions' range is not validated (that would sync the device on every call).
        """

        num_tokens = x.shape[-2]

        if positions is None:
            if num_tokens > self.max_positions:
                raise ValueError(f"num_tokens must be <= max_positions, received: num_tokens={num_tokens}, max_positions={self.max_positions}")
            cos, sin = self.cos[:num_tokens], self.sin[:num_tokens]
        else:
            if positions.shape != (x.shape[0], num_tokens):
                raise ValueError(f"positions must have shape (batch, num_tokens) = {(x.shape[0], num_tokens)}, received: {tuple(positions.shape)}")
            cos, sin = self.cos[positions].unsqueeze(1), self.sin[positions].unsqueeze(1)

        x_fp32 = x.float()
        x1, x2 = x_fp32[..., :self.half_dim], x_fp32[..., self.half_dim:]
        out1 = (x1 * cos) - (x2 * sin)
        out2 = (x2 * cos) + (x1 * sin)

        return torch.cat([out1,out2], dim=-1).to(x.dtype)
