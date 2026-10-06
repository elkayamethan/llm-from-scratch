import torch

from torch import nn, Tensor

class RMSNorm(nn.Module):
    """
    Root mean square normalization, 'gamma' is stored as self.weight.

    Computation happens in fp32 and converted back to the input's dtype on return.
    """

    def __init__(self, dim: int, *, eps: float = 1e-6) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be > 0, received: {dim}")
        if eps <= 0:
            raise ValueError(f"eps must be > 0, received: {eps}")

        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        x_fp32 = x.to(dtype=torch.float32)
        inv_rms = (x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps).rsqrt()

        return ((x_fp32 * inv_rms) * self.weight).to(x.dtype)
