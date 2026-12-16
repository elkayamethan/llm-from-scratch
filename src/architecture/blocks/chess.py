from torch import nn, Tensor
from common.config.schemas import ChessTransformerConfig
from architecture.blocks.attention import RelativeAttention
from architecture.blocks.feedforward import SwiGLU
from architecture.blocks.normalization import RMSNorm


class ChessTransformer(nn.Module):
    """A chess transformer block, using SwiGLU, RMSNorm and Relative Attention."""

    def __init__(self, cfg: ChessTransformerConfig) -> None:
        super().__init__()

        self.attention = RelativeAttention(
            embedding_dim=cfg.embedding_dim,
            num_heads=cfg.n_heads,
            num_positions=cfg.context_length,
            norm_eps=cfg.norm_eps,
        )
        self.ff = SwiGLU(cfg.embedding_dim, cfg.ffn_dim)
        self.attention_norm = RMSNorm(cfg.embedding_dim, eps=cfg.norm_eps)
        self.ff_norm = RMSNorm(cfg.embedding_dim, eps=cfg.norm_eps)

    def forward(self, x: Tensor) -> Tensor:
        h = self.attention(self.attention_norm(x)) + x

        return self.ff(self.ff_norm(h)) + h
