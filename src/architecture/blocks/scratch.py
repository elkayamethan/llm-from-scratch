from torch import nn, Tensor
from architecture.blocks.feedforward import SwiGLU
from architecture.blocks.attention import GroupedQueryAttention, KVCache
from architecture.blocks.normalization import RMSNorm
from common.config.schemas import ScratchTransformerConfig


class ScratchTransformer(nn.Module):
    """A 'scratch' transformer block, using SwiGLU, RMSNorm and GQA."""

    def __init__(self, cfg: ScratchTransformerConfig) -> None:
        super().__init__()

        self.attention = GroupedQueryAttention(
            embedding_dim=cfg.embedding_dim,
            num_heads=cfg.n_heads,
            num_kv_heads=cfg.n_kv_heads,
            context_length=cfg.context_length,
            rope_theta=cfg.rope_theta,
            norm_eps=cfg.norm_eps,
            attention_impl=cfg.attention_impl,
        )
        self.ff = SwiGLU(cfg.embedding_dim, cfg.ffn_dim)

        self.attention_norm = RMSNorm(cfg.embedding_dim, eps=cfg.norm_eps)
        self.ff_norm = RMSNorm(cfg.embedding_dim, eps=cfg.norm_eps)

    def forward(self, x: Tensor, attn_mask: Tensor | None = None, *, cache: KVCache | None = None, layer: int = 0) -> Tensor:
        shortcut = x
        x = self.attention_norm(x)
        x = self.attention(x, attn_mask, cache=cache, layer=layer)
        x = x + shortcut

        shortcut = x
        x = self.ff_norm(x)
        x = self.ff(x)
        x = x + shortcut

        return x
