import torch
import torch.nn.functional as F

from torch import nn, Tensor
from common.types import AttentionImpl
from typing import get_args
from architecture.blocks.positional import RotaryEmbedding
from architecture.blocks.normalization import RMSNorm
from architecture.blocks.attention.cache import KVCache


class GroupedQueryAttention(nn.Module):
    """
    A causal grouped-query attention module without biases, with RMSNorm -> RoPE (for q,k).
    
    Note: query heads share key/value heads in contiguous groups.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        num_kv_heads: int,
        context_length: int,
        *,
        rope_theta: float = 10000.0,
        norm_eps: float = 1e-6,
        attention_impl: AttentionImpl = "manual",
    ) -> None:
        super().__init__()
        if num_heads <= 0:
            raise ValueError(f"num_heads must be > 0, received: {num_heads}")
        if num_kv_heads <= 0:
            raise ValueError(f"num_kv_heads must be > 0, received: {num_kv_heads}")
        if embedding_dim % num_heads != 0:
            raise ValueError(f"embedding_dim must be divisible by num_heads, received: embedding_dim={embedding_dim}, num_heads={num_heads}")
        if num_heads % num_kv_heads != 0:
            raise ValueError(f"num_heads must be divisible by num_kv_heads, received: num_heads={num_heads}, num_kv_heads={num_kv_heads}")
        if attention_impl not in get_args(AttentionImpl):
            raise ValueError(f"attention_impl must be one of {get_args(AttentionImpl)}, received: {attention_impl}")

        self.attention_impl = attention_impl
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = embedding_dim // num_heads
        self.context_length = context_length

        self.W_k = nn.Linear(in_features=embedding_dim, out_features=self.head_dim * self.num_kv_heads, bias=False)
        self.W_q = nn.Linear(in_features=embedding_dim, out_features=embedding_dim, bias=False)
        self.W_v = nn.Linear(in_features=embedding_dim, out_features=self.head_dim * self.num_kv_heads, bias=False)
        self.final_proj = nn.Linear(in_features=embedding_dim, out_features=embedding_dim, bias=False)

        self.positional_embedding = RotaryEmbedding(self.head_dim, context_length, theta=rope_theta)
        self.q_norm = RMSNorm(dim=self.head_dim, eps=norm_eps)
        self.k_norm = RMSNorm(dim=self.head_dim, eps=norm_eps)

        if attention_impl == "manual":
            self.mask: Tensor
            self.register_buffer(
                'mask',
                torch.triu(torch.ones(context_length, context_length, dtype=torch.bool), diagonal=1),
                persistent=False,
            )

    def forward(self, x: Tensor, attn_mask: Tensor | None = None, *, cache: KVCache | None = None, layer: int = 0) -> Tensor:
        """
        Attends causally, or within attn_mask ((batch, 1, T, keys) bool mask - True where attention is allowed)

        Note: with a cache, keys and values go into its slots first, and the queries attend over the slots it returns, within attn_mask.
        Note: decoding from a cache needs attn_mask (is_causal assumes the queries start at position 0, so a single new query would see only the first key).
        """

        if cache is not None and cache.length > 0 and attn_mask is None:
            raise ValueError("decoding from a cache needs attn_mask, received: attn_mask=None")
        
        batch_size, num_tokens, _ = x.shape

        keys: Tensor = self.W_k(x)
        queries: Tensor = self.W_q(x)
        values: Tensor = self.W_v(x)

        keys = keys.view(batch_size, num_tokens, self.num_kv_heads, self.head_dim).transpose(1,2)
        queries = queries.view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1,2)
        values = values.view(batch_size, num_tokens, self.num_kv_heads, self.head_dim).transpose(1,2)
        
        positions = None if cache is None or cache.positions is None else cache.positions[:, None] + torch.arange(num_tokens, device=x.device)
        q: Tensor = self.positional_embedding(self.q_norm(queries), positions=positions)
        k: Tensor = self.positional_embedding(self.k_norm(keys), positions=positions)
        if cache is not None:
            k, values = cache.update(layer, k, values)

        if self.attention_impl == "manual":
            context_vectors = self._manual_attention(q, k, values, num_tokens, attn_mask)
        else:
            context_vectors = self._sdpa_attention(q, k, values, attn_mask)
        context_vectors = context_vectors.reshape(batch_size, num_tokens, self.embedding_dim)

        return self.final_proj(context_vectors)


    def _manual_attention(self, queries: Tensor, keys: Tensor, values: Tensor, num_tokens: int, attn_mask: Tensor | None = None) -> Tensor:
        """Manually computes grouped attention"""
        
        keys = keys.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
        values = values.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)

        attention_scores = queries @ keys.transpose(2, 3)
        attention_scores_masked = attention_scores.masked_fill(
            mask=self.mask[:num_tokens, :num_tokens] if attn_mask is None else ~attn_mask,
            value=-torch.inf,
        )
        attention_weights = torch.softmax(
            attention_scores_masked / self.head_dim**0.5,
            dim=-1,
        )
        context_vectors = (attention_weights @ values).transpose(1,2)
        
        return context_vectors

    def _sdpa_attention(self, queries: Tensor, keys: Tensor, values: Tensor, attn_mask: Tensor | None = None) -> Tensor:
        """
        Fused implementation using 'F.scaled_dot_product_attention', uses flash attention on CUDA with bf16/fp16.
        
        Note: falls back to unfused on MPS/CPU or when head_dim % 8 != 0 or head_dim > 256.
        Note: with attn_mask, keys and values are expanded here (otherwise torch can fall back to math kernel).
        """
        
        if attn_mask is None:
            context_vectors = F.scaled_dot_product_attention(queries, keys, values, is_causal=True, enable_gqa=True)
        else:
            context_vectors = F.scaled_dot_product_attention(
                queries,
                keys.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1),
                values.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1),
                attn_mask=attn_mask,
            )

        return context_vectors.transpose(1,2)
