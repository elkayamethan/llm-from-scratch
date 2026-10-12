import math
import torch

from collections.abc import Sequence
from torch import nn, Tensor
from common.config.schemas import ScratchConfig
from architecture.blocks import ScratchTransformer
from architecture.blocks.attention import document_causal_mask, KVCache
from architecture.blocks.normalization import RMSNorm

class Scratch(nn.Module):
    """
    A 'Scratch' model

    Note: logits are computed over the padded vocab_size rows, then cut to the first tokenizer_vocab_size.
    Note: with document_end_id set, attention never crosses the end of a document.
    """

    def __init__(self, cfg: ScratchConfig) -> None:
        super().__init__()

        self.tokenizer_vocab_size = cfg.tokenizer_vocab_size
        self.context_length = cfg.context_length
        self.document_end_id = cfg.document_end_id
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.embedding_dim)
        self.transformer_blocks = nn.ModuleList([ScratchTransformer(cfg) for _ in range(cfg.n_transformer_layers)])
        self.final_norm = RMSNorm(cfg.embedding_dim, eps=cfg.norm_eps)
        self.out = nn.Linear(cfg.embedding_dim, cfg.vocab_size, bias=False)

        self.out.weight = self.token_embedding.weight

        # Order matters
        self.apply(self._init_weights)
        self._init_transformer_blocks()

    def forward(self, idx: Tensor, *, cache: KVCache | None = None) -> Tensor:
        """
        Returns the logits of every position of idx

        Note: with a cache, idx is the batch of prompts first, then one new token per row.
        """

        if cache is not None and cache.length > 0:
            attn_mask = cache.decoding_mask()
        elif self.document_end_id is not None:
            attn_mask = document_causal_mask(idx, self.document_end_id)
        else:
            attn_mask = None

        x = self.token_embedding(idx)
        for layer, block in enumerate(self.transformer_blocks):
            x = block(x, attn_mask, cache=cache, layer=layer)
        if cache is not None:
            cache.advance(idx.shape[1])
        x = self.final_norm(x)
        logits = self.out(x)

        return logits[..., :self.tokenizer_vocab_size]

    def new_kv_cache(self, lengths: Sequence[int], max_positions: int) -> KVCache:
        """Returns an empty cache for prompts of these lengths, with room for max_positions slots per row"""

        if max_positions > self.context_length:
            raise ValueError(f"max_positions must be <= context_length, received: max_positions={max_positions}, context_length={self.context_length}")

        return KVCache(len(self.transformer_blocks), lengths, max_positions)

    def _init_weights(self, module: nn.Module) -> None:
        """N(0, 0.02) for every linear and embedding weight (RMSNorm scales keep their ones)"""

        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _init_transformer_blocks(self) -> None:
        """Re-draws the two projections that write into the residual stream with std 0.02 / sqrt(2 * n_layers)"""

        std = 0.02 / math.sqrt(2 * len(self.transformer_blocks))
        for module in self.transformer_blocks:
            assert isinstance(module, ScratchTransformer), f"Expected 'ScratchTransformer' modules in self.transformer_blocks, received: {type(module).__name__}"
            nn.init.normal_(module.attention.final_proj.weight, mean=0.0, std=std)
            nn.init.normal_(module.ff.down_proj.weight, mean=0.0, std=std)

    @torch.no_grad()
    def init_new_token_rows_(self, old_vocab_size: int) -> None:
        """
        Sets token embedding rows [old_vocab_size, tokenizer_vocab_size) to the mean of rows [0, old_vocab_size), in place

        Note: the output head is tied, so it predicts the new tokens from the same rows.
        """

        if not 0 < old_vocab_size <= self.tokenizer_vocab_size:
            raise ValueError(f"0 < old_vocab_size <= tokenizer_vocab_size must hold, received: old_vocab_size={old_vocab_size}, tokenizer_vocab_size={self.tokenizer_vocab_size}")

        weight = self.token_embedding.weight
        weight[old_vocab_size:self.tokenizer_vocab_size] = weight[:old_vocab_size].mean(dim=0)
