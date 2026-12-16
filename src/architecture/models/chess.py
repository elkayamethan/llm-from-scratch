import math

from torch import nn, Tensor
from common.config.schemas import ChessConfig
from architecture.blocks import ChessTransformer
from architecture.blocks.normalization import RMSNorm


class ChessNet(nn.Module):
    """
    A board value network, with bidirectional relative attention blocks, mean over the tokens and value-bin logits.

    Note: forward returns logits of shape (batch, 1, value_bins).
    Note: the value head starts at zero (a fresh model predicts uniform distribution).
    """

    def __init__(self, cfg: ChessConfig) -> None:
        super().__init__()

        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.embedding_dim)
        self.transformer_blocks = nn.ModuleList([ChessTransformer(cfg) for _ in range(cfg.n_transformer_layers)])
        self.final_norm = RMSNorm(cfg.embedding_dim, eps=cfg.norm_eps)
        self.value_head = nn.Linear(cfg.embedding_dim, cfg.value_bins, bias=False)

        # Order matters
        self.apply(self._init_weights)
        self._init_transformer_blocks()
        nn.init.zeros_(self.value_head.weight)

    def forward(self, idx: Tensor) -> Tensor:
        x = self.token_embedding(idx)
        for block in self.transformer_blocks:
            x = block(x)
        x = self.final_norm(x)

        return self.value_head(x.mean(dim=-2, keepdim=True))


    def _init_weights(self, module: nn.Module) -> None:
        """N(0, 0.02) for every linear and embedding weight (RMSNorm scales keep their ones)"""

        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _init_transformer_blocks(self) -> None:
        """Re-draws the two projections that write into the residual stream with std 0.02 / sqrt(2 * n_layers)"""

        std = 0.02 / math.sqrt(2 * len(self.transformer_blocks))
        for module in self.transformer_blocks:
            assert isinstance(module, ChessTransformer), f"Expected 'ChessTransformer' modules in self.transformer_blocks, received: {type(module).__name__}"
            nn.init.normal_(module.attention.final_proj.weight, mean=0.0, std=std)
            nn.init.normal_(module.ff.down_proj.weight, mean=0.0, std=std)
