from pydantic import BaseModel, ConfigDict, Field, model_validator
from common.types import AttentionImpl


class AttentionConfig(BaseModel):
    """Attention parameters shared by every architecture"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    
    context_length: int = Field(gt=0)
    embedding_dim: int = Field(gt=0)
    n_heads: int = Field(gt=0)
    attention_impl: AttentionImpl

    @property
    def head_dim(self) -> int:
        return self.embedding_dim // self.n_heads

    @model_validator(mode="after")
    def check_embedding_dim_and_n_heads(self) -> "AttentionConfig":
        if self.embedding_dim % self.n_heads != 0:
            raise ValueError(f"embedding_dim must be divisible by n_heads, received: embedding_dim={self.embedding_dim}, n_heads={self.n_heads}")

        head_dim = self.embedding_dim // self.n_heads
        if self.attention_impl == "sdpa" and (head_dim % 8 != 0 or head_dim > 256):
            raise ValueError(f"When attention_impl is 'sdpa', head_dim must be a multiple of 8 and <= 256, received: embedding_dim={self.embedding_dim}, n_heads={self.n_heads}")

        return self


class GPT2TransformerConfig(AttentionConfig):
    """Configuration of a GPT2-style transformer block"""

    drop_rate: float = Field(ge=0.0, lt=1.0)
    kqv_bias: bool


class ScratchTransformerConfig(AttentionConfig):
    """Configuration of a Scratch-style transformer block"""

    n_kv_heads: int = Field(gt=0)
    ffn_dim: int = Field(gt=0)
    rope_theta: float = Field(gt=0, default=10000.0)
    norm_eps: float = Field(gt=0, default=1e-6)

    @model_validator(mode="after")
    def check_heads(self) -> "ScratchTransformerConfig":
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for rotary embeddings, received: head_dim={self.head_dim}")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads must be divisible by n_kv_heads, received: n_heads={self.n_heads}, n_kv_heads={self.n_kv_heads}")

        return self


class ChessTransformerConfig(AttentionConfig):
    """Configuration of a chess transformer block"""

    ffn_dim: int = Field(gt=0)
    norm_eps: float = Field(gt=0, default=1e-6)

    @model_validator(mode="after")
    def check_attention_impl(self) -> "ChessTransformerConfig":
        if self.attention_impl != "manual":
            raise ValueError(f"attention_impl must be 'manual', relative attention has no SDPA path, received: {self.attention_impl}")

        return self
