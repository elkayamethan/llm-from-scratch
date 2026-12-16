from pydantic import Field, BaseModel, ConfigDict, Discriminator, Tag, model_validator
from typing import Annotated, Any, Literal
from common.config.schemas.transformer import ChessTransformerConfig, GPT2TransformerConfig, ScratchTransformerConfig


class ArchitectureConfig(BaseModel):
    """Generic LLM architecture base class, holds model-level fields shared by every architecture"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    vocab_size: int = Field(gt=0)
    n_transformer_layers: int = Field(gt=0)


class GPTConfig(GPT2TransformerConfig, ArchitectureConfig):
    """Configuration of a GPT2-style model"""

    architecture: Literal["gpt2"] = "gpt2"


class ScratchConfig(ScratchTransformerConfig, ArchitectureConfig):
    """Configuration of a Scratch-style model"""

    architecture: Literal["scratch"] = "scratch"
    tokenizer_vocab_size: int = Field(gt=0)
    document_end_id: int | None = Field(ge=0, default=None)

    @model_validator(mode="after")
    def check_vocabs(self) -> "ScratchConfig":
        if self.tokenizer_vocab_size > self.vocab_size:
            raise ValueError(f"tokenizer_vocab_size must be <= vocab_size, received: tokenizer_vocab_size={self.tokenizer_vocab_size}, vocab_size={self.vocab_size}")
        if self.document_end_id is not None and self.document_end_id >= self.tokenizer_vocab_size:
            raise ValueError(f"document_end_id must be < tokenizer_vocab_size, received: document_end_id={self.document_end_id}, tokenizer_vocab_size={self.tokenizer_vocab_size}")

        return self


class ChessConfig(ChessTransformerConfig, ArchitectureConfig):
    """Configuration of a chess value network: vocab_size is the board token vocabulary, context_length the board token count"""

    architecture: Literal["chess"] = "chess"
    value_bins: int = Field(gt=1, default=127)

    @model_validator(mode="after")
    def check_value_bins(self) -> "ChessConfig":
        if self.value_bins % 2 == 0:
            raise ValueError(f"value_bins must be odd (0.5 should sit at a bin's center), received: {self.value_bins}")

        return self


def _architecture_of(value: Any) -> str:
    """Returns the architecture tag of a model config or of its dump (dumps written before the tag existed are GPT2)"""
    if isinstance(value, dict):
        return value.get("architecture", "gpt2")
    return getattr(value, "architecture", "gpt2")


ModelConfig = Annotated[
    Annotated[GPTConfig, Tag("gpt2")] | Annotated[ScratchConfig, Tag("scratch")] | Annotated[ChessConfig, Tag("chess")],
    Discriminator(_architecture_of),
]
