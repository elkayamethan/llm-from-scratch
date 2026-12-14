import torch

from torch import nn, Tensor
from architecture.blocks.normalization import RMSNorm


class RelativeAttention(nn.Module):
    """
    Bidirectional multi-head attention module, with relative position vectors shared by all heads (Shaw relative attention),
    and QK-norm, over a fixed-sized input.

    Attention scores are:
        score_ij = (q_i + pos_q_ij) dot (k_j + pos_k_ij) / sqrt(head_dim)

    Context vectors are:
        context_vec_i = sum_j (w_ij(v_j + pos_v_ij))
    """

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        num_positions: int,
        *,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if num_heads <= 0:
            raise ValueError(f"num_heads must be > 0, received: {num_heads}")
        if embedding_dim % num_heads != 0:
            raise ValueError(f"embedding_dim must be divisible by num_heads, received: embedding_dim={embedding_dim}, num_heads={num_heads}")
        if num_positions <= 0:
            raise ValueError(f"num_positions must be > 0, received: {num_positions}")

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.num_positions = num_positions
        self.head_dim = embedding_dim // num_heads

        self.W_q = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.W_k = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.W_v = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.final_proj = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=norm_eps)

        self.pos_q = nn.Parameter(torch.empty(num_positions, num_positions, self.head_dim).normal_(mean=0.0, std=0.02))
        self.pos_k = nn.Parameter(torch.empty(num_positions, num_positions, self.head_dim).normal_(mean=0.0, std=0.02))
        self.pos_v = nn.Parameter(torch.empty(num_positions, num_positions, self.head_dim).normal_(mean=0.0, std=0.02))

    def forward(self, x: Tensor) -> Tensor:
        """Attends every position to every position, returns (batch, num_positions, embedding_dim)."""

        batch_size, num_tokens, _ = x.shape
        if num_tokens != self.num_positions:
            raise ValueError(f"num_tokens must equal num_positions, received: num_tokens={num_tokens}, num_positions={self.num_positions}")

        queries: Tensor = self.W_q(x)
        keys: Tensor = self.W_k(x)
        values: Tensor = self.W_v(x)

        queries = queries.view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        keys = keys.view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values = values.view(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        q: Tensor = self.q_norm(queries)
        k: Tensor = self.k_norm(keys)

        # calculates (q_i + pos_q_ij) dot (k_j + pos_k_ij) term by term after opening the brackets (evaluating directly costs too much memory)
        scores = q @ k.transpose(2, 3)
        scores += torch.einsum("bhid,ijd->bhij", q, self.pos_k)
        scores += torch.einsum("ijd,bhjd->bhij", self.pos_q, k)
        scores += torch.einsum("ijd,ijd->ij", self.pos_q, self.pos_k)

        scores = scores / self.head_dim**0.5
        weights = torch.softmax(scores, dim=-1)

        # as with the attention scores - again calculating term by term
        context_term_1 = weights @ values
        context_term_2 = torch.einsum("bhij,ijd->bhid", weights, self.pos_v)

        context_vectors = context_term_1 + context_term_2
        context_vectors = context_vectors.transpose(1, 2).reshape(batch_size, num_tokens, self.embedding_dim)

        return self.final_proj(context_vectors)
