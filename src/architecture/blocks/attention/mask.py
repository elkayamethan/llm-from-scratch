import torch

from torch import Tensor


def document_causal_mask(idx: Tensor, end_id: int) -> Tensor:
    """
    Returns a (batch, 1, T, T) bool mask, True where query i can attend to key j: j <= i and both in the same document

    Note: a document ends with end_id (inclusive).
    """

    is_end = idx == end_id
    document = is_end.cumsum(dim=1) - is_end.long()
    num_tokens = idx.shape[1]
    causal = torch.ones(num_tokens, num_tokens, dtype=torch.bool, device=idx.device).tril()

    return (causal & (document[:, :, None] == document[:, None, :]))[:, None]
