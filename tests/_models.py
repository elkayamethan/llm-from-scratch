from typing import TypeVar

import torch
from torch import nn

_M = TypeVar("_M", bound=nn.Module)


def scrambled(model: _M) -> _M:
    """
    Returns model in eval mode, with every weight matrix re-drawn at unit scale so its greedy tokens depend on the whole context

    Note: a freshly initialized model just repeats its last token, which would hide cache, padding and prompt bugs.
    """
    torch.manual_seed(0)
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.dim() > 1:
                parameter.normal_(0, parameter.shape[1] ** -0.5)
    return model.eval()
