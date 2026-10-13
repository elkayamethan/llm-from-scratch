import torch

from collections.abc import Sequence
from torch import nn


@torch.no_grad()
def continuation_logprobs(
    model: nn.Module,
    requests: Sequence[tuple[Sequence[int], Sequence[int]]],
    context_length: int,
    *,
    max_batch_tokens: int = 4096,
    autocast_dtype: torch.dtype | None = None,
) -> list[tuple[float, bool]]:
    """
    Returns the continuation's summed log-probability and whether greedy decoding would produce it (per (context, continuation)).

    Note: context + continuation is cut from the left to its last context_length + 1 tokens.
    Note: requests run longest first, right-padded into batches of at most max_batch_tokens positions, and log-probabilities are calculated in fp32.
    """

    for index, (context, continuation) in enumerate(requests):
        if not context or not continuation:
            raise ValueError(f"every request needs a context and a continuation, received: request {index} with lengths {(len(context), len(continuation))}")
        if len(continuation) > context_length:
            raise ValueError(f"a continuation must fit in context_length, received: {len(continuation)} tokens in request {index}, context_length={context_length}")
    if max_batch_tokens < context_length:
        raise ValueError(f"max_batch_tokens must be >= context_length, received: max_batch_tokens={max_batch_tokens}, context_length={context_length}")

    device = next(model.parameters()).device
    inputs = [(list(context) + list(continuation))[-(context_length + 1):-1] for context, continuation in requests]
    order = sorted(range(len(requests)), key=lambda index: len(inputs[index]), reverse=True)
    results: list[tuple[float, bool]] = [(0.0, False)] * len(requests)

    is_training = model.training
    model.eval()
    try:
        start = 0
        while start < len(order):
            width = len(inputs[order[start]])
            batch = order[start:start + max_batch_tokens // width]
            start += len(batch)

            x = torch.zeros(len(batch), width, dtype=torch.long)
            rows: list[int] = []
            positions: list[int] = []
            targets: list[int] = []
            for row, index in enumerate(batch):
                tokens, continuation = inputs[index], requests[index][1]
                x[row, :len(tokens)] = torch.tensor(tokens)
                rows += [row] * len(continuation)
                positions += range(len(tokens) - len(continuation), len(tokens))
                targets += continuation

            with torch.autocast(device_type=device.type, dtype=autocast_dtype or torch.float32, enabled=autocast_dtype is not None):
                logits = model(x.to(device))
            selected = logits[torch.tensor(rows, device=device), torch.tensor(positions, device=device)].float()
            target_ids = torch.tensor(targets, device=device)
            token_logprobs = selected.log_softmax(dim=-1).gather(1, target_ids[:, None]).squeeze(1).tolist()
            token_hits = (selected.argmax(dim=-1) == target_ids).tolist()

            offset = 0
            for index in batch:
                count = len(requests[index][1])
                results[index] = (sum(token_logprobs[offset:offset + count]), all(token_hits[offset:offset + count]))
                offset += count
    finally:
        model.train(is_training)

    return results
