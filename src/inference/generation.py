import torch

from typing import Protocol, runtime_checkable
from collections.abc import Iterable, Sequence
from torch import Tensor, nn
from architecture.blocks.attention import KVCache
from inference.sampling import top_k_filter, apply_temperature


@runtime_checkable
class SupportsKVCache(Protocol):
    """A model whose forward takes cache= and that allocates its own KVCache"""

    def new_kv_cache(self, lengths: Sequence[int], max_positions: int) -> KVCache: ...


@torch.no_grad()
def generate(
    model: nn.Module,
    prompts: Sequence[Sequence[int]],
    context_length: int,
    max_new_tokens: int,
    *,
    stop_ids: Iterable[int] = (),
    vocab_size: int | None = None,
    temperature: float = 0.0,
    top_k: int | None = None,
    use_cache: bool = False,
    autocast_dtype: torch.dtype | None = None,
) -> list[list[int]]:
    """
    Returns each prompt's new tokens: max_new_tokens of them, or fewer when a stop id ends the row (the stop id is kept)

    Note: prompts may differ in length (no row will attend to padding).
    Note: temperature 0 takes the argmax, above 0 - tokens are sampled after top_k with torch's global generator.
    Note: vocab_size limits the choice to ids below it (e.g a GPT2 model's padded classes are never emitted).
    Note: a model with a document_end_id also stops at it (and its prompts must not contain it).
    """

    lengths = [len(prompt) for prompt in prompts]
    if not prompts or not all(length > 0 for length in lengths):
        raise ValueError(f"prompts must be a non-empty list of non-empty token lists, received: lengths {lengths}")
    if max_new_tokens <= 0:
        raise ValueError(f"max_new_tokens must be > 0, received: {max_new_tokens}")
    if max(lengths) + max_new_tokens > context_length:
        raise ValueError(f"the longest prompt plus max_new_tokens must fit in context_length, received: prompt={max(lengths)}, max_new_tokens={max_new_tokens}, context_length={context_length}")
    if temperature < 0:
        raise ValueError(f"temperature must be >= 0, received: {temperature}")
    if top_k is not None and top_k <= 0:
        raise ValueError(f"top_k must be > 0 or None, received: {top_k}")
    if use_cache and not isinstance(model, SupportsKVCache):
        raise TypeError(f"use_cache needs a model with new_kv_cache(), received: {type(model).__name__}")

    stops = set(stop_ids)
    end_id = getattr(model, "document_end_id", None)
    if end_id is not None:
        for index, prompt in enumerate(prompts):
            if end_id in prompt:
                raise ValueError(f"prompts must not contain the model's document_end_id, received: {end_id} in prompt {index}")
        stops.add(end_id)

    device = next(model.parameters()).device
    width = max(lengths)
    tokens = torch.zeros(len(prompts), width + max_new_tokens, dtype=torch.long)
    for row, prompt in enumerate(prompts):
        tokens[row, :len(prompt)] = torch.tensor(prompt)
    tokens = tokens.to(device)
    rows = torch.arange(len(prompts), device=device)
    positions = torch.tensor(lengths, device=device)
    stop_tensor = torch.tensor(sorted(stops), dtype=torch.long, device=device)
    finished = torch.zeros(len(prompts), dtype=torch.bool, device=device)

    is_training = model.training
    model.eval()
    try:
        with torch.autocast(device_type=device.type, dtype=autocast_dtype or torch.float32, enabled=autocast_dtype is not None):
            cache = model.new_kv_cache(lengths, width + max_new_tokens - 1) if isinstance(model, SupportsKVCache) and use_cache else None
            steps_taken = 0
            next_ids = positions
            for step in range(max_new_tokens):
                if cache is None:
                    logits = model(tokens[:, :width + step])[rows, positions - 1]
                elif step == 0:
                    logits = model(tokens[:, :width], cache=cache)[rows, positions - 1]
                else:
                    logits = model(next_ids[:, None], cache=cache)[:, -1]

                next_ids = _choose(logits, vocab_size=vocab_size, temperature=temperature, top_k=top_k)
                tokens[rows, positions] = next_ids
                positions = positions + 1
                steps_taken = step + 1
                finished |= (next_ids[:, None] == stop_tensor).any(dim=-1)
                if bool(finished.all()):
                    break
    finally:
        model.train(is_training)

    return [_through_first_stop(row_tokens[length:length + steps_taken], stops) for row_tokens, length in zip(tokens.tolist(), lengths)]


def _choose(logits: Tensor, *, vocab_size: int | None, temperature: float, top_k: int | None) -> Tensor:
    """Returns one id per row of logits: the argmax at temperature 0, otherwise a sample of the top-k filtered distribution"""

    logits = logits[:, :vocab_size].float()
    if temperature == 0:
        return logits.argmax(dim=-1)
    probs = torch.softmax(top_k_filter(apply_temperature(logits, temperature), top_k), dim=-1)

    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def _through_first_stop(tokens: list[int], stops: set[int]) -> list[int]:
    """Returns tokens up to and including the first stop id"""

    for index, token in enumerate(tokens):
        if token in stops:
            return tokens[:index + 1]
    return tokens
