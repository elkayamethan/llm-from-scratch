import torch

from collections.abc import Sequence
from torch import Tensor


class KVCache:
    """
    Per-layer key/value buffers for decoding a batch of prompts one token per row at a time

    Note: each layer keeps its n_kv_heads heads as computed (not repeated per query head).
    Note: row i's prompt sits in slots [0, lengths[i]), its new tokens from lengths[i] on, the slots past a row's newest token hold padding.
    """

    def __init__(self, n_layers: int, lengths: Sequence[int], max_positions: int) -> None:
        if n_layers <= 0:
            raise ValueError(f"n_layers must be > 0, received: {n_layers}")
        if not lengths or not all(1 <= n <= max_positions for n in lengths):
            raise ValueError(f"lengths must be non-empty, each in [1, max_positions], received: lengths={list(lengths)}, max_positions={max_positions}")

        self.lengths = list(lengths)
        self.max_positions = max_positions
        self.length = 0
        self.positions: Tensor | None = None
        self._keys: list[Tensor | None] = [None] * n_layers
        self._values: list[Tensor | None] = [None] * n_layers

    def update(self, layer: int, keys: Tensor, values: Tensor) -> tuple[Tensor, Tensor]:
        """Writes keys and values (batch, n_kv_heads, num_tokens, head_dim), returns the layer's slots up to the newest one"""

        batch_size, n_kv_heads, num_tokens, head_dim = keys.shape

        if self.positions is None:
            expected = (len(self.lengths), max(self.lengths))
            if (batch_size, num_tokens) != expected:
                raise ValueError(f"the prompt batch must be (len(lengths), max(lengths)) = {expected}, received: {(batch_size, num_tokens)}")

            cached_keys = keys.new_zeros((batch_size, n_kv_heads, self.max_positions, head_dim))
            cached_values = values.new_zeros((batch_size, n_kv_heads, self.max_positions, head_dim))
            cached_keys[:, :, :num_tokens] = keys
            cached_values[:, :, :num_tokens] = values
            self._keys[layer], self._values[layer] = cached_keys, cached_values
        else:
            if num_tokens != 1:
                raise ValueError(f"after the prompt, decoding takes one token at a time, received: num_tokens={num_tokens}")
            if batch_size != len(self.lengths):
                raise ValueError(f"a decoding step must have one row per prompt, len(lengths) = {len(self.lengths)}, received: {batch_size}")
            if self.length >= self.max_positions:
                raise ValueError(f"cached positions must not exceed max_positions, received: {self.length + 1} positions, max_positions={self.max_positions}")
            cached_keys, cached_values = self._keys[layer], self._values[layer]
            assert cached_keys is not None and cached_values is not None, f"layer {layer} must have cached the prompt"
            rows = torch.arange(batch_size, device=keys.device)
            cached_keys[rows, :, self.positions] = keys[:, :, 0]
            cached_values[rows, :, self.positions] = values[:, :, 0]

        return cached_keys[:, :, :self.length + num_tokens], cached_values[:, :, :self.length + num_tokens]

    def advance(self, num_tokens: int) -> None:
        """Records that every layer has written the last forward's num_tokens tokens"""

        if self.positions is None:
            buffer = self._keys[0]
            assert buffer is not None, "advance must follow the prompt pass"
            self.positions = torch.tensor(self.lengths, device=buffer.device)
        else:
            self.positions = self.positions + 1
        self.length += num_tokens

    def decoding_mask(self) -> Tensor:
        """
        Returns a (batch, 1, 1, length + 1) bool mask, True where row i's next token can attend to slot j: j <= positions[i]

        Note: slots past positions[i] hold padding or are not written yet.
        """

        if self.positions is None:
            raise ValueError("decoding_mask needs the prompt cached first, received: positions=None")
        slots = torch.arange(self.length + 1, device=self.positions.device)

        return (slots <= self.positions[:, None])[:, None, None, :]

    def __getitem__(self, layer: int) -> tuple[Tensor, Tensor]:
        """Returns the layer's cached keys and values, slots [0, length)"""

        keys, values = self._keys[layer], self._values[layer]
        if keys is None or values is None:
            raise ValueError(f"layer must hold cached positions, received: layer={layer}")
        return keys[:, :, :self.length], values[:, :, :self.length]
