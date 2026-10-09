import torch
import numpy as np

from numpy.typing import DTypeLike
from pathlib import Path
from torch.utils.data import Dataset
from torch import Tensor
from data.tokenizer import Tokenizer
from data.packing import fit_conversations, pack_rows


IGNORE_INDEX = -100 # cross_entropy's default ignore_index


class _MemmapTokens:
    """Token file mapped lazily - once per process, on first access"""

    def __init__(self, path: Path, dtype: DTypeLike) -> None:
        self.path = path
        self.dtype = np.dtype(dtype)

        size = path.stat().st_size
        if size % self.dtype.itemsize != 0:
            raise ValueError(f"file size must be a multiple of the item size, received: {size} bytes at {path} and dtype.itemsize={self.dtype.itemsize}")

        self._length = size // self.dtype.itemsize
        self._array: np.memmap | None = None

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, s: slice) -> Tensor:
        if self._array is None:
            self._array = np.memmap(self.path, dtype=self.dtype, mode="c")

        return torch.from_numpy(self._array[s])

    def __getstate__(self) -> dict:
        return {**self.__dict__, "_array": None}


class PretrainingDataset(Dataset):
    """Turns a contiguous corpus into input,target tensors using a sliding-window approach"""

    def __init__(
        self,
        token_ids: Tensor | _MemmapTokens,
        context_size: int,
        stride: int,
    ) -> None:
        super().__init__()

        if stride < 1:
            raise ValueError(f"Stride must be an int >= 1, received: stride={stride}.")
        if context_size <= 0:
            raise ValueError(f"Context size must be an int > 0, received: context_size={context_size}")
        if len(token_ids) < context_size + 1:
            raise ValueError(f"Corpus size must be at least 1 + context_size, received: len(token_ids)={len(token_ids)} , context_size: {context_size}.")

        self.token_ids = token_ids
        self.context_size = context_size
        self.stride = stride

        self.num_samples = ((len(self.token_ids) - (self.context_size + 1)) // self.stride) + 1


    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        start = index * self.stride
        x = self.token_ids[start : self.context_size + start].long()
        y = self.token_ids[start + 1 : self.context_size + start + 1].long()

        return x,y


    def __len__(self) -> int:
        return self.num_samples


    @classmethod
    def from_text(
        cls,
        text: str,
        tokenizer: Tokenizer,
        *,
        context_size: int,
        stride: int,
    ) -> "PretrainingDataset":
        """Tokenizes text and initializes PretrainingDataset"""
        
        token_ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        return cls(token_ids, context_size, stride)


    @classmethod
    def from_memmap(
        cls, 
        path: Path, 
        *, 
        context_size: int, 
        stride: int,
        dtype: DTypeLike = np.uint16,
    ) -> "PretrainingDataset":
        """Builds PretrainingDataset from a raw token file, loaded only on first access"""

        memmap = _MemmapTokens(path, dtype)
        return cls(memmap, context_size, stride)


class SFTDataset(Dataset):
    """
    Packs conversations (tokens closed by end_id, plus a loss mask) into rows of row_length tokens.
    The target is set to IGNORE_INDEX wherever it is not supervised.

    Note: for more information about packing, see ./src/data/packing.py
    """

    def __init__(
        self,
        token_ids: Tensor | _MemmapTokens,
        loss_mask: Tensor | _MemmapTokens,
        *,
        row_length: int,
        end_id: int,
    ) -> None:
        super().__init__()
        
        starts, lengths, self.truncated, self.dropped = fit_conversations(
            np.asarray(token_ids[:]),
            np.asarray(loss_mask[:]),
            row_length=row_length,
            end_id=end_id,
        )
        if len(starts) == 0:
            raise ValueError(f"at least one conversation must fit in row_length, received: 0 of {self.dropped} conversations, row_length={row_length}")

        rows = pack_rows((lengths + 1).tolist(), row_length)
        order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(0)).tolist()
        conversations_indices = [i for row in order for i in rows[row]]

        self.token_ids = token_ids
        self.loss_mask = loss_mask
        self.row_length = row_length
        self.end_id = end_id
        self.conversations_starts = starts[conversations_indices]
        self.conversations_lengths = lengths[conversations_indices]
        self.row_offsets = np.cumsum([0] + [len(rows[row]) for row in order])
        self.conversations = len(starts)
        self.fill = int((lengths + 1).sum()) / (len(rows) * row_length)


    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        row = torch.full((self.row_length,), self.end_id, dtype=torch.long)
        supervised = torch.zeros(self.row_length, dtype=torch.bool)
        position = 0
        for i in range(self.row_offsets[index], self.row_offsets[index + 1]):
            start, length = int(self.conversations_starts[i]), int(self.conversations_lengths[i])
            row[position : position + length] = self.token_ids[start : start + length]
            supervised[position : position + length] = self.loss_mask[start : start + length]
            position += length + 1

        return row[:-1], row[1:].masked_fill(~supervised[1:], IGNORE_INDEX)


    def __len__(self) -> int:
        return len(self.row_offsets) - 1


    @classmethod
    def from_memmap(cls, tokens_path: Path, mask_path: Path, *, row_length: int, end_id: int) -> "SFTDataset":
        """Builds SFTDataset from a uint16 token file and a uint8 loss mask file, read in full once to pack, then lazily"""
        
        token_ids = _MemmapTokens(tokens_path, np.uint16)
        loss_mask = _MemmapTokens(mask_path, np.uint8)
        
        return cls(token_ids, loss_mask, row_length=row_length, end_id=end_id)
